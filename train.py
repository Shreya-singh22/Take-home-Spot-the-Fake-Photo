"""
Train the real-vs-recapture detector.

Usage:
    python train.py [--no-cnn]  [--data-dir dataset]

Outputs:
    model/scaler.pkl
    model/classifier.pkl
    model/config.json   (records feature config so predict.py stays in sync)

Validation strategy: stratified 10-fold cross-validation on the full dataset,
then a FINAL model is retrained on all data and saved.  The CV accuracy is
the honest reported number; the final model is what predict.py uses.
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from features import extract_features

# --------------------------------------------------------------------------
# Dataset loading
# --------------------------------------------------------------------------

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def collect_paths(data_dir: str):
    real_dir = os.path.join(data_dir, "real")
    screen_dir = os.path.join(data_dir, "screen")

    paths, labels = [], []
    for fname in sorted(os.listdir(real_dir)):
        if os.path.splitext(fname)[1].lower() in SUPPORTED:
            paths.append(os.path.join(real_dir, fname))
            labels.append(0)

    for fname in sorted(os.listdir(screen_dir)):
        if os.path.splitext(fname)[1].lower() in SUPPORTED:
            paths.append(os.path.join(screen_dir, fname))
            labels.append(1)

    return paths, np.array(labels, dtype=int)


# --------------------------------------------------------------------------
# Feature extraction with caching
# --------------------------------------------------------------------------

def build_feature_matrix(paths, labels, use_cnn, cache_file):
    if os.path.exists(cache_file):
        print(f"  Loading cached features from {cache_file}")
        data = np.load(cache_file)
        X, y_cached = data["X"], data["y"]
        if len(X) == len(paths):
            return X, y_cached
        print("  Cache size mismatch – recomputing.")

    X_list = []
    n = len(paths)
    for i, p in enumerate(paths):
        sys.stdout.write(f"\r  {i+1}/{n}  {os.path.basename(p)}            ")
        sys.stdout.flush()
        try:
            X_list.append(extract_features(p, use_cnn=use_cnn))
        except Exception as e:
            print(f"\n  WARNING: skipping {p}: {e}")
            X_list.append(None)

    print()

    # Drop failed images
    valid = [(x, y) for x, y in zip(X_list, labels) if x is not None]
    X = np.array([v[0] for v in valid], dtype=np.float32)
    y = np.array([v[1] for v in valid], dtype=int)

    np.savez_compressed(cache_file, X=X, y=y)
    print(f"  Saved feature cache → {cache_file}")
    return X, y


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-cnn", action="store_true", help="Skip MobileNetV3 embedding")
    parser.add_argument("--data-dir", default="dataset")
    args = parser.parse_args()

    use_cnn = not args.no_cnn
    tag = "cnn" if use_cnn else "nocnn"

    os.makedirs("model", exist_ok=True)
    cache_file = f"model/features_{tag}.npz"
    config_file = "model/config.json"

    print("=== Spot-the-Fake-Photo trainer ===")
    print(f"CNN embedding: {'yes (MobileNetV3-Small, frozen)' if use_cnn else 'no'}")

    # 1. Collect paths
    paths, labels = collect_paths(args.data_dir)
    print(f"\nDataset: {(labels==0).sum()} real  +  {(labels==1).sum()} screen  =  {len(paths)} total")

    # 2. Extract features
    print("\nExtracting features …")
    t0 = time.time()
    X, y = build_feature_matrix(paths, labels, use_cnn, cache_file)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    elapsed = time.time() - t0
    n_samples, n_feats = X.shape
    print(f"  Feature matrix: {n_samples} × {n_feats}   ({elapsed:.1f}s total)")
    per_image_ms = elapsed / n_samples * 1000
    print(f"  ≈ {per_image_ms:.0f} ms / image (includes CNN)")

    # 3. Cross-validation
    print("\nCross-validating (stratified 10-fold) …")
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    fold_accs = []

    for fold, (tr, va) in enumerate(skf.split(X, y)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_va = scaler.transform(X[va])

        clf = SVC(
            C=5, kernel="rbf", gamma="scale", class_weight="balanced",
            probability=True, random_state=42,
        )
        clf.fit(X_tr, y[tr])
        preds = clf.predict(X_va)
        acc = accuracy_score(y[va], preds)
        fold_accs.append(acc)
        print(f"  Fold {fold+1:2d}: {acc:.3f}")

    cv_acc = np.mean(fold_accs)
    cv_std = np.std(fold_accs)
    print(f"\n  CV accuracy: {cv_acc:.3f} ± {cv_std:.3f}")

    # 4. Train final model on all data
    print("\nTraining final model on all data …")
    scaler_final = StandardScaler()
    X_all = scaler_final.fit_transform(X)

    clf_final = SVC(
        C=5, kernel="rbf", gamma="scale", class_weight="balanced",
        probability=True, random_state=42,
    )
    clf_final.fit(X_all, y)

    train_acc = accuracy_score(y, clf_final.predict(X_all))
    print(f"  Training accuracy (in-sample): {train_acc:.3f}")
    print(classification_report(y, clf_final.predict(X_all),
                                target_names=["real", "screen"]))

    # 5. Save model
    with open("model/scaler.pkl", "wb") as f:
        pickle.dump(scaler_final, f)
    with open("model/classifier.pkl", "wb") as f:
        pickle.dump(clf_final, f)

    config = {
        "use_cnn": use_cnn,
        "n_features": int(n_feats),
        "cv_accuracy": float(cv_acc),
        "cv_std": float(cv_std),
        "latency_ms_per_image": float(per_image_ms),
    }
    with open(config_file, "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nSaved → model/scaler.pkl, model/classifier.pkl, model/config.json")
    print(f"\n{'='*50}")
    print(f"  Reported accuracy (10-fold CV): {cv_acc*100:.1f}%")
    print(f"  Latency per image:              ~{per_image_ms:.0f} ms  (MacBook CPU, includes CNN)")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
