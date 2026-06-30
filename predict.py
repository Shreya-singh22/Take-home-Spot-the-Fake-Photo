"""
Spot-the-Fake-Photo predictor.

Usage:
    python predict.py some_image.jpg

Prints ONE number from 0 to 1:
    0 = real photo
    1 = photo of a screen (recapture / fraud)

The model must be trained first:
    python train.py          # with MobileNetV3-Small embedding (more accurate)
    python train.py --no-cnn # physics features only (faster / no PyTorch needed)
"""

import json
import os
import pickle
import sys
import time

import numpy as np

_MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")


def _load_model():
    """Load scaler + classifier from model/ directory (cached after first call)."""
    config_path = os.path.join(_MODEL_DIR, "config.json")
    scaler_path = os.path.join(_MODEL_DIR, "scaler.pkl")
    clf_path = os.path.join(_MODEL_DIR, "classifier.pkl")

    for p in (config_path, scaler_path, clf_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Model file missing: {p}\n"
                "Run 'python train.py' first to train the model."
            )

    with open(config_path) as f:
        config = json.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    with open(clf_path, "rb") as f:
        clf = pickle.load(f)

    return scaler, clf, config


_scaler = None
_clf = None
_config = None


def _ensure_loaded():
    global _scaler, _clf, _config
    if _scaler is None:
        _scaler, _clf, _config = _load_model()


def predict(image_path: str) -> float:
    """
    Return the probability that *image_path* is a photo of a screen.

    0.0 = almost certainly a real photo
    1.0 = almost certainly a screen/recapture
    """
    _ensure_loaded()

    from features import extract_features
    use_cnn = _config.get("use_cnn", True)

    feats = extract_features(image_path, use_cnn=use_cnn)
    X = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).reshape(1, -1)
    X_scaled = _scaler.transform(X)
    prob = float(_clf.predict_proba(X_scaled)[0, 1])
    return prob


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>", file=sys.stderr)
        sys.exit(1)

    path = sys.argv[1]
    if not os.path.exists(path):
        print(f"File not found: {path}", file=sys.stderr)
        sys.exit(1)

    t0 = time.time()
    score = predict(path)
    ms = (time.time() - t0) * 1000

    print(f"{score:.4f}")
    print(f"# {'SCREEN/recapture' if score >= 0.5 else 'REAL photo'}  ({ms:.0f} ms)", file=sys.stderr)
