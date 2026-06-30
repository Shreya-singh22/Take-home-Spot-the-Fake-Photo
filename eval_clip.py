"""Evaluate CLIP-based features + SVM vs current physics features."""
import os, sys, time
import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

import timm
import torch

print("Loading timm CLIP ViT-B/32 (cached)...")
t0 = time.time()
model = timm.create_model('vit_base_patch32_clip_224.openai', pretrained=True, num_classes=0)
model.eval()
cfg = timm.data.resolve_model_data_config(model)
transform = timm.data.create_transform(**cfg, is_training=False)
print(f"  Loaded in {time.time()-t0:.1f}s")

def clip_embed(path):
    img = Image.open(path).convert("RGB")
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        feats = model(x).squeeze(0).numpy()
    return feats  # 768-dim

# Gather images
real_dir   = "dataset/real"
screen_dir = "dataset/screen"
real_files   = sorted([f for f in os.listdir(real_dir)   if not f.endswith('.heic')])
screen_files = sorted([f for f in os.listdir(screen_dir) if not f.endswith('.heic')])

print(f"\nExtracting CLIP features: {len(real_files)} real + {len(screen_files)} screen...")
X_clip, y, names = [], [], []
errors = []
for f in real_files:
    try:
        X_clip.append(clip_embed(os.path.join(real_dir, f)))
        y.append(0); names.append(('real', f))
    except Exception as e:
        errors.append(f"real/{f}: {e}")
for f in screen_files:
    try:
        X_clip.append(clip_embed(os.path.join(screen_dir, f)))
        y.append(1); names.append(('screen', f))
    except Exception as e:
        errors.append(f"screen/{f}: {e}")

X_clip = np.array(X_clip)
y = np.array(y)
print(f"  CLIP features shape: {X_clip.shape}")
if errors:
    print(f"  Errors: {errors}")

# Load physics features
phys_data = np.load('model/features_nocnn.npz')
X_phys = phys_data['X']
y_phys = phys_data['y']

# Sanity check lengths
n = min(len(y), len(y_phys))
X_clip = X_clip[:n]; y = y[:n]
X_phys = X_phys[:n]; y_phys = y_phys[:n]
assert np.array_equal(y, y_phys), "Label mismatch between CLIP and physics features"

# Evaluate
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

def cv_acc(Xin, label, C=10):
    accs = []
    for tr, va in skf.split(Xin, y):
        sc = StandardScaler()
        clf = SVC(C=C, kernel='rbf', gamma='scale', class_weight='balanced', random_state=42)
        clf.fit(sc.fit_transform(Xin[tr]), y[tr])
        accs.append(accuracy_score(y[va], clf.predict(sc.transform(Xin[va]))))
    print(f"  {label:<45s} {np.mean(accs):.3f} ± {np.std(accs):.3f}")
    return np.mean(accs)

print("\n=== CV Accuracy (10-fold SVM) ===")
cv_acc(X_phys,                          "Physics only (37 feat)",  C=20)
cv_acc(X_clip,                          "CLIP only (768 feat)",    C=1)
cv_acc(X_clip,                          "CLIP only (768 feat)",    C=10)

# Combined
X_both = np.hstack([X_phys, X_clip])
cv_acc(X_both,                          "Physics + CLIP (805 feat)", C=1)
cv_acc(X_both,                          "Physics + CLIP (805 feat)", C=10)

# Save CLIP features for use in train.py
np.savez('model/features_clip.npz', X=X_clip, y=y)
print("\nSaved CLIP features → model/features_clip.npz")
print("Done.")
