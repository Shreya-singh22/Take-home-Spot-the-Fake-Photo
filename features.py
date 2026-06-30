"""
Brightness-independent features for real-vs-recapture detection.
Does NOT use colour / brightness — works on dark or bright screens alike.

Signal sources:
  1. FFT peak sharpness    screen pixel grid → spectral spikes above 1/f floor
  2. Noise orientation     screen grids → H/V-aligned noise; real scenes → isotropic
  3. Gradient histogram    pixel grids push strong edges to 0 deg / 90 deg
  4. JPEG block artifacts  double JPEG compression → stronger 8-px boundary jumps
  5. Sharpness uniformity  flat screen → uniform focus; real 3-D scene → varies
"""

import os
import subprocess
import tempfile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter, sobel, convolve
from scipy.fft import dctn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_image(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".heic":
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            tmp = f.name
        try:
            subprocess.run(["sips", "-s", "format", "jpeg", path, "--out", tmp],
                           capture_output=True, check=True)
            arr = np.array(Image.open(tmp).convert("RGB"))
        finally:
            os.unlink(tmp)
        return arr
    return np.array(Image.open(path).convert("RGB"))


def _center_crop(arr: np.ndarray, size: int) -> np.ndarray:
    h, w = arr.shape[:2]
    cy, cx = h // 2, w // 2
    half = size // 2
    return arr[cy - half: cy + half, cx - half: cx + half]


def _to_gray(rgb: np.ndarray) -> np.ndarray:
    return (0.2989 * rgb[:, :, 0] +
            0.5870 * rgb[:, :, 1] +
            0.1140 * rgb[:, :, 2]).astype(np.float64)


# ---------------------------------------------------------------------------
# 1.  FFT peak sharpness  (12 values)
# ---------------------------------------------------------------------------

def _fft_peak_features(gray: np.ndarray) -> list:
    h, w = gray.shape
    g = gray - gray.mean()
    win = np.outer(np.hanning(h), np.hanning(w))
    mag = np.abs(np.fft.rfft2(g * win))

    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    r_map = np.sqrt(fy ** 2 + fx ** 2).astype(np.float32)
    mag[r_map < 0.01] = 0.0

    power = (mag ** 2).ravel()
    ri = np.clip((r_map * 512 / 0.5).astype(np.int32), 0, 511).ravel()
    radial = np.bincount(ri, weights=power, minlength=512).astype(np.float64)
    cnts   = np.bincount(ri, minlength=512).astype(np.float64)
    cnts[cnts == 0] = 1
    radial /= cnts
    radial[0] = 0.0

    # Baseline: slow-varying 1/f trend estimated by a wide median filter
    baseline = median_filter(radial, size=40)
    baseline = np.maximum(baseline, 1e-12)
    ratio = radial / baseline          # values > 1 signal a peak above the floor

    # Mid-frequency band where pixel grids land (pixel pitch 2–20 camera-pixels)
    lo, hi = 25, 230
    mid = ratio[lo:hi]

    feats = [
        float(mid.max()),
        float(np.sort(mid)[-3:].mean()),
        float((mid > 1.5).mean()),
        float(mid.std()),
        float(np.log(mid.max() + 1e-6)),
    ]

    # 7 normalised band energies (brightness-independent ratio form)
    mag_flat = mag.ravel()
    band_idx = np.clip((r_map * 8 / 0.5).astype(np.int32), 0, 7).ravel()
    bsums  = np.bincount(band_idx, weights=mag_flat, minlength=8).astype(np.float64)
    total  = bsums.sum() + 1e-9
    feats += list(bsums[1:] / total)   # skip DC band

    return feats   # 12


# ---------------------------------------------------------------------------
# 2.  Noise orientation bias  (8 values)
# ---------------------------------------------------------------------------

def _noise_orientation_features(gray: np.ndarray) -> list:
    feats = []
    for sigma in (1.5, 3.0):
        residual = gray - gaussian_filter(gray, sigma=sigma)
        fres = np.fft.rfft2(residual)
        pwr  = np.abs(fres) ** 2

        fy = np.fft.fftfreq(gray.shape[0])[:, None]
        fx = np.fft.rfftfreq(gray.shape[1])[None, :]
        r  = np.sqrt(fy ** 2 + fx ** 2)
        ang = np.abs(np.arctan2(np.abs(fy), fx + 1e-12))

        band = (r > 0.05) & (r < 0.45)
        hv_mask   = band & ((ang < 0.3) | (ang > 1.27))
        diag_mask = band & (ang > 0.6)  & (ang < 0.97)

        hv   = pwr[hv_mask].mean()   if hv_mask.any()   else 1e-9
        diag = pwr[diag_mask].mean() if diag_mask.any() else 1e-9

        feats.append(float(hv / (diag + 1e-9)))
        feats.append(float(np.log(hv   + 1e-9)))
        feats.append(float(np.log(diag + 1e-9)))
        feats.append(float(residual.std()))

    return feats   # 8


# ---------------------------------------------------------------------------
# 3.  Gradient direction histogram  (22 values)
# ---------------------------------------------------------------------------

def _gradient_direction_features(gray: np.ndarray) -> list:
    # Operate on the HIGH-PASS residual so coarse object edges don't dominate
    hp = gray - gaussian_filter(gray, sigma=4.0)

    gx = sobel(hp, axis=1)
    gy = sobel(hp, axis=0)
    mag_g = np.sqrt(gx ** 2 + gy ** 2)
    angle = np.arctan2(np.abs(gy), np.abs(gx))   # 0 = horizontal, π/2 = vertical

    thresh = np.percentile(mag_g, 80)
    strong = mag_g > thresh
    if strong.sum() < 100:
        return [0.0] * 22

    hist, _ = np.histogram(angle[strong], bins=18, range=(0, np.pi / 2))
    hist = hist.astype(np.float64) / (hist.sum() + 1e-9)

    hv_bins   = list(range(3)) + list(range(15, 18))  # 0–15° and 75–90°
    diag_bins = list(range(7, 11))                     # 35–55°

    hv_frac   = hist[hv_bins].sum()
    diag_frac = hist[diag_bins].sum()
    entropy   = float(-np.sum(hist * np.log(hist + 1e-12)))

    feats = [
        float(hv_frac),
        float(diag_frac),
        float(hv_frac / (diag_frac + 1e-9)),
        entropy,
    ]
    feats += list(hist)   # 18 bin values

    return feats   # 22


# ---------------------------------------------------------------------------
# 4.  JPEG block-boundary artifacts  (2 values)
# ---------------------------------------------------------------------------

def _jpeg_block_features(gray: np.ndarray) -> list:
    g = gray.astype(np.float64)
    h, w = g.shape
    feats = []
    for axis, size in [(0, h), (1, w)]:
        bnd = np.arange(8, size - 1, 8)
        nbnd = np.array([i for i in range(1, size - 1) if i % 8 != 0])
        if axis == 0:
            diff = np.abs(np.diff(g, axis=0))
            b  = diff[bnd - 1, :].mean()  if len(bnd)  else 0.0
            nb = diff[nbnd - 1, :].mean() if len(nbnd) else 1e-9
        else:
            diff = np.abs(np.diff(g, axis=1))
            b  = diff[:, bnd - 1].mean()  if len(bnd)  else 0.0
            nb = diff[:, nbnd - 1].mean() if len(nbnd) else 1e-9
        feats.append(float(b / (nb + 1e-9)))
    return feats   # 2


# ---------------------------------------------------------------------------
# 5.  Sharpness uniformity  (3 values)
# ---------------------------------------------------------------------------

def _sharpness_features(gray: np.ndarray) -> list:
    lap_k = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64)
    lap = convolve(gray.astype(np.float64), lap_k)
    bs = 64
    h, w = lap.shape
    bv = np.array([
        lap[i: i + bs, j: j + bs].var()
        for i in range(0, h - bs, bs)
        for j in range(0, w - bs, bs)
    ])
    if bv.size == 0:
        return [0.0, 0.0, 0.0]
    m = bv.mean() + 1e-9
    return [float(bv.std() / m), float(bv.min() / m), float(np.percentile(bv, 10) / m)]


# ---------------------------------------------------------------------------
# 6.  DCT double-quantisation features  (9 values)
#     Double JPEG compression leaves periodic gaps ("notches") in the
#     histogram of 8×8 DCT coefficients.  We measure entropy + notch depth
#     for DC, AC(1,0), and AC(0,1) coefficients.
# ---------------------------------------------------------------------------

def _dct_block_features(gray: np.ndarray) -> list:
    arr = gray.astype(np.float32)
    h, w = arr.shape
    # Downsample to 256×256 for speed
    if h > 256 or w > 256:
        sz = 256
        from PIL import Image as _PIL
        arr = np.array(_PIL.fromarray(arr.astype(np.uint8)).resize((sz, sz), _PIL.LANCZOS), dtype=np.float32)
        h, w = sz, sz
    arr -= arr.mean()
    feats = []
    for ci in range(3):   # DC(0,0), AC(1,0), AC(0,1)
        vals = []
        for i in range(0, h - 7, 8):
            for j in range(0, w - 7, 8):
                block = arr[i:i+8, j:j+8]
                d = dctn(block, norm='ortho')
                if ci == 0:   vals.append(d[0, 0])
                elif ci == 1: vals.append(d[1, 0])
                else:         vals.append(d[0, 1])
        vals = np.array(vals)
        hist, _ = np.histogram(vals, bins=64, range=(-128, 128))
        hist = hist / (hist.sum() + 1e-9)
        entropy = float(-np.sum(hist * np.log(hist + 1e-12)))
        notch_frac = float((hist < hist.mean() / 3).mean())
        feats += [entropy, notch_frac, float(vals.std())]
    return feats  # 9 values


# ---------------------------------------------------------------------------
# 7.  Chroma features — brightness-independent colour statistics  (12 values)
#     Uses hue / saturation / channel RATIOS, not absolute brightness.
# ---------------------------------------------------------------------------

def _chroma_features(rgb_small: np.ndarray) -> list:
    r = rgb_small[:, :, 0].astype(np.float64)
    g = rgb_small[:, :, 1].astype(np.float64)
    b = rgb_small[:, :, 2].astype(np.float64)
    total = r + g + b + 1e-6          # avoid div-by-zero in dark areas

    # Chromaticity (brightness-normalised)
    rc, gc, bc = r / total, g / total, b / total

    feats = [
        float(rc.mean()), float(rc.std()),
        float(gc.mean()), float(gc.std()),
        float(bc.mean()), float(bc.std()),
    ]

    # HSV saturation and hue entropy (PIL HSV is brightness-independent per pixel)
    pil_hsv = Image.fromarray(rgb_small.astype(np.uint8)).convert("HSV")
    hsv = np.array(pil_hsv)
    hue = hsv[:, :, 0].astype(np.float64)
    sat = hsv[:, :, 1].astype(np.float64) / 255.0

    h_hist, _ = np.histogram(hue, bins=36, range=(0, 255))
    h_prob = h_hist / (h_hist.sum() + 1e-9)
    hue_entropy = float(-np.sum(h_prob * np.log(h_prob + 1e-12)))

    feats += [
        float(sat.mean()),
        float(sat.std()),
        float((sat > 0.5).mean()),   # fraction of highly-saturated pixels
        hue_entropy,
        float(np.corrcoef(rc.ravel(), gc.ravel())[0, 1]),  # chroma correlation
        float(np.corrcoef(gc.ravel(), bc.ravel())[0, 1]),
    ]
    return feats   # 12


# ---------------------------------------------------------------------------
# CNN embedding (MobileNetV3-Large, frozen ImageNet weights)
# Loaded lazily on first use; shared across all calls.
# ---------------------------------------------------------------------------

_cnn_model = None
_cnn_transform = None
_cnn_device = None


def _get_cnn():
    global _cnn_model, _cnn_transform, _cnn_device
    if _cnn_model is not None:
        return _cnn_model, _cnn_transform, _cnn_device

    import torch
    from torchvision import models, transforms

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
    m.classifier = torch.nn.Identity()
    m.eval().to(device)

    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    _cnn_model, _cnn_transform, _cnn_device = m, tf, device
    return m, tf, device


def _cnn_embedding(path: str) -> np.ndarray:
    """960-dim MobileNetV3-Large embedding."""
    import torch
    m, tf, device = _get_cnn()
    img = Image.open(path).convert("RGB")
    t = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        return m(t).squeeze().cpu().numpy()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def extract_features(path: str, use_cnn: bool = False) -> np.ndarray:
    """
    Return a float32 feature vector.
      no-cnn (68 dim):  FFT + noise + gradient-dir + DCT + JPEG block + sharpness + chroma
      cnn    (1028 dim): above 68 + 960-dim MobileNetV3-Large embedding
    """
    arr = load_image(path)
    h, w = arr.shape[:2]

    crop_size = min(1024, h, w)
    if crop_size % 2:
        crop_size -= 1
    gray = _to_gray(_center_crop(arr, crop_size))

    small_size = min(256, h, w)
    if small_size % 2:
        small_size -= 1
    rgb_small  = _center_crop(arr, small_size)
    gray_small = _to_gray(rgb_small)

    feats = (
        _fft_peak_features(gray)
        + _noise_orientation_features(gray)
        + _jpeg_block_features(gray_small)
        + _sharpness_features(gray)
        + _dct_block_features(gray_small)
        + _gradient_direction_features(gray)
        + _chroma_features(rgb_small)
    )
    hc = np.array(feats, dtype=np.float32)

    if not use_cnn:
        return hc

    cnn = _cnn_embedding(path).astype(np.float32)
    return np.concatenate([hc, cnn])
