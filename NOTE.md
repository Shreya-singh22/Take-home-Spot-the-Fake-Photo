# Spot the Fake Photo — Solution Note

## Approach

The key insight is that real photos and screen recaptures differ in **how** they were acquired, not **what** they show. I built a 68-dimensional physics-based feature vector and trained an RBF-SVM on it.

**Feature groups:**

| Group | Dims | Signal |
|---|---|---|
| FFT radial energy + peak ratio | 12 | Screen pixel-grid creates periodic spectral spikes above the 1/f noise floor; measured on a native-resolution centre crop |
| Noise orientation bias | 8 | Screen grids produce H/V-aligned noise; real scenes are isotropic — detectable at two residual scales |
| Gradient direction histogram | 22 | Screen pixel-grid pushes strong edges to exactly 0°/90°; natural scenes have isotropic edge orientations |
| DCT double-quantisation | 9 | Double JPEG compression leaves periodic notches in the 8×8 DCT coefficient histograms (measured for DC, AC(1,0), AC(0,1)) |
| JPEG block artifacts | 2 | A recaptured image is JPEG-compressed twice, leaving stronger 8-px DCT-block seams at block boundaries |
| Sharpness uniformity | 3 | Flat screens are uniformly in focus; real 3-D scenes have depth-of-field variation |
| Chroma / colour statistics | 12 | Screen sRGB and real-scene colour distributions differ in saturation, dynamic range, and cross-channel correlation |

**Classifier:** `StandardScaler → SVC(C=5, kernel='rbf', gamma='scale', class_weight='balanced')`. No neural network — the feature set is compact and SVM generalises cleanly from ~340 samples.

I initially tried MobileNetV3-Large embeddings (960-dim). CNN features gave higher in-sample accuracy but worse cross-validation, because they memorised image content rather than capture-method signals. The physics features generalise better.

---

## Accuracy

**Dataset:** 340 images — 171 real, 169 screen (50 paired real/screen pairs + HuggingFace monitor dataset + personal phone captures).

| Evaluation | Accuracy |
|---|---|
| 10-fold stratified CV (honest estimate) | **92.1% ± 5.3%** |
| Group-5 CV (paired images never split across folds) | **92.4%** |
| In-sample (final model, all data) | 98.2% |

The remaining errors are mostly high-quality screen captures that look genuinely real (close-range phone photos of bright OLED screens, no visible moiré or block artefacts). The path to 95%+ is more diverse screen data, not a better model.

---

## Latency & Cost

**Latency:** ~50 ms per image, warm path, Apple M-series laptop CPU. Cold start (Python + model load) adds ~1 s once. The bottleneck is FFT on a 1024×1024 crop; this drops to ~5 ms on-device with `vDSP`/Accelerate + ONNX.

**Cost per image:**
- **On-device (phone):** ~$0. The model is a 68-feature scaler + SVM support vectors (~20 KB total). No server needed.
- **Cloud server:** ~0.05 CPU-seconds per image. On AWS Lambda (1 GB, arm64): **≈ $0.0008 / 1,000 images** (~$0.80 / million). Easily parallelisable with no GPU required.

---

## What I'd Improve with More Time

1. **Screen diversity.** Most false negatives are close-up, high-brightness phone screens. I'd add: OLED vs LCD, varying distances and angles, low brightness, screen protectors, and printouts.
2. **Fine-tune a small CNN on hard cases.** Freeze a MobileNetV3 backbone and fine-tune only the head on the hardest 20% of examples; the frozen features don't overfit to content the way full embeddings do.
3. **ONNX + quantisation for on-device.** Export the feature transforms (FFT, Gaussian filters) and SVM to ONNX INT8 for <10 ms inference on-device — completely free at scale.
4. **Adaptive threshold.** Instead of a fixed 0.5 cut-off, set the operating point from the precision-recall curve so the false-negative rate (missed fakes) stays within a defined fraud tolerance.
