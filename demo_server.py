"""
Live camera demo server.

Run:
    python demo_server.py

Then open  http://<laptop-ip>:5000  on your phone (same WiFi).
The page lets you take a photo with the phone camera and instantly
shows REAL vs SCREEN with a confidence score.
"""

import io
import os
import socket
import tempfile

from flask import Flask, jsonify, render_template_string, request
from predict import _ensure_loaded, predict

# Pre-load model so the first request isn't slow
_ensure_loaded()

app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<title>Spot the Fake Photo</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, system-ui, sans-serif;
    background: #0f0f0f;
    color: #f0f0f0;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: flex-start;
    padding: 20px 16px;
  }
  h1 { font-size: 1.2rem; font-weight: 600; margin-bottom: 4px; color: #fff; }
  .subtitle { font-size: 0.78rem; color: #888; margin-bottom: 20px; }

  #preview-wrap {
    width: 100%;
    max-width: 420px;
    aspect-ratio: 4/3;
    background: #1a1a1a;
    border-radius: 16px;
    overflow: hidden;
    position: relative;
    border: 2px solid #333;
  }
  #preview, #snapshot {
    width: 100%; height: 100%;
    object-fit: cover;
    display: block;
  }
  #snapshot { display: none; position: absolute; top: 0; left: 0; }

  .btn {
    margin-top: 18px;
    width: 100%;
    max-width: 420px;
    padding: 16px;
    border: none;
    border-radius: 12px;
    font-size: 1.05rem;
    font-weight: 600;
    cursor: pointer;
    transition: opacity 0.15s;
  }
  .btn:active { opacity: 0.7; }
  #capture-btn { background: #2563eb; color: #fff; }
  #retake-btn  { background: #374151; color: #d1d5db; display: none; }

  #result-box {
    margin-top: 20px;
    width: 100%;
    max-width: 420px;
    border-radius: 16px;
    padding: 22px;
    text-align: center;
    display: none;
  }
  #result-box.real   { background: #052e16; border: 2px solid #16a34a; }
  #result-box.screen { background: #2d0a0a; border: 2px solid #dc2626; }
  #result-label {
    font-size: 1.7rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    margin-bottom: 6px;
  }
  .real   #result-label { color: #4ade80; }
  .screen #result-label { color: #f87171; }
  #result-desc  { font-size: 0.85rem; color: #9ca3af; margin-bottom: 14px; }

  #score-bar-bg {
    height: 10px;
    background: #1f2937;
    border-radius: 99px;
    overflow: hidden;
    margin-bottom: 8px;
  }
  #score-bar {
    height: 100%;
    border-radius: 99px;
    transition: width 0.4s ease;
  }
  .real   #score-bar { background: #16a34a; }
  .screen #score-bar { background: #dc2626; }
  #score-text { font-size: 0.8rem; color: #6b7280; }

  #correction-wrap {
    display: none;
    width: 100%;
    max-width: 420px;
    margin-top: 12px;
  }
  #corr-label  { font-size: 0.75rem; color: #9ca3af; margin-bottom: 8px; text-align: center; }
  #correction  { display: flex; gap: 10px; }
  .corr-btn {
    flex: 1;
    padding: 18px 8px;
    border-radius: 12px;
    font-size: 1rem;
    font-weight: 700;
    cursor: pointer;
    -webkit-tap-highlight-color: rgba(255,255,255,0.1);
    touch-action: manipulation;
    user-select: none;
    -webkit-user-select: none;
  }
  #corr-real   { background: #14532d; color: #86efac; border: 2px solid #16a34a; }
  #corr-screen { background: #450a0a; color: #fca5a5; border: 2px solid #dc2626; }
  #corr-status { font-size: 0.75rem; color: #6b7280; margin-top: 8px; text-align: center; min-height: 18px; }

  #status {
    margin-top: 16px;
    font-size: 0.82rem;
    color: #6b7280;
    height: 20px;
    text-align: center;
  }

  /* upload fallback */
  #upload-section {
    margin-top: 14px;
    width: 100%;
    max-width: 420px;
    text-align: center;
  }
  #upload-section label {
    font-size: 0.8rem;
    color: #4b5563;
    cursor: pointer;
    text-decoration: underline;
  }
  #file-input { display: none; }
</style>
</head>
<body>
<h1>Spot the Fake Photo</h1>
<p class="subtitle">Take a photo — is it real or a screen recapture?</p>

<div id="preview-wrap">
  <video id="preview" autoplay playsinline muted></video>
  <img id="snapshot" alt="captured">
</div>

<button class="btn" id="capture-btn">📸 Capture</button>
<button class="btn" id="retake-btn">↩ Retake</button>

<div id="result-box">
  <div id="result-label">—</div>
  <div id="result-desc"></div>
  <div id="score-bar-bg"><div id="score-bar" style="width:0%"></div></div>
  <div id="score-text"></div>
</div>

<div id="correction-wrap">
  <div id="corr-label">Wrong? Tap to correct &amp; retrain:</div>
  <div id="correction">
    <button class="corr-btn" id="corr-real">✓ It's REAL</button>
    <button class="corr-btn" id="corr-screen">⚠ SCREEN</button>
  </div>
  <div id="corr-status"></div>
</div>

<div id="status"></div>

<div class="upload-section" id="upload-section">
  <label for="file-input">or pick from library</label>
  <input type="file" id="file-input" accept="image/*">
</div>

<canvas id="canvas" style="display:none"></canvas>

<script>
const video      = document.getElementById('preview');
const snapshot   = document.getElementById('snapshot');
const captureBtn = document.getElementById('capture-btn');
const retakeBtn  = document.getElementById('retake-btn');
const resultBox  = document.getElementById('result-box');
const resultLbl  = document.getElementById('result-label');
const resultDesc = document.getElementById('result-desc');
const scoreBar   = document.getElementById('score-bar');
const scoreTxt   = document.getElementById('score-text');
const statusEl   = document.getElementById('status');
const canvas     = document.getElementById('canvas');
const fileInput  = document.getElementById('file-input');
const corrWrap   = document.getElementById('correction-wrap');
const corrReal   = document.getElementById('corr-real');
const corrScreen = document.getElementById('corr-screen');
const corrStatus = document.getElementById('corr-status');
let lastCaptureId = 0;

// Start camera
async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment', width: { ideal: 1920 } },
      audio: false
    });
    video.srcObject = stream;
  } catch (e) {
    statusEl.textContent = 'Camera not available — use "pick from library" below.';
  }
}
startCamera();

captureBtn.addEventListener('click', () => {
  canvas.width  = video.videoWidth  || 1280;
  canvas.height = video.videoHeight || 960;
  canvas.getContext('2d').drawImage(video, 0, 0);
  const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
  snapshot.src = dataUrl;
  snapshot.style.display = 'block';
  captureBtn.style.display = 'none';
  retakeBtn.style.display  = 'block';
  sendImage(dataUrl);
});

retakeBtn.addEventListener('click', () => {
  snapshot.style.display   = 'none';
  captureBtn.style.display = 'block';
  retakeBtn.style.display  = 'none';
  resultBox.style.display  = 'none';
  corrWrap.style.display   = 'none';
  statusEl.textContent = '';
});

fileInput.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (ev) => {
    snapshot.src = ev.target.result;
    snapshot.style.display = 'block';
    captureBtn.style.display = 'none';
    retakeBtn.style.display  = 'block';
    sendImage(ev.target.result);
  };
  reader.readAsDataURL(file);
});

async function sendImage(dataUrl) {
  statusEl.textContent = 'Analysing…';
  resultBox.style.display = 'none';
  try {
    const blob = dataURLtoBlob(dataUrl);
    const form = new FormData();
    form.append('image', blob, 'photo.jpg');

    const t0 = performance.now();
    const resp = await fetch('/predict', { method: 'POST', body: form });
    const ms   = Math.round(performance.now() - t0);
    const data = await resp.json();

    showResult(data.score, data.label, data.ms || ms, data.capture_id || 0);
    statusEl.textContent = `Processed in ${ms} ms`;
  } catch (err) {
    statusEl.textContent = 'Error: ' + err.message;
  }
}

function showResult(score, label, ms, captureId) {
  lastCaptureId = captureId;
  const isScreen = label === 'screen';
  resultBox.className = isScreen ? 'screen' : 'real';
  resultBox.style.display = 'block';
  resultLbl.textContent  = isScreen ? '⚠ SCREEN / FAKE' : '✓ REAL PHOTO';
  resultDesc.textContent = isScreen
    ? 'This looks like a photo of a screen or printout.'
    : 'This looks like a genuine real-world photo.';
  const pct = Math.round(score * 100);
  scoreBar.style.width = pct + '%';
  scoreTxt.textContent = `Screen score: ${pct}%  (raw: ${score.toFixed(4)},  threshold 50%,  ${ms}ms)`;
  corrWrap.style.display = 'block';
  corrStatus.textContent = '';
  corrReal.disabled = false;
  corrScreen.disabled = false;
  setTimeout(() => {
    corrWrap.scrollIntoView({behavior: 'smooth', block: 'nearest'});
  }, 300);
}

async function sendCorrection(trueLabel) {
  corrStatus.textContent = 'Saving + retraining…';
  corrReal.disabled = corrScreen.disabled = true;
  const resp = await fetch('/label', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({label: trueLabel, id: lastCaptureId})
  });
  const data = await resp.json();
  corrStatus.textContent = data.error
    ? 'Error: ' + data.error
    : 'Retrained! ' + (data.retrain_output || '');
  corrReal.disabled = corrScreen.disabled = false;
}

corrReal.addEventListener('click',   () => sendCorrection('real'));
corrScreen.addEventListener('click', () => sendCorrection('screen'));

function dataURLtoBlob(dataurl) {
  const [header, b64] = dataurl.split(',');
  const mime = header.match(/:(.*?);/)[1];
  const binary = atob(b64);
  const arr = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) arr[i] = binary.charCodeAt(i);
  return new Blob([arr], { type: mime });
}
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


DEBUG_DIR    = os.path.join(os.path.dirname(__file__), "debug_captures")
LIVE_REAL_DIR   = os.path.join(os.path.dirname(__file__), "dataset", "real")
LIVE_SCREEN_DIR = os.path.join(os.path.dirname(__file__), "dataset", "screen")
os.makedirs(DEBUG_DIR, exist_ok=True)
_capture_count = 0


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    global _capture_count
    if "image" not in request.files:
        return jsonify({"error": "no image"}), 400

    file = request.files["image"]
    suffix = os.path.splitext(file.filename)[1] or ".jpg"

    # Save a permanent copy for offline inspection
    _capture_count += 1
    debug_path = os.path.join(DEBUG_DIR, f"capture_{_capture_count:03d}{suffix}")
    file.seek(0)
    file.save(debug_path)

    try:
        import time
        t0 = time.time()
        score = predict(debug_path)
        ms = int((time.time() - t0) * 1000)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    label = "screen" if score >= 0.5 else "real"
    print(f"  [{_capture_count:03d}] score={score:.4f} → {label.upper():6s}  ({ms}ms)  {os.path.basename(debug_path)}")
    return jsonify({"score": round(float(score), 4), "label": label, "ms": ms, "capture_id": _capture_count})


@app.route("/label", methods=["POST"])
def label_endpoint():
    """Move the last capture into real/ or screen/ and retrain on the fly."""
    data = request.get_json()
    true_label = data.get("label")  # "real" or "screen"
    capture_id = data.get("id", _capture_count)

    suffix = ".jpg"
    src = os.path.join(DEBUG_DIR, f"capture_{capture_id:03d}{suffix}")
    if not os.path.exists(src):
        # try .jpeg
        src = os.path.join(DEBUG_DIR, f"capture_{capture_id:03d}.jpeg")
    if not os.path.exists(src):
        return jsonify({"error": f"capture {capture_id} not found"}), 404

    dest_dir  = LIVE_SCREEN_DIR if true_label == "screen" else LIVE_REAL_DIR
    dest_name = f"live_{capture_id:03d}.jpg"
    dest_path = os.path.join(dest_dir, dest_name)
    import shutil
    shutil.copy(src, dest_path)

    import subprocess, sys, glob
    # Delete feature cache so it recomputes with the new image
    for f in glob.glob(os.path.join(os.path.dirname(__file__), "model", "features_*.npz")):
        os.unlink(f)
    print(f"  Labelled capture_{capture_id:03d} as {true_label}, retraining …")
    result = subprocess.run(
        [sys.executable, "train.py", "--no-cnn"],
        capture_output=True, text=True, cwd=os.path.dirname(__file__)
    )
    # Reload model
    from predict import _load_model
    import predict as pred_module
    pred_module._scaler, pred_module._clf, pred_module._config = _load_model()

    cv_line = [l for l in result.stdout.splitlines() if "CV accuracy" in l]
    cv_str = cv_line[-1].strip() if cv_line else "?"
    print(f"  Retrain done. {cv_str}")
    return jsonify({"status": "ok", "retrain_output": cv_str})


def local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    ip = local_ip()
    print(f"\n  Open on your phone:  http://{ip}:8080")
    print(f"  (laptop and phone must be on the same WiFi)\n")
    app.run(host="0.0.0.0", port=8080, debug=False)
