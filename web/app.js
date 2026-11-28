const RECORD_DURATION_SEC = 15;
const CLIP_FPS = 30;
const EXPORT_W = 720;
const EXPORT_H = 1280;

const STATE_WAITING = "WAITING";
const STATE_RECORDING = "RECORDING";
const STATE_GENERATING = "GENERATING";
const STATE_PLAYBACK = "PLAYBACK";
const STATE_REVIEW = "REVIEW";

const STYLE_CYCLE = ["sigma", "second", "third"];
const STYLE_AUDIO = {
  sigma: "sigma.mp4",
  second: "second.mp4",
  third: "third.wav",
};

const monitorCanvas = document.getElementById("monitorCanvas");
const ctx = monitorCanvas.getContext("2d", { alpha: false });
const webcamVideo = document.getElementById("webcamVideo");
const pipVideo = document.getElementById("pipVideo");

const startBtn = document.getElementById("startBtn");
const replayBtn = document.getElementById("replayBtn");
const saveBtn = document.getElementById("saveBtn");
const punchBtn = document.getElementById("punchBtn");
const styleSelect = document.getElementById("styleSelect");
const statusText = document.getElementById("statusText");
const phaseText = document.getElementById("phaseText");
const camResBadge = document.getElementById("camResBadge");
const faceAiBadge = document.getElementById("faceAiBadge");
const camSelect = document.getElementById("camSelect");
const permissionOverlay = document.getElementById("permissionOverlay");
const permissionMessage = document.getElementById("permissionMessage");
const retryCamBtn = document.getElementById("retryCamBtn");

// Offscreen canvases for mirrored raw capture, vertical recording crop, and export rendering
const rawCanvas = document.createElement("canvas");
const rawCtx = rawCanvas.getContext("2d", { alpha: false });
const recCanvas = document.createElement("canvas");
recCanvas.width = EXPORT_W;
recCanvas.height = EXPORT_H;
const recCtx = recCanvas.getContext("2d", { alpha: false });
const exportCanvas = document.createElement("canvas");
exportCanvas.width = EXPORT_W;
exportCanvas.height = EXPORT_H;
const exportCtx = exportCanvas.getContext("2d", { alpha: false });

const state = {
  phase: STATE_WAITING,
  camReady: false,
  currentStream: null,
  selectedDeviceId: null,
  blackFrameWarned: false,
  faceDetector: null,
  nativeDetector: null,
  detectBusy: false,
  frameCount: 0,
  faceBox: null, // in rawCanvas coords { x, y, w, h }
  punchStart: 0,
  recordStart: 0,
  lastCaptureTime: 0,
  recordedBlobs: [],
  pendingBlobPromises: [],
  styleIdx: 0,
  activeStyle: "sigma",
  hasCompletedRun: false,
  finalBlob: null,
  finalBlobUrl: null,
  finalMime: "video/webm",
  pipBW: 300,
  pipBH: 300,
  pipH: 180,
};

function setStatus(msg, phaseMsg) {
  statusText.textContent = msg;
  if (phaseMsg) phaseText.textContent = phaseMsg;
}

function getPreferredMimeType() {
  const candidates = [
    "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
    "video/mp4",
    "video/webm;codecs=vp9,opus",
    "video/webm;codecs=vp8,opus",
    "video/webm",
  ];
  for (const mime of candidates) {
    if (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(mime)) {
      return mime;
    }
  }
  return "";
}

async function initFaceDetection() {
  if (state.faceDetector || state.nativeDetector) return;
  faceAiBadge.textContent = "FACE AI: LOADING";
  try {
    const mp = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs");
    const vision = await mp.FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    const modelUrl =
      "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";
    try {
      state.faceDetector = await mp.FaceDetector.createFromOptions(vision, {
        baseOptions: { modelAssetPath: modelUrl, delegate: "GPU" },
        runningMode: "VIDEO",
      });
    } catch (_) {
      state.faceDetector = await mp.FaceDetector.createFromOptions(vision, {
        baseOptions: { modelAssetPath: modelUrl, delegate: "CPU" },
        runningMode: "VIDEO",
      });
    }
    faceAiBadge.textContent = "FACE AI: ON";
  } catch (err) {
    console.warn("MediaPipe FaceDetector unavailable, checking native API:", err);
    if ("FaceDetector" in window) {
      try {
        state.nativeDetector = new window.FaceDetector({ fastMode: true, maxDetectedFaces: 1 });
        faceAiBadge.textContent = "FACE AI: NATIVE";
        return;
      } catch (_) {
        state.nativeDetector = null;
      }
    }
    faceAiBadge.textContent = "FACE AI: CENTER";
  }
}

async function populateCameras(activeTrack) {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === "videoinput");
    const activeId = activeTrack?.getSettings()?.deviceId || state.selectedDeviceId || "";
    camSelect.innerHTML = "";
    cams.forEach((cam, idx) => {
      const opt = document.createElement("option");
      opt.value = cam.deviceId;
      opt.textContent = cam.label || `Camera ${idx + 1}`;
      if (cam.deviceId === activeId) opt.selected = true;
      camSelect.appendChild(opt);
    });
    camSelect.style.display = cams.length > 1 ? "inline-block" : "none";
  } catch (_) {}
}

function syncCanvasResolution(vw, vh) {
  if (!vw || !vh) return;
  if (rawCanvas.width === vw && rawCanvas.height === vh) return;
  rawCanvas.width = vw;
  rawCanvas.height = vh;
  const dispW = Math.min(1080, vw);
  const dispH = Math.round(dispW * (vh / vw));
  monitorCanvas.width = dispW;
  monitorCanvas.height = dispH;
  state.pipH = Math.round(dispH * 0.3);
  camResBadge.textContent = `CAM: ${vw}×${vh}`;
}

async function initCamera(deviceId = null) {
  permissionOverlay.classList.add("hidden");
  setStatus("INITIALIZING CAMERA...", "PHASE 1/4: Requesting HD webcam access");
  state.camReady = false;
  state.blackFrameWarned = false;
  state.faceBox = null;

  if (state.currentStream) {
    state.currentStream.getTracks().forEach((t) => t.stop());
    state.currentStream = null;
  }

  try {
    const videoConstraints = deviceId
      ? { deviceId: { exact: deviceId }, width: { ideal: 1920 }, height: { ideal: 1080 } }
      : { width: { ideal: 1920 }, height: { ideal: 1080 }, facingMode: "user" };
    const stream = await navigator.mediaDevices.getUserMedia({
      video: videoConstraints,
      audio: false,
    });
    state.currentStream = stream;
    const track = stream.getVideoTracks()[0];
    state.selectedDeviceId = track?.getSettings()?.deviceId || deviceId;

    webcamVideo.srcObject = stream;
    await new Promise((resolve) => {
      if (webcamVideo.readyState >= 1 && webcamVideo.videoWidth > 0) {
        resolve();
        return;
      }
      const onReady = () => {
        webcamVideo.removeEventListener("loadedmetadata", onReady);
        resolve();
      };
      webcamVideo.addEventListener("loadedmetadata", onReady);
      setTimeout(resolve, 1500);
    });
    await webcamVideo.play();

    const settings = track?.getSettings() || {};
    const vw = webcamVideo.videoWidth || settings.width || 1280;
    const vh = webcamVideo.videoHeight || settings.height || 720;
    syncCanvasResolution(vw, vh);

    await populateCameras(track);

    state.camReady = true;
    startBtn.disabled = false;
    startBtn.textContent = "▶ START";
    setStatus(
      "READY — Click START to record, edit & add music",
      "PHASE 1/4: STANDBY — Click START when ready"
    );

    initFaceDetection();
  } catch (err) {
    console.error("Camera error:", err);
    camResBadge.textContent = "CAM: BLOCKED";
    permissionMessage.textContent =
      "Camera access is required to record. Please allow camera permission in your browser and click Enable Camera.";
    permissionOverlay.classList.remove("hidden");
    setStatus("CAMERA BLOCKED — Allow webcam access to continue", "PHASE 1/4: Waiting for camera permission");
  }
}

function updateFaceBox(nowMs) {
  if (state.detectBusy || (!state.faceDetector && !state.nativeDetector)) return;
  if (state.frameCount % 4 !== 0) return;

  let detected = null;
  if (state.faceDetector) {
    try {
      const res = state.faceDetector.detectForVideo(rawCanvas, nowMs);
      if (res.detections && res.detections.length > 0) {
        const best = res.detections.reduce((a, b) =>
          a.boundingBox.width * a.boundingBox.height >= b.boundingBox.width * b.boundingBox.height ? a : b
        );
        const bb = best.boundingBox;
        detected = { x: bb.originX, y: bb.originY, w: bb.width, h: bb.height };
      }
    } catch (_) {
      // Ignore transient frame detection glitches
    }
  } else if (state.nativeDetector) {
    state.detectBusy = true;
    state.nativeDetector
      .detect(rawCanvas)
      .then((faces) => {
        if (faces && faces.length > 0) {
          const bb = faces[0].boundingBox;
          smoothSetFaceBox({ x: bb.x, y: bb.y, w: bb.width, h: bb.height });
        }
      })
      .catch(() => {})
      .finally(() => {
        state.detectBusy = false;
      });
    return;
  }

  if (detected) {
    smoothSetFaceBox(detected);
  }
}

function smoothSetFaceBox(next) {
  if (!state.faceBox) {
    state.faceBox = next;
    return;
  }
  const a = 0.25;
  state.faceBox = {
    x: state.faceBox.x + a * (next.x - state.faceBox.x),
    y: state.faceBox.y + a * (next.y - state.faceBox.y),
    w: state.faceBox.w + a * (next.w - state.faceBox.w),
    h: state.faceBox.h + a * (next.h - state.faceBox.h),
  };
}

function captureCroppedVerticalFrame() {
  const rw = rawCanvas.width;
  const rh = rawCanvas.height;
  const targetAspect = EXPORT_W / EXPORT_H;
  const srcAspect = rw / rh;

  const cx = state.faceBox ? state.faceBox.x + state.faceBox.w / 2 : rw / 2;
  const cy = state.faceBox ? state.faceBox.y + state.faceBox.h / 2 : rh / 2;

  let sx = 0;
  let sy = 0;
  let sw = rw;
  let sh = rh;

  if (srcAspect > targetAspect) {
    sw = Math.round(rh * targetAspect);
    sx = Math.max(0, Math.min(rw - sw, Math.round(cx - sw / 2)));
  } else {
    sh = Math.round(rw / targetAspect);
    sy = Math.max(0, Math.min(rh - sh, Math.round(cy - sh / 2)));
  }

  recCtx.drawImage(rawCanvas, sx, sy, sw, sh, 0, 0, EXPORT_W, EXPORT_H);
  const p = new Promise((resolve) => {
    recCanvas.toBlob(
      (blob) => {
        if (blob) state.recordedBlobs.push(blob);
        resolve();
      },
      "image/jpeg",
      0.9
    );
  });
  state.pendingBlobPromises.push(p);
}

function drawHudCube(targetCtx, boxOnDisplay) {
  const scale = 0.8;
  const cx = boxOnDisplay.x + boxOnDisplay.w / 2;
  const cy = boxOnDisplay.y + boxOnDisplay.h / 2;
  const w = boxOnDisplay.w * scale * 1.2;
  const h = boxOnDisplay.h * scale * 1.2;
  const x = cx - w / 2;
  const y = cy - h / 2;

  const ox = w * 0.2;
  const oy = h * 0.15;

  const front = [
    [x, y],
    [x + w, y],
    [x + w, y + h],
    [x, y + h],
  ];
  const back = [
    [x + ox, y - oy],
    [x + w + ox, y - oy],
    [x + w + ox, y + h - oy],
    [x + ox, y + h - oy],
  ];

  targetCtx.save();
  targetCtx.strokeStyle = "#64ff64";
  targetCtx.lineWidth = 1.5;
  for (let i = 0; i < 4; i++) {
    targetCtx.beginPath();
    targetCtx.moveTo(front[i][0], front[i][1]);
    targetCtx.lineTo(back[i][0], back[i][1]);
    targetCtx.stroke();
  }

  targetCtx.beginPath();
  back.forEach(([px, py], i) => (i === 0 ? targetCtx.moveTo(px, py) : targetCtx.lineTo(px, py)));
  targetCtx.closePath();
  targetCtx.stroke();

  targetCtx.lineWidth = 2;
  targetCtx.beginPath();
  front.forEach(([px, py], i) => (i === 0 ? targetCtx.moveTo(px, py) : targetCtx.lineTo(px, py)));
  targetCtx.closePath();
  targetCtx.stroke();

  targetCtx.fillStyle = "#64ff64";
  targetCtx.font = "bold 12px Consolas, monospace";
  targetCtx.fillText("SUBJECT - LOCKED", x, y + h + 18);
  targetCtx.restore();
}

function drawWireframePipCube(x, y, w, h, isGenerating) {
  ctx.save();
  ctx.fillStyle = "#000000";
  ctx.fillRect(x, y, w, h);

  const speed = isGenerating ? 5.0 : 1.0;
  const color = isGenerating ? "#ef4444" : "#22c55e";
  const label = isGenerating ? "GENERATING EDIT..." : "WAITING...";
  const t = performance.now() * 0.001 * speed;
  const rx = t * 0.5;
  const ry = t * 0.8;

  const cx = x + w / 2;
  const cy = y + h / 2;
  const size = Math.min(w, h) * 0.28;
  const pts = [
    [-1, -1, -1],
    [1, -1, -1],
    [1, 1, -1],
    [-1, 1, -1],
    [-1, -1, 1],
    [1, -1, 1],
    [1, 1, 1],
    [-1, 1, 1],
  ];

  const cosX = Math.cos(rx);
  const sinX = Math.sin(rx);
  const cosY = Math.cos(ry);
  const sinY = Math.sin(ry);

  const proj = pts.map(([px, py, pz]) => {
    const yn = py * cosX - pz * sinX;
    const zn = py * sinX + pz * cosX;
    const xn = px * cosY + zn * sinY;
    return [cx + xn * size, cy + yn * size];
  });

  const edges = [
    [0, 1], [1, 2], [2, 3], [3, 0],
    [4, 5], [5, 6], [6, 7], [7, 4],
    [0, 4], [1, 5], [2, 6], [3, 7],
  ];

  ctx.strokeStyle = color;
  ctx.lineWidth = isGenerating ? 2.5 : 2;
  for (const [a, b] of edges) {
    ctx.beginPath();
    ctx.moveTo(proj[a][0], proj[a][1]);
    ctx.lineTo(proj[b][0], proj[b][1]);
    ctx.stroke();
  }

  ctx.fillStyle = color;
  ctx.font = "bold 13px Consolas, monospace";
  ctx.fillText(label, x + 10, y + h - 14);
  ctx.restore();
}

function drawVignetteAndBars(targetCtx, w, h, strength = 0.42) {
  const grad = targetCtx.createRadialGradient(w / 2, h / 2, w * 0.25, w / 2, h / 2, Math.max(w, h) * 0.7);
  grad.addColorStop(0, "rgba(0,0,0,0)");
  grad.addColorStop(1, `rgba(0,0,0,${strength})`);
  targetCtx.fillStyle = grad;
  targetCtx.fillRect(0, 0, w, h);

  const bar = Math.round(h * 0.06);
  targetCtx.fillStyle = "#000000";
  targetCtx.fillRect(0, 0, w, bar);
  targetCtx.fillRect(0, h - bar, w, bar);
}

function renderStandbyScreen(w, h) {
  ctx.fillStyle = "#322d28";
  ctx.fillRect(0, 0, w, h);
  const cx = w / 2;
  const cy = h / 2;
  const r = 90;

  ctx.strokeStyle = "#96ff96";
  ctx.lineWidth = 2;
  ctx.beginPath();
  [30, 90, 150, 210, 270, 330].forEach((deg, idx) => {
    const px = cx + r * Math.cos((deg * Math.PI) / 180);
    const py = cy + r * Math.sin((deg * Math.PI) / 180);
    if (idx === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.closePath();
  ctx.stroke();

  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 26px Consolas, monospace";
  ctx.textAlign = "center";
  ctx.fillText("INITIALIZING . . .", cx, cy + 8);
  ctx.textAlign = "left";
}

function renderMonitorFrame(nowMs) {
  const w = monitorCanvas.width;
  const h = monitorCanvas.height;

  if (!state.camReady || webcamVideo.readyState < 2 || webcamVideo.videoWidth === 0) {
    renderStandbyScreen(w, h);
    requestAnimationFrame(renderMonitorFrame);
    return;
  }

  if (webcamVideo.videoWidth !== rawCanvas.width || webcamVideo.videoHeight !== rawCanvas.height) {
    syncCanvasResolution(webcamVideo.videoWidth, webcamVideo.videoHeight);
  }

  // Draw mirrored full-resolution frame onto rawCanvas
  rawCtx.save();
  rawCtx.translate(rawCanvas.width, 0);
  rawCtx.scale(-1, 1);
  rawCtx.drawImage(webcamVideo, 0, 0, rawCanvas.width, rawCanvas.height);
  rawCtx.restore();

  state.frameCount += 1;
  if (state.frameCount === 60 && !state.blackFrameWarned && state.phase === STATE_WAITING) {
    const sample = rawCtx.getImageData(
      Math.floor(rawCanvas.width / 2),
      Math.floor(rawCanvas.height / 2),
      16,
      16
    ).data;
    let maxVal = 0;
    for (let i = 0; i < sample.length; i += 4) {
      maxVal = Math.max(maxVal, sample[i], sample[i + 1], sample[i + 2]);
    }
    if (maxVal === 0) {
      state.blackFrameWarned = true;
      setStatus(
        "CAMERA SHOWING BLACK — Switch camera above or check laptop privacy shutter / other apps",
        "PHASE 1/4: STANDBY — No image signal from active camera"
      );
    }
  }
  updateFaceBox(nowMs);

  // Capture raw cropped frame BEFORE live effects when recording (~25-30 fps target)
  if (state.phase === STATE_RECORDING) {
    const elapsedSec = (nowMs - state.recordStart) / 1000;
    if (nowMs - state.lastCaptureTime >= 33) {
      state.lastCaptureTime = nowMs;
      captureCroppedVerticalFrame();
    }
    if (elapsedSec >= RECORD_DURATION_SEC) {
      finishRecordingAndGenerate();
    }
  }

  // Punch zoom animation
  let zoom = 1.0;
  let inPunch = false;
  if (state.punchStart) {
    const el = (nowMs - state.punchStart) / 1000;
    if (el < 0.35) {
      const prog = el / 0.35;
      zoom = 1.0 + 0.18 * (1 - Math.pow(1 - prog, 3));
      inPunch = true;
    } else {
      state.punchStart = 0;
    }
  }

  // Draw live preview with cinematic grade
  ctx.save();
  ctx.filter = "contrast(1.12) saturate(0.88) brightness(0.96)";
  const zw = w / zoom;
  const zh = h / zoom;
  const zx = (w - zw) / 2;
  const zy = (h - zh) / 2;
  ctx.drawImage(rawCanvas, (zx / w) * rawCanvas.width, (zy / h) * rawCanvas.height, (zw / w) * rawCanvas.width, (zh / h) * rawCanvas.height, 0, 0, w, h);
  ctx.filter = "none";

  if (inPunch) {
    ctx.globalCompositeOperation = "screen";
    ctx.globalAlpha = 0.28;
    ctx.drawImage(monitorCanvas, 6, 0);
    ctx.drawImage(monitorCanvas, -6, 0);
    ctx.globalAlpha = 1.0;
    ctx.globalCompositeOperation = "source-over";
  }
  ctx.restore();

  if (state.faceBox) {
    drawHudCube(ctx, {
      x: (state.faceBox.x / rawCanvas.width) * w,
      y: (state.faceBox.y / rawCanvas.height) * h,
      w: (state.faceBox.w / rawCanvas.width) * w,
      h: (state.faceBox.h / rawCanvas.height) * h,
    });
  }

  // Status label + recording progress bar
  let hudLabel = "";
  let hudColor = "#00ffff";
  if (state.phase === STATE_WAITING) {
    hudLabel = "STANDBY - CLICK START";
    hudColor = "#00ffff";
  } else if (state.phase === STATE_RECORDING) {
    hudLabel = "REC";
    hudColor = "#ef4444";
  } else if (state.phase === STATE_PLAYBACK) {
    hudLabel = "PLAYBACK";
    hudColor = "#22c55e";
  } else if (state.phase === STATE_REVIEW) {
    hudLabel = "EDIT READY";
    hudColor = "#34d399";
  }

  if (hudLabel) {
    ctx.save();
    ctx.fillStyle = hudColor;
    ctx.font = "bold 26px Consolas, monospace";
    ctx.fillText(hudLabel, 28, 72);
    ctx.restore();
  }

  if (state.phase === STATE_RECORDING) {
    const elapsed = Math.min(RECORD_DURATION_SEC, (nowMs - state.recordStart) / 1000);
    const prog = elapsed / RECORD_DURATION_SEC;
    const remaining = Math.max(0, RECORD_DURATION_SEC - elapsed);
    ctx.save();
    ctx.fillStyle = "#00c8ff";
    ctx.fillRect(20, 42, (w - 40) * prog, 7);
    ctx.strokeStyle = "#64ff64";
    ctx.strokeRect(20, 42, w - 40, 7);
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 12px Consolas, monospace";
    ctx.fillText(`REC ${remaining.toFixed(0)}s`, 24, 37);
    ctx.restore();
  }

  // Animated Picture-in-Picture overlay
  const showEditPip = state.phase === STATE_PLAYBACK || state.phase === STATE_REVIEW;
  const targetBW = showEditPip ? 720 : 300;
  const targetBH = showEditPip ? 1280 : 300;
  const targetH = showEditPip ? h * 0.8 : h * 0.3;

  state.pipBW += (targetBW - state.pipBW) * 0.15;
  state.pipBH += (targetBH - state.pipBH) * 0.15;
  state.pipH += (targetH - state.pipH) * 0.15;

  const pipH = Math.round(state.pipH);
  const pipW = Math.round(state.pipBW * (pipH / state.pipBH));
  const pipX = w - 20 - pipW;
  const pipY = 42;

  if (showEditPip && pipVideo.readyState >= 2) {
    ctx.drawImage(pipVideo, pipX, pipY, pipW, pipH);
  } else {
    drawWireframePipCube(pipX, pipY, pipW, pipH, state.phase === STATE_GENERATING);
  }

  ctx.strokeStyle = "#00ffff";
  ctx.lineWidth = 2;
  ctx.strokeRect(pipX, pipY, pipW, pipH);

  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 13px Consolas, monospace";
  ctx.fillText(showEditPip ? "EDIT" : "CAM 01", w - 72, pipY - 8);

  drawVignetteAndBars(ctx, w, h, 0.42);
  requestAnimationFrame(renderMonitorFrame);
}

function buildEditTimeline(bitmaps, style, durationSec) {
  const totalFrames = Math.max(90, Math.round(durationSec * CLIP_FPS));
  const timeline = [];
  const n = bitmaps.length;

  if (style === "sigma") {
    const segLen = Math.floor(totalFrames / 6);
    const clipRanges = [];
    for (let c = 0; c < 6; c++) {
      const start = Math.floor(Math.random() * Math.max(1, n - segLen));
      clipRanges.push({ start, len: Math.min(segLen, n - start) });
    }
    for (let f = 0; f < totalFrames; f++) {
      const ci = Math.min(5, Math.floor(f / segLen));
      const local = f - ci * segLen;
      const tNorm = local / Math.max(1, segLen - 1);
      // Speed ramp (fast ends, slow middle)
      const ramp = tNorm < 0.2 ? tNorm * 2.0 : tNorm < 0.8 ? 0.4 + (tNorm - 0.2) * 0.33 : 0.6 + (tNorm - 0.8) * 2.0;
      const range = clipRanges[ci];
      const idx = Math.min(n - 1, range.start + Math.floor(ramp * Math.max(1, range.len - 1)));
      const fadeEdge = Math.min(local, segLen - 1 - local);
      const brightness = fadeEdge < 6 ? fadeEdge / 6 : 1;
      timeline.push({
        bmp: bitmaps[idx],
        zoom: ci % 2 === 0 ? 1.15 : 1.0,
        filter: `contrast(1.16) saturate(0.84) brightness(${(0.95 * brightness).toFixed(2)})`,
        flash: 0,
        shake: false,
        wasted: false,
        cutout: false,
        wipeNext: null,
      });
    }
  } else if (style === "second") {
    const introFrames = Math.min(totalFrames, 90);
    const introStart = 0;
    const cutLen = 18; // 0.6s cuts
    const cutStarts = Array.from({ length: 16 }, () => Math.floor(Math.random() * Math.max(1, n - cutLen)));
    for (let f = 0; f < totalFrames; f++) {
      if (f < introFrames) {
        const p = f / introFrames;
        const idx = Math.min(n - 1, introStart + Math.floor(p * Math.min(n - 1, introFrames)));
        timeline.push({
          bmp: bitmaps[idx],
          zoom: 1.0 + p * 0.1,
          filter: "contrast(1.1) saturate(1.08) sepia(0.16) brightness(0.98)",
          flash: f > introFrames - 6 ? (f - (introFrames - 6)) / 6 : 0,
          shake: false,
          wasted: false,
          cutout: false,
          wipeNext: null,
        });
      } else {
        const rel = f - introFrames;
        const ci = Math.floor(rel / cutLen) % cutStarts.length;
        const local = rel % cutLen;
        const p = local / cutLen;
        const idx = Math.min(n - 1, cutStarts[ci] + local);
        const flash = local < 4 ? 1 - local / 4 : local > cutLen - 4 ? (local - (cutLen - 4)) / 4 : 0;
        timeline.push({
          bmp: bitmaps[idx],
          zoom: 1.0 + p * 0.12 + flash * 0.2,
          filter: "contrast(1.1) saturate(1.08) sepia(0.16) brightness(0.98)",
          flash: flash * 0.75,
          shake: false,
          wasted: false,
          cutout: false,
          wipeNext: null,
        });
      }
    }
  } else {
    // "third" — Phonk Zoom: 3s intro + 14 rapid 0.5s micro-cuts with wipes, shakes, wasted, cutout slide
    const introLen = Math.min(90, totalFrames);
    const cutLen = 15;
    const numCuts = Math.max(1, Math.ceil((totalFrames - introLen) / cutLen));
    const wastedSet = new Set([1, 7]);
    const cutoutSet = new Set([3, 10]);

    for (let f = 0; f < totalFrames; f++) {
      if (f < introLen) {
        const p = f / Math.max(1, introLen);
        const idx = Math.min(n - 1, Math.floor(p * Math.min(n - 1, introLen)));
        timeline.push({
          bmp: bitmaps[idx],
          zoom: 1.0 + p * 0.08,
          filter: "contrast(1.08)",
          flash: 0,
          shake: false,
          wasted: false,
          cutout: false,
          wipeNext: null,
        });
      } else {
        const rel = f - introLen;
        const ci = Math.min(numCuts - 1, Math.floor(rel / cutLen));
        const local = rel % cutLen;
        const p = local / cutLen;
        const baseIdx = Math.min(n - 1, Math.floor(((introLen + ci * cutLen) % n)));
        const idx = Math.min(n - 1, baseIdx + Math.min(local, n - 1 - baseIdx));
        const prevIdx = Math.max(0, idx - 4);
        timeline.push({
          bmp: bitmaps[idx],
          prevBmp: bitmaps[prevIdx],
          zoom: 1.0 + p * 0.1,
          filter: wastedSet.has(ci) && local > 0 && local < 12 ? "grayscale(1) contrast(1.5)" : "contrast(1.1)",
          flash: wastedSet.has(ci) && local === 0 ? 1 : 0,
          shake: local === 4 || local === 5,
          wasted: wastedSet.has(ci) && local > 0 && local < 12 ? local / 11 : false,
          cutout: cutoutSet.has(ci) ? Math.min(1, local / (cutLen * 0.45)) : false,
          wipeProgress: local < 4 ? (local + 1) / 4 : null,
        });
      }
    }
  }

  return timeline;
}

function drawEditStep(step) {
  const w = EXPORT_W;
  const h = EXPORT_H;
  exportCtx.clearRect(0, 0, w, h);

  exportCtx.save();
  exportCtx.filter = step.filter || "none";

  const drawZoomed = (bmp, zoom, dx = 0, dy = 0) => {
    const sw = bmp.width / zoom;
    const sh = bmp.height / zoom;
    const sx = (bmp.width - sw) / 2;
    const sy = (bmp.height - sh) / 2;
    exportCtx.drawImage(bmp, sx, sy, sw, sh, dx, dy, w, h);
  };

  if (step.wipeProgress !== null && step.wipeProgress !== undefined && step.prevBmp) {
    drawZoomed(step.prevBmp, 1.0);
    const yOff = Math.round(h * (1 - step.wipeProgress));
    if (yOff < h) {
      exportCtx.save();
      exportCtx.beginPath();
      exportCtx.rect(0, yOff, w, h - yOff);
      exportCtx.clip();
      drawZoomed(step.bmp, step.zoom);
      exportCtx.restore();
    }
  } else if (step.shake) {
    const dx = (Math.random() - 0.5) * 26;
    const dy = (Math.random() - 0.5) * 26;
    drawZoomed(step.bmp, step.zoom, dx, dy);
  } else {
    drawZoomed(step.bmp, step.zoom);
  }
  exportCtx.restore();

  if (step.cutout !== false && step.cutout !== undefined) {
    const ease = 1 - Math.pow(1 - step.cutout, 3);
    const cw = w * 0.85;
    const ch = h * 0.65;
    const cx = w / 2;
    const cy = h + ch * 0.35 - ease * ch * 0.8;

    exportCtx.save();
    exportCtx.beginPath();
    exportCtx.ellipse(cx, cy, cw * 0.42, ch * 0.48, 0, 0, Math.PI * 2);
    exportCtx.clip();
    exportCtx.drawImage(step.bmp, 0, 0, step.bmp.width, step.bmp.height, cx - cw / 2, cy - ch / 2, cw, ch);
    exportCtx.restore();
  }

  if (step.wasted !== false && step.wasted !== undefined) {
    const prog = Math.min(1, step.wasted * 2);
    const g = Math.round(255 * (1 - prog) + 40 * prog);
    const b = Math.round(255 * (1 - prog) + 40 * prog);
    exportCtx.save();
    exportCtx.font = "900 96px Impact, Arial Black, sans-serif";
    exportCtx.textAlign = "center";
    exportCtx.lineWidth = 10;
    exportCtx.strokeStyle = "#000000";
    exportCtx.strokeText("WASTED", w / 2, h / 2);
    exportCtx.fillStyle = `rgb(255, ${g}, ${b})`;
    exportCtx.fillText("WASTED", w / 2, h / 2);
    exportCtx.restore();
  }

  if (step.flash > 0) {
    exportCtx.fillStyle = `rgba(255,255,255,${step.flash.toFixed(2)})`;
    exportCtx.fillRect(0, 0, w, h);
  }

  drawVignetteAndBars(exportCtx, w, h, 0.38);
}

async function finishRecordingAndGenerate() {
  state.phase = STATE_GENERATING;
  startBtn.disabled = true;
  startBtn.textContent = "⚙ EDITING...";
  setStatus("GENERATING EDIT & ADDING MUSIC...", "PHASE 3/4: Compiling edit & muxing soundtrack");

  await Promise.all(state.pendingBlobPromises);
  state.pendingBlobPromises = [];

  if (state.recordedBlobs.length === 0) {
    state.phase = STATE_WAITING;
    startBtn.disabled = false;
    startBtn.textContent = "▶ START";
    styleSelect.disabled = false;
    setStatus("NO FRAMES CAPTURED — Click START to try again", "PHASE 1/4: STANDBY");
    return;
  }

  const waitingAudio = new Audio("waiting.wav");
  waitingAudio.loop = true;
  waitingAudio.play().catch(() => {});

  let audioCtx = null;
  let bitmaps = [];

  try {
    setStatus("EDIT: Decoding captured HD frames...", "PHASE 3/4: Preparing frames");
    bitmaps = await Promise.all(state.recordedBlobs.map((b) => createImageBitmap(b)));
    state.recordedBlobs = [];

    const audioSrcPath = STYLE_AUDIO[state.activeStyle];
    setStatus(`EDIT: Loading ${audioSrcPath} soundtrack...`, "PHASE 3/4: Syncing music");

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioCtx();
    let audioBuffer = null;
    let durationSec = 10.0;

    try {
      const resp = await fetch(audioSrcPath);
      if (resp.ok) {
        const arrBuf = await resp.arrayBuffer();
        audioBuffer = await audioCtx.decodeAudioData(arrBuf);
        durationSec = Math.min(12.5, Math.max(6.0, audioBuffer.duration));
      }
    } catch (audioErr) {
      console.warn("Audio fetch/decode warning:", audioErr);
    }

    const timeline = buildEditTimeline(bitmaps, state.activeStyle, durationSec);

    const canvasStream = exportCanvas.captureStream(CLIP_FPS);
    const tracks = [...canvasStream.getVideoTracks()];

    let audioSource = null;
    if (audioBuffer) {
      const dest = audioCtx.createMediaStreamDestination();
      audioSource = audioCtx.createBufferSource();
      audioSource.buffer = audioBuffer;
      audioSource.connect(dest);
      tracks.push(...dest.stream.getAudioTracks());
    }

    const combinedStream = new MediaStream(tracks);
    const mime = getPreferredMimeType();
    const recOpts = mime
      ? { mimeType: mime, videoBitsPerSecond: 4_500_000 }
      : { videoBitsPerSecond: 4_500_000 };
    const recorder = new MediaRecorder(combinedStream, recOpts);
    const chunks = [];
    recorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) chunks.push(e.data);
    };

    const recordedDone = new Promise((resolve) => {
      recorder.onstop = () => resolve();
    });

    // Draw initial frame before starting recorder
    drawEditStep(timeline[0]);
    recorder.start(100);
    if (audioSource) audioSource.start();

    const startTime = performance.now();
    await new Promise((resolve) => {
      let frameIdx = 0;
      const timer = setInterval(() => {
        const targetIdx = Math.floor(((performance.now() - startTime) / 1000) * CLIP_FPS);
        if (targetIdx >= timeline.length) {
          clearInterval(timer);
          resolve();
          return;
        }
        if (targetIdx >= frameIdx) {
          frameIdx = targetIdx;
          drawEditStep(timeline[frameIdx]);
          if (frameIdx % 15 === 0) {
            const pct = Math.round((frameIdx / timeline.length) * 100);
            setStatus(`EDIT: Rendering & adding music (${pct}%)...`, "PHASE 3/4: GENERATING EDIT");
          }
        }
      }, 16);
    });

    if (audioSource) {
      try { audioSource.stop(); } catch (_) {}
    }
    recorder.stop();
    await recordedDone;

    state.finalMime = recorder.mimeType || mime || "video/webm";
    state.finalBlob = new Blob(chunks, { type: state.finalMime });
    if (state.finalBlobUrl) URL.revokeObjectURL(state.finalBlobUrl);
    state.finalBlobUrl = URL.createObjectURL(state.finalBlob);

    waitingAudio.pause();
    const chime = new Audio("confim.wav");
    chime.play().catch(() => {});

    startPlayback();
  } catch (err) {
    console.error("Generation failed:", err);
    waitingAudio.pause();
    state.phase = STATE_WAITING;
    startBtn.disabled = false;
    startBtn.textContent = "▶ START";
    styleSelect.disabled = false;
    setStatus(`EDIT FAILED: ${err.message}`, "PHASE 1/4: STANDBY — Click START to retry");
  } finally {
    bitmaps.forEach((b) => {
      try { b.close(); } catch (_) {}
    });
    if (audioCtx) {
      audioCtx.close().catch(() => {});
    }
  }
}

async function startPlayback() {
  if (!state.finalBlobUrl) return;
  state.hasCompletedRun = true;
  state.phase = STATE_PLAYBACK;

  pipVideo.pause();
  pipVideo.src = state.finalBlobUrl;
  pipVideo.currentTime = 0;
  pipVideo.muted = false;

  try {
    await pipVideo.play();
  } catch (err) {
    console.warn("Playback autoplay fallback muted:", err);
    pipVideo.muted = true;
    await pipVideo.play().catch(() => {});
  }

  startBtn.disabled = false;
  startBtn.textContent = "▶ START NEW";
  replayBtn.disabled = false;
  saveBtn.disabled = false;
  styleSelect.disabled = false;
  setStatus(
    `▶ PLAYING ${state.activeStyle.toUpperCase()} EDIT — Click SAVE VIDEO if you like it!`,
    "PHASE 4/4: PLAYBACK — Watch edit in PIP or click SAVE VIDEO"
  );
}

pipVideo.addEventListener("ended", () => {
  if (state.phase === STATE_PLAYBACK) {
    state.phase = STATE_REVIEW;
    setStatus(
      `✓ ${state.activeStyle.toUpperCase()} EDIT READY — Click SAVE VIDEO to keep it`,
      "PHASE 4/4: REVIEW — Save your edit, Replay, or Start a new recording"
    );
  }
});

startBtn.addEventListener("click", () => {
  if (!state.camReady || state.phase === STATE_RECORDING || state.phase === STATE_GENERATING) return;

  pipVideo.pause();
  const chosen = styleSelect.value;
  if (chosen === "auto") {
    if (state.hasCompletedRun) {
      state.styleIdx = (state.styleIdx + 1) % STYLE_CYCLE.length;
    }
    state.activeStyle = STYLE_CYCLE[state.styleIdx];
  } else {
    state.activeStyle = chosen;
  }

  state.recordedBlobs = [];
  state.pendingBlobPromises = [];
  state.recordStart = performance.now();
  state.lastCaptureTime = 0;
  state.phase = STATE_RECORDING;

  startBtn.disabled = true;
  startBtn.textContent = "● RECORDING...";
  replayBtn.disabled = true;
  saveBtn.disabled = true;
  styleSelect.disabled = true;

  setStatus(
    `● REC (${state.activeStyle.toUpperCase()}) — Recording for ${RECORD_DURATION_SEC}s...`,
    `PHASE 2/4: RECORDING (${RECORD_DURATION_SEC}s)`
  );
});

replayBtn.addEventListener("click", () => {
  if (!state.finalBlobUrl || state.phase === STATE_RECORDING || state.phase === STATE_GENERATING) return;
  startPlayback();
});

saveBtn.addEventListener("click", async () => {
  if (!state.finalBlob) return;

  pipVideo.pause();
  if (state.phase === STATE_PLAYBACK) {
    state.phase = STATE_REVIEW;
  }

  const ext = state.finalMime.includes("mp4") ? "mp4" : "webm";
  const ts = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  const filename = `aurafarming_${state.activeStyle}_${ts}.${ext}`;

  if (window.showSaveFilePicker) {
    try {
      const handle = await window.showSaveFilePicker({
        suggestedName: filename,
        types: [
          {
            description: ext === "mp4" ? "MP4 Video" : "WebM Video",
            accept: { [ext === "mp4" ? "video/mp4" : "video/webm"]: [`.${ext}`] },
          },
        ],
      });
      const writable = await handle.createWritable();
      await writable.write(state.finalBlob);
      await writable.close();
      setStatus(`✓ SAVED: ${filename}`, "SAVED — Click REPLAY, SAVE VIDEO again, or START NEW");
      return;
    } catch (err) {
      if (err.name === "AbortError") return;
      console.warn("Save picker fallback to download:", err);
    }
  }

  const a = document.createElement("a");
  a.href = state.finalBlobUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setStatus(`✓ DOWNLOADED: ${filename}`, "SAVED — Click REPLAY, SAVE VIDEO again, or START NEW");
});

punchBtn.addEventListener("click", () => {
  state.punchStart = performance.now();
});

window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && e.target.tagName !== "SELECT" && e.target.tagName !== "BUTTON") {
    e.preventDefault();
    state.punchStart = performance.now();
  }
});

retryCamBtn.addEventListener("click", () => initCamera(state.selectedDeviceId));
camSelect.addEventListener("change", () => {
  if (camSelect.value) initCamera(camSelect.value);
});

requestAnimationFrame(renderMonitorFrame);
initCamera();
