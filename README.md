# AuraFarming Auto-Editor

**Live Web App (GitHub Pages):** https://b-dinesh9.github.io/Aurafarming/

AuraFarming is a real-time videographer and cinematic editor available both as a **Browser Web App** (runs statically on GitHub Pages) and a **Python Desktop App** (`face_monitor.py`). It tracks your face from your webcam, records short clips, applies stylized Reels/TikTok-style edits synced to music, previews the result in a floating PiP player, and lets you save the video.

---

## Features

- **Real-Time Face Tracking & 3D HUD**: Locks onto your face (MediaPipe BlazeFace / native `FaceDetector` in browser; OpenCV Haar Cascades on desktop) with a futuristic 3D wireframe HUD cube and smoothed `720x1280` vertical framing.
- **Interactive Studio Controls**:
  - **`▶ START`**: Records a 15-second take (`1080p` → `720x1280` vertical), edits the clips, and syncs the selected music track.
  - **`Edit & Music` Selector**: Choose **`Auto (Cycle)`**, **`Sigma`**, **`Warm (Second)`**, or **`Phonk Zoom`**.
  - **`↻ REPLAY`**: Rewatch the generated edit and music in the Picture-in-Picture (PiP) player without re-recording.
  - **`💾 SAVE VIDEO`**: Save the edited video file (with audio) directly to your device.
  - **Spacebar / `⚡ PUNCH ZOOM`**: Trigger a punch-zoom and chromatic split effect on the live view.
- **3-Style Dynamic Engine**:
  1. **Sigma Edit**: Moody desaturated grade, sharpening, speed ramps, and dip-to-black transitions (`sigma.mp4`).
  2. **Warm (`Second`) Edit**: Warm filmic tone, Ken Burns push-in zoom, and zoom-flash cuts (`second.mp4`).
  3. **Phonk Zoom (`Third`) Edit**: Fast 10-second montage with micro-cuts, vertical slide wipes, impact shakes, sliding face cutouts, and "WASTED" stingers (`third.wav`).

---

## Option 1: Browser Web App (GitHub Pages)

The web version lives in `index.html`, `web/app.js`, and `web/styles.css` and runs entirely client-side in Chrome/Edge/Firefox/Safari using WebRTC (`getUserMedia`), HTML5 `<canvas>`, Web Audio API, and `MediaRecorder`.

### Enable the GitHub Pages Live Link
If `https://b-dinesh9.github.io/Aurafarming/` shows a 404, turn on Pages once in GitHub:
1. Open **https://github.com/B-DINESH9/Aurafarming/settings/pages**.
2. Under **Build and deployment → Source**, choose **Deploy from a branch**.
3. Select Branch **`main`** and folder **`/ (root)`**, then click **Save**.
4. Wait ~1 minute and refresh **https://b-dinesh9.github.io/Aurafarming/**.

---

## Option 2: Python Desktop App

### Requirements
- **Python**: 3.10 – 3.12 (with `tkinter`)
- **Python packages** ([`requirements.txt`](requirements.txt)):
  - `opencv-python>=4.8.0,<5` *(OpenCV `4.x` required for `cv2.CascadeClassifier`)*
  - `pillow>=10.0.0`
  - `numpy>=1.24.0`
- **FFmpeg & FFplay**: Required for audio playback (`ffplay`) and H.264 (`libx264`) video + AAC audio muxing (`ffmpeg`). (`afplay` is used on macOS.)

### Setup & Run
1. **Clone the repository**:
   ```bash
   git clone https://github.com/B-DINESH9/Aurafarming.git
   cd Aurafarming
   ```
2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Install FFmpeg**:
   - **Windows**: `winget install --id Gyan.FFmpeg` *(ensure `ffmpeg` and `ffplay` are on `PATH`, or copy `ffmpeg.exe` and `ffplay.exe` into the repo folder)*
   - **macOS**: `brew install ffmpeg`
   - **Linux**: `sudo apt install ffmpeg`
4. **Run**:
   - **Windows**: Double-click `run.bat` or run `python face_monitor.py`
   - **macOS / Linux**: `python3 face_monitor.py`
