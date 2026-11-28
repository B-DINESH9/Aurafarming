# AuraFarming Auto-Editor

AuraFarming is a real-time Python desktop application that acts as your personal videographer and cinematic editor. It uses your webcam with live face tracking to record short clips, apply stylized Reels/TikTok-style edits synced to music, preview the result, and save the finished `.mp4` video wherever you choose.

## Features

### Real-Time Face Tracking & 3D HUD
- Uses OpenCV Haar Cascades (`opencv-python < 5`) to lock onto your face and render a rotating 3D HUD wireframe cube.
- Opens your webcam at up to Full HD (`1920x1080`) with smoothed vertical `720x1280` face-centered cropping.
- Press **Spacebar** anytime during live view to trigger a punch-zoom and chromatic aberration pulse.

### Interactive Studio Controls
1. **Standby Preview**: Launches straight into a live camera preview scaled to fit your screen.
2. **`▶ START`**: Records a 15-second take (five 3-second `MJPG` clips), edits the footage, and muxes the selected music track into an H.264 `.mp4` (`libx264`, CRF 17, 192 kbps AAC audio).
3. **`Edit & Music` Selector**: Choose between **`Auto (Cycle)`**, **`Sigma`**, **`Warm (Second)`**, or **`Phonk Zoom`** before clicking Start.
4. **`↻ REPLAY`**: Watch the finished edit and music again inside the Picture-in-Picture (PiP) player without re-recording.
5. **`💾 SAVE VIDEO`**: Opens a **Save As** dialog (defaulting to `saved/`) so you can export and keep any edit you like.

### 3-Style Dynamic Engine
1. **Sigma Edit**: Moody desaturated grade, crisp sharpening, speed ramps, and dip-to-black transitions (`sigma.mp4` audio).
2. **Warm (`Second`) Edit**: Warm filmic bloom, continuous Ken Burns push-in zoom, zoom-flash cuts, and letterboxing (`second.mp4` audio).
3. **Phonk Zoom (`Third`) Edit**: 10-second fast montage with 14 micro-cuts, feathered sliding subject cutouts, vertical slide wipes, impact shakes, and "WASTED" stingers (`third.wav` audio).

## Requirements

- **Python**: 3.10 – 3.12 (with `tkinter`, included with standard Python on Windows/macOS)
- **Python packages** (see [`requirements.txt`](requirements.txt)):
  - `opencv-python>=4.8.0,<5` *(OpenCV `4.x` is required because OpenCV `5.x` removed `cv2.CascadeClassifier`)*
  - `pillow>=10.0.0`
  - `numpy>=1.24.0`
- **FFmpeg & FFplay**: Required for audio playback (`ffplay`) and H.264 video + audio muxing (`ffmpeg`). (`afplay` is used automatically for audio playback on macOS.)

## Setup & Usage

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
   - **Windows** (using winget):
     ```powershell
     winget install --id Gyan.FFmpeg
     ```
     *(Make sure `ffmpeg` and `ffplay` are on your `PATH`, or place `ffmpeg.exe` and `ffplay.exe` directly inside the project directory.)*
   - **macOS**:
     ```bash
     brew install ffmpeg
     ```
   - **Linux (Debian/Ubuntu)**:
     ```bash
     sudo apt install ffmpeg
     ```

4. **Ensure media assets are in the project directory**:
   `sigma.mp4`, `second.mp4`, `third.mp4`, `third.wav`, `waiting.wav`, and `confim.wav`.

5. **Run the application**:
   - **Windows**: Double-click `run.bat` or run:
     ```powershell
     python face_monitor.py
     ```
   - **macOS / Linux**:
     ```bash
     python3 face_monitor.py
     ```
