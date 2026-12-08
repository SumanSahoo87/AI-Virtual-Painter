# AI Virtual Painter – Real-Time Hand Gesture Drawing System

A real-time computer vision air-painting application built from scratch with **Python**, **OpenCV**, **MediaPipe Tasks API (`HandLandmarker`)**, and **NumPy**. Draw smooth strokes in mid-air with your index finger, switch between 12 colors and tools using two-finger gestures, erase mistakes, and export transparent PNG artwork directly to disk.

---

## Screenshots

### Real-Time Drawing Mode (Index Finger Up)
![AI Virtual Painter Drawing Mode](assets/screenshots/drawing_demo.png)

### Toolbar Selection Mode (Index + Middle Fingers Up)
![AI Virtual Painter Toolbar Selection Mode](assets/screenshots/toolbar_selection_demo.png)

---

## Core Features

* **Modern MediaPipe Hand Tracking:** Uses `mediapipe.tasks.python.vision.HandLandmarker` (`RunningMode.VIDEO`) to detect all 21 hand landmarks and render the hand skeleton in real time.
* **Smooth Virtual Drawing:** Exponential Moving Average (EMA) coordinate smoothing + continuous `cv2.line` rendering eliminates fingertip jitter.
* **12-Color Palette:** Crimson, Orange, Gold, Lime, Emerald, Cyan, Sky Blue, Royal Blue, Violet, Magenta, White, and Charcoal.
* **Complete Toolset:** `BRUSH` (`S` / `M` / `L` sizes), `ERASER`, `CLEAR`, and `SAVE`.
* **Gesture Stability & Cooldown:** Consecutive-frame gesture filtering (`GESTURE_STABILITY_FRAMES = 3`) and selection cooldown (`0.65s`) prevent accidental mode switches and button double-triggers.
* **Transparent PNG Export:** Saves artwork below the toolbar as 4-channel `BGRA` PNG files inside `output/` (preserving all 12 colors cleanly without webcam clutter).
* **Dark Modern UI & HUD:** Top toolbar with live selected-color indicator, active tool/size status bar, and bottom HUD showing FPS, active gesture, and keyboard shortcuts.
* **Graceful Error Handling:** Clear diagnostics for missing models, missing/busy webcams, or disconnected camera streams.

---

## Technology Stack

| Technology | Verified Version | Purpose |
| :--- | :--- | :--- |
| **Python** | `3.13.13` | Core runtime |
| **OpenCV (`opencv-python`)** | `5.1.0.95` | Webcam capture, UI rendering, drawing, PNG export |
| **MediaPipe (`mediapipe`)** | `1.3.0` | Modern `HandLandmarker` Tasks API (21 hand landmarks) |
| **NumPy (`numpy`)** | `2.5.5` | Canvas array storage, masking, and fast frame blending |

---

## Project Structure

```text
AI-Virtual-Painter/
│
├── main.py               # Webcam loop, gesture routing, HUD, and hotkeys
├── hand_tracking.py      # MediaPipe HandLandmarker wrapper & gesture stabilizer
├── toolbar.py            # Dark UI header, 12-color palette, tool/size/action buttons
├── painter.py            # NumPy canvas, EMA stroke smoothing, blending, PNG export
├── config.py             # Central configuration (paths, resolution, colors, thresholds)
├── requirements.txt      # Verified Python dependencies
├── README.md             # Project documentation
│
├── assets/
│   ├── hand_landmarker.task
│   └── screenshots/
│       ├── drawing_demo.png
│       └── toolbar_selection_demo.png
│
└── output/               # Saved transparent PNG paintings
```

---

## Controls

### Hand Gestures

| Gesture | Fingers Up | Action |
| :--- | :--- | :--- |
| **Draw** | Index finger only | Draws/erases smoothly below the toolbar |
| **Select** | Index + Middle fingers | Pauses drawing and selects colors, sizes, or tools in the toolbar |
| **Idle / Pause** | Closed fist, open palm, or any other pose | Moves hand safely without drawing |

### Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `C` | Clear the drawing canvas |
| `S` | Save current painting as a timestamped PNG in `output/` |
| `Q` or `ESC` | Quit the application cleanly |

---

## Installation & Setup (Windows PowerShell)

1. **Clone the repository**
   ```powershell
   git clone https://github.com/SumanSahoo87/AI-Virtual-Painter.git
   cd AI-Virtual-Painter
   ```

2. **Create and activate a virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Ensure the MediaPipe model is present in `assets/hand_landmarker.task`**
   *(If cloning without the binary model file, download it from Google's official MediaPipe bucket:)*
   ```powershell
   New-Item -ItemType Directory -Force -Path assets, output
   Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "assets\hand_landmarker.task"
   ```

---

## How to Run & Demonstrate

1. Activate `.venv` (if not already active):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Launch the application:
   ```powershell
   python main.py
   ```
3. **Quick Demonstration Walkthrough:**
   * Hold up **2 fingers** (index + middle) and hover over any of the **12 colors** or brush sizes (`S`, `M`, `L`) in the top toolbar.
   * Switch to **1 finger** (index up only) below the toolbar and draw smoothly in the air.
   * Show an **open palm** or **closed fist** anytime to pause drawing and reposition your hand.
   * Hover **ERASER** with 2 fingers, then use 1 finger to erase parts of your stroke.
   * Hover **SAVE** (or press `S`) to export a transparent PNG into `output/`.
   * Hover **CLEAR** (or press `C`) to wipe the canvas, or press `Q` / `ESC` to exit safely.

---

## Architecture Overview

* **`config.py`:** Defines folder paths, `1280x720` camera settings, BGR color palette, brush/eraser thicknesses, EMA smoothing (`SMOOTHING_ALPHA`), and stability thresholds.
* **`hand_tracking.py`:** Wraps `HandLandmarker` in `RunningMode.VIDEO`, maintains monotonic frame timestamps, renders the 21-point hand skeleton via `HandLandmarksConnections.HAND_CONNECTIONS`, and applies a 3-frame stability buffer.
* **`toolbar.py`:** Generates and caches button hitboxes, enforces click cooldowns (`0.65s`), tracks active color/tool/size state, and renders the top bar + status strip.
* **`painter.py`:** Smooths coordinates, connects consecutive points with `cv2.line`, masks non-black pixels cleanly onto the webcam frame below `TOOLBAR_HEIGHT`, and exports `BGRA` PNG files.
* **`main.py`:** Opens the webcam safely (with DirectShow fallback), runs the frame pipeline, renders the FPS/gesture HUD, handles hotkeys, and cleans up camera/MediaPipe resources on exit.

---

## Troubleshooting

* **Webcam fails to open (`Unable to open camera at index 0`):**
  * Close other apps using your camera (Zoom, Teams, Discord, browser tabs).
  * Enable camera access in **Windows Settings → Privacy & security → Camera**.
  * If you have multiple cameras, update `CAMERA_INDEX` in `config.py` (e.g., `1`).
* **Missing model file error:**
  * Confirm `assets/hand_landmarker.task` exists (~7.8 MB) using the download command in Step 4 of Installation.
