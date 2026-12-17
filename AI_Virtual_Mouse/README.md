# AI-Based Virtual Mouse
### Control Your Computer with Hand Gestures Using Artificial Intelligence

A real-time, AI-powered Windows desktop application that turns your laptop's built-in webcam into a touchless computer mouse using MediaPipe 21-point hand landmark tracking, OpenCV computer vision, PyAutoGUI OS automation, and a modern CustomTkinter dark-mode dashboard.

---

## 1. Project Introduction

**AI-Based Virtual Mouse** enables hands-free navigation and interaction with Windows 10 and Windows 11 computers using natural hand gestures. By capturing live video from a standard webcam and running MediaPipe's deep-learning hand landmark model, the application tracks all 21 3D hand keypoints in real time and translates finger geometry and motion into smooth cursor movement, clicks, double-clicks, drag-and-drop, and vertical scrolling.

---

## 2. Problem Statement

Traditional input devices such as physical mice and touchpads require direct physical contact, desk space, and repetitive wrist motion. In scenarios such as touchless presentations, sterile or industrial environments, accessibility workflows, or ergonomic computing, users need a reliable, low-latency, software-only alternative that runs on standard laptop hardware without specialized depth sensors or wearable hardware.

---

## 3. Proposed Solution

This project solves the problem using a modular computer-vision pipeline:
- **Webcam Capture & Preprocessing (`OpenCV`)**: Streams mirrored live frames from the built-in webcam inside a dedicated background worker thread.
- **21-Point Hand Landmark Tracking (`MediaPipe HandLandmarker`)**: Detects the human hand and extracts normalized coordinates for all 21 hand landmarks, including all five fingertips.
- **Conflict-Free Gesture State Machine (`gesture_recognition.py`)**: Computes palm-size-normalized Euclidean distances between fingertips, enforces separation hysteresis and cooldowns, and isolates left clicks, right clicks, double-clicks, drag mode, and scrolling so gestures never collide.
- **Smooth OS Cursor Control (`PyAutoGUI` + `NumPy`)**: Maps an adjustable active tracking zone to screen coordinates using adaptive exponential smoothing, deadzones, and jump clamping.
- **Modern Desktop Interface (`CustomTkinter`)**: Provides live annotated video preview, gesture status indicators, sensitivity/threshold tuning, camera selection, and illustrated gesture guides.

---

## 4. Objectives

- Achieve responsive, real-time hand detection and 21-landmark visualization from a standard webcam.
- Deliver smooth, jitter-free Windows cursor control via the index fingertip inside a configurable active zone.
- Separate **Left Click** (Index + Middle), **Right Click** (Index + Thumb), **Double Click**, **Drag & Drop** (keyboard toggle), and **Scroll Control** (dedicated scrolling mode) with zero gesture confusion.
- Prevent accidental repeated clicks through finger-separation hysteresis and debounce timers.
- Maintain a responsive, thread-safe GUI that cleanly releases all webcam and mouse resources on stop or exit.

---

## 5. Technologies Used

| Technology | Role |
|---|---|
| **Python 3.12** | Core application runtime |
| **OpenCV (`opencv-python`)** | Webcam capture, frame mirroring, and HUD/landmark overlay rendering |
| **MediaPipe (`mediapipe`)** | `HandLandmarker` Tasks API for 21-point hand landmark detection |
| **PyAutoGUI (`PyAutoGUI`)** | Native Windows cursor movement, clicking, dragging, and scrolling |
| **NumPy (`numpy`)** | Coordinate interpolation, ROI mapping, and clamping math |
| **CustomTkinter (`customtkinter`)** | Modern dark-themed rounded desktop UI |
| **Pillow (`pillow`)** | Frame conversion for Tkinter and custom UI assets |
| **Threading (`threading`)** | Non-blocking background camera & AI inference pipeline |

---

## 6. System Architecture

```text
+-------------------+      +------------------------+      +-------------------------+
|  Laptop Webcam    | ---> |  hand_tracking.py      | ---> | gesture_recognition.py  |
|  (WebcamManager)  |      |  MediaPipe 21 Landmarks|      | Distance & State Machine|
+-------------------+      +------------------------+      +-------------------------+
                                       |                                |
                                       v                                v
                           +------------------------+      +-------------------------+
                           |  gui.py (Main Thread)  | <--- |  mouse_controller.py    |
                           |  CustomTkinter UI      |      |  PyAutoGUI + Smoothing  |
                           +------------------------+      +-------------------------+
```

### Project Structure

```text
AI_Virtual_Mouse/
│
├── main.py                  # Dependency checks, Windows DPI setup, app entry point
├── config.py                # Dataclass config, theme palette, JSON persistence, VK codes
├── hand_tracking.py         # WebcamManager + MediaPipe HandLandmarker 21-point tracker
├── gesture_recognition.py   # Debounced, hysteresis-protected gesture state machine
├── mouse_controller.py      # PyAutoGUI control, adaptive smoothing, global key monitor
├── gui.py                   # CustomTkinter dashboard, settings, how-to-use views
├── requirements.txt         # Python package dependencies
├── README.md                # Full documentation
│
├── assets/
│   ├── icons/               # App logo PNG & ICO
│   ├── images/              # Illustrated gesture cards
│   └── models/              # MediaPipe hand_landmarker.task model
│
└── screenshots/             # Application screenshots
```

---

## 7. Features

- **Real-Time 21-Point Landmark Tracking** with fingertip highlights and `NO HAND DETECTED` alerts.
- **Adaptive Smooth Cursor Movement** with adjustable sensitivity, smoothing, and active movement zone.
- **Single & Double Left Click** using Index + Middle fingertips with finger-separation latching.
- **Dedicated Right Click** using Index + Thumb tips with strict anti-confusion gating.
- **Global Keyboard-Toggled Drag & Drop** (`D` key by default, works even when another app has focus) displaying `DRAG MODE ON` / `DRAG MODE OFF`.
- **Dedicated Two-Finger Scroll Mode** (`S` key or UI switch) that suppresses left clicks while scrolling up/down.
- **Live Dashboard** with FPS counter, 5-finger extension pills, Gesture Status Panel, and live action banners (`LEFT CLICK DETECTED`, `RIGHT CLICK DETECTED`, `DOUBLE CLICK DETECTED`).
- **Persistent Settings** saved to `settings.json` with one-click reset to defaults.

---

## 8. Gesture Mapping

| Gesture | Action | Visual Indicator |
|---|---|---|
| **Index finger movement** | Move Windows cursor | `MOVING CURSOR` |
| **Index + Middle fingers together** | Left Mouse Click | `LEFT CLICK DETECTED` |
| **Index + Thumb together** | Right Mouse Click | `RIGHT CLICK DETECTED` |
| **Two consecutive left-click gestures** | Double Click | `DOUBLE CLICK DETECTED` |
| **Drag key toggle (`D`) + Index movement** | Drag and Drop | `DRAG MODE ON` / `DRAG MODE OFF` |
| **Scroll Mode (`S`) + Index & Middle vertical motion** | Scroll Up / Down | `SCROLLING UP` / `SCROLLING DOWN` |

---

## 9. Installation Instructions

1. Ensure **Python 3.12** is installed on Windows 10 or Windows 11.
2. Navigate to the project folder:
   ```powershell
   cd d:\virtual_mouse\AI_Virtual_Mouse
   ```
3. *(Optional)* Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

---

## 10. Dependency Installation

Install all required dependencies from `requirements.txt`:

```powershell
pip install -r requirements.txt
```

> **Note:** The MediaPipe model file `assets/models/hand_landmarker.task` is included in `assets/models/`. If deleted, the application automatically downloads it on startup when an internet connection is available.

---

## 11. Execution Commands

Launch the desktop application:

```powershell
python main.py
```

### Quick Start Workflow
1. Click **Start Camera** to initialize your webcam and AI hand tracking.
2. Verify your hand is tracked inside the cyan **Active Cursor Zone** box.
3. Toggle **Mouse Control (ON / OFF)** to enable real Windows cursor movement and clicks.
4. Use **Settings** to tune cursor sensitivity, smoothing, pinch thresholds, camera index, or hotkeys.

---

## 12. Troubleshooting

- **Camera fails to open / black screen**:
  - Close other apps using the webcam (Zoom, Teams, Camera app).
  - Verify Windows Privacy settings allow desktop apps to access the camera (`Settings → Privacy & security → Camera`).
  - Open the **Settings** tab and click **Scan** to choose a different camera index.
- **Cursor feels jittery or too fast**:
  - Lower **Cursor Sensitivity** on the dashboard or lower **Cursor Smoothing** in **Settings** for heavier smoothing.
- **Left/Right clicks trigger unintentionally or require too much pinch**:
  - Adjust **Left-Click Threshold** and **Right-Click Threshold** in **Settings**, and ensure good front lighting so landmarks stay stable.
- **Mouse stays pressed or unresponsive**:
  - Press the Drag Mode key (`D`), switch **Mouse Control** OFF, or click **Stop Camera**—all of which immediately release any held mouse buttons.

---

## 13. Future Enhancements

- Multi-monitor screen mapping selector.
- Custom user-defined gesture macros (e.g., screenshot, media play/pause, Alt+Tab).
- Optional system tray minimization for background operation.
- Per-application gesture profiles.
