# AirMouse — AI Hand Gesture Mouse Controller

> Futuristic, Python-powered air mouse with ultra-smooth motion, multi-display support, and Apple trackpad–like feel.

---

## ✋ Gesture Reference

| Gesture | Action |
|---|---|
| **Index finger** extended | Move cursor |
| **Quick pinch** (index + thumb) | Left click |
| **Hold pinch** (index + thumb, ~0.3s) | Drag & Drop (hold across screens) |
| **Index + Ring + Thumb pinch** | Right click |
| **Three fingers up** (index+middle+ring, pinky down) | Scroll up |
| **Pinky only up** | Scroll down |

---

## 🚀 Setup & Installation

### 1. Place the file
```
AirMouse/
├── airmouse.py
└── README.md
```

### 2. Create a virtual environment (recommended)
```bash
cd ~/Documents/AirMouse
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install opencv-python mediapipe pyautogui numpy screeninfo
```

> **macOS note:** Grant your terminal / IDE **Accessibility** + **Camera** permissions in
> System Settings → Privacy & Security.

### 4. Run
```bash
python airmouse.py
```

Press **Q** or **ESC** inside the camera window to quit.

---

## 🖥️ Multi-Display Setup (MacBook + Monitor + iPad)

AirMouse uses `screeninfo` to **auto-detect all connected displays** and maps your hand’s full left-to-right range across the entire virtual desktop seamlessly.

### iPad via Sidecar
1. Connect iPad via **Sidecar** (Control Centre → Mirror or Extend Display).
2. In macOS **System Settings → Displays → Arrange**, drag the iPad to the correct position.
3. Launch AirMouse — it includes the iPad automatically.

### Manual override
If auto-detection is wrong, open `airmouse.py` and set:
```python
Config.AUTO_DETECT_DISPLAYS = False
Config.MANUAL_DISPLAYS = [
    {"name": "MacBook",  "x": 0,    "y": 0, "w": 1440, "h": 900},
    {"name": "Monitor",  "x": 1440, "y": 0, "w": 2560, "h": 1440},
    {"name": "iPad",     "x": 4000, "y": 0, "w": 1366, "h": 1024},
]
```
`x`, `y` are the top-left pixel offsets of each display in the virtual desktop
(match what you see in System Settings → Displays → Arrange).

---

## ⚙️ Tuning (Config class)

| Parameter | Default | Effect |
|---|---|---|
| `SMOOTHING_WINDOW` | 6 | Higher = smoother but adds lag |
| `PREDICTION_ALPHA` | 0.25 | Higher = more predictive (faster feel) |
| `DEAD_ZONE_PX` | 8 | Higher = steadier at rest, less micro-movement |
| `ACCELERATION_CURVE` | 1.7 | Apple-style: slow for precision, fast for sweeps |
| `PINCH_CLOSE_DIST` | 0.038 | Smaller = tighter pinch required |
| `DRAG_HOLD_FRAMES` | 18 | Higher = longer hold before drag starts |
| `SCROLL_SPEED` | 6 | Lines per scroll event |
| `MARGIN` | 0.12 | Frame border % ignored (reduces accidental edge drifts) |

---

## 🏗️ Architecture

```
AirMouse
├── DisplayManager     — auto-detects & maps virtual desktop
├── SmoothCursor       — EMA + velocity prediction + dead-zone + acceleration
├── GestureRecogniser  — stateful MediaPipe 21-landmark classifier
└── Overlay            — live HUD with FPS, gesture label, hand skeleton
```

### Smoothness pipeline
```
Raw landmark → Exponential Moving Average (6 frames, weighted)
             → Velocity prediction blend (α=0.25)
             → Dead-zone filter (8 px)
             → Apple acceleration curve (power 1.7)
             → pyautogui.moveTo()
```

---

## 💡 Tips

- **Lighting:** Even, diffuse lighting — avoid strong backlight behind your hand.
- **Distance:** Hold hand 40–70 cm from camera, palm facing the lens.
- **Drag across screens:** Pinch and hold (~0.3s), then sweep hand left/right across the full frame.
- **Reduce jitter:** Increase `DEAD_ZONE_PX` (e.g., 12) if cursor wobbles at rest.
- **Faster response:** Lower `SMOOTHING_WINDOW` to 4 and raise `PREDICTION_ALPHA` to 0.35.
- **macOS Accessibility permission:** Required by pyautogui to move the cursor. Grant once in System Settings.

---

## 🔒 macOS Permissions Checklist

| Permission | Location |
|---|---|
| Camera | System Settings → Privacy → Camera |
| Accessibility | System Settings → Privacy → Accessibility |
| (Optional) Input Monitoring | System Settings → Privacy → Input Monitoring |

---

## Dependencies

| Library | Purpose |
|---|---|
| `opencv-python` | Camera capture & overlay rendering |
| `mediapipe` | Real-time 21-point hand landmark detection |
| `pyautogui` | Cross-platform cursor & click control |
| `numpy` | Vector math for smooth motion pipeline |
| `screeninfo` | Auto multi-display detection |

---

_AirMouse processes everything locally. No data is sent anywhere._
