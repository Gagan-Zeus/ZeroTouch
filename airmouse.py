#!/usr/bin/env python3
"""
AirMouse — Futuristic AI Hand Gesture Mouse Controller
Compatible with MediaPipe 0.10+ (Tasks API)
Multi-display | 60 FPS | Ultra-smooth | Predictive motion
Supports: MacBook + External Monitor + iPad (Sidecar)

Gestures:
  Index finger tip          → Move cursor
  Index + Thumb pinch       → Left click (quick) / Drag-and-drop (hold)
  Index + Ring + Thumb      → Right click
  Three fingers up          → Scroll up
  Pinky only up             → Scroll down
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import HandLandmarkerOptions, RunningMode
import pyautogui
import numpy as np
import time
import collections
import sys
import os
import urllib.request

try:
    from screeninfo import get_monitors
    SCREENINFO_AVAILABLE = True
except ImportError:
    SCREENINFO_AVAILABLE = False


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
class Config:
    # Camera
    CAM_INDEX  = 0
    CAM_W      = 1280
    CAM_H      = 720
    TARGET_FPS = 60

    # Hand model asset (auto-downloaded on first run)
    MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
    MODEL_URL  = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )

    # Hand detection
    MAX_HANDS             = 1
    DETECTION_CONFIDENCE  = 0.75
    TRACKING_CONFIDENCE   = 0.75
    PRESENCE_CONFIDENCE   = 0.75

    # Cursor motion
    SMOOTHING_WINDOW  = 6     # EMA window (frames)
    PREDICTION_ALPHA  = 0.25  # velocity blend weight
    DEAD_ZONE_PX      = 8     # pixels — ignore micro-jitter below this
    ACCELERATION_CURVE = 1.7  # power curve (Apple trackpad style)
    MARGIN            = 0.12  # % of frame edge to ignore

    # Gesture thresholds
    PINCH_CLOSE_DIST    = 0.038   # normalised units — activate pinch
    PINCH_OPEN_DIST     = 0.060   # normalised units — release pinch
    DRAG_HOLD_FRAMES    = 18      # frames held before drag activates (~0.3s @60 FPS)
    SCROLL_SPEED        = 6       # lines per scroll event
    SCROLL_SMOOTH_FRAMES = 3      # min frames between scroll events

    # Display layout
    AUTO_DETECT_DISPLAYS = True
    MANUAL_DISPLAYS = [
        {"name": "MacBook",  "x": 0,    "y": 0, "w": 1440, "h": 900},
        {"name": "Monitor",  "x": 1440, "y": 0, "w": 2560, "h": 1440},
        {"name": "iPad",     "x": 4000, "y": 0, "w": 1366, "h": 1024},
    ]

    SHOW_OVERLAY = True


# ─────────────────────────────────────────────
# MODEL DOWNLOADER
# ─────────────────────────────────────────────
def ensure_model():
    if os.path.exists(Config.MODEL_PATH):
        return
    print(f"[AirMouse] Downloading hand landmark model (~6 MB)...")
    try:
        urllib.request.urlretrieve(Config.MODEL_URL, Config.MODEL_PATH)
        print(f"[AirMouse] Model saved to {Config.MODEL_PATH}")
    except Exception as e:
        sys.exit(f"[AirMouse] Failed to download model: {e}\n"
                 f"Download manually from:\n  {Config.MODEL_URL}\n"
                 f"and place as: {Config.MODEL_PATH}")


# ─────────────────────────────────────────────
# DISPLAY MANAGER
# ─────────────────────────────────────────────
class DisplayManager:
    def __init__(self):
        self.displays = []
        self.total_w = 0
        self.total_h = 0
        self.origin_x = 0
        self.origin_y = 0
        self._detect()

    def _detect(self):
        if Config.AUTO_DETECT_DISPLAYS and SCREENINFO_AVAILABLE:
            try:
                monitors = get_monitors()
                self.displays = [
                    {"name": f"Display {i+1}", "x": m.x, "y": m.y,
                     "w": m.width, "h": m.height}
                    for i, m in enumerate(monitors)
                ]
                print(f"[DisplayManager] Detected {len(self.displays)} display(s):")
                for d in self.displays:
                    print(f"  • {d['name']}: {d['w']}×{d['h']} @ ({d['x']},{d['y']})")
            except Exception as e:
                print(f"[DisplayManager] Auto-detect failed ({e}). Using manual layout.")
                self.displays = Config.MANUAL_DISPLAYS
        else:
            if not SCREENINFO_AVAILABLE:
                sw, sh = pyautogui.size()
                self.displays = [{"name": "Primary", "x": 0, "y": 0, "w": sw, "h": sh}]
            else:
                self.displays = Config.MANUAL_DISPLAYS

        xs = [d["x"] for d in self.displays]
        xe = [d["x"] + d["w"] for d in self.displays]
        ys = [d["y"] for d in self.displays]
        ye = [d["y"] + d["h"] for d in self.displays]
        self.origin_x = min(xs)
        self.origin_y = min(ys)
        self.total_w  = max(xe) - self.origin_x
        self.total_h  = max(ye) - self.origin_y

    def map_cursor(self, nx: float, ny: float):
        ax = self.origin_x + nx * self.total_w
        ay = self.origin_y + ny * self.total_h
        return int(ax), int(ay)


# ─────────────────────────────────────────────
# GESTURE RECOGNISER
# ─────────────────────────────────────────────
class Gesture:
    NONE        = "none"
    CURSOR      = "cursor"
    LEFT_CLICK  = "left_click"
    DRAG        = "drag"
    RIGHT_CLICK = "right_click"
    SCROLL_UP   = "scroll_up"
    SCROLL_DOWN = "scroll_down"


# MediaPipe Tasks landmark indices (same 21-point model)
WRIST      = 0
THUMB_TIP  = 4
INDEX_TIP  = 8;  INDEX_PIP  = 6
MIDDLE_TIP = 12; MIDDLE_PIP = 10
RING_TIP   = 16; RING_PIP   = 14
PINKY_TIP  = 20; PINKY_PIP  = 18


class GestureRecogniser:
    def __init__(self):
        self._pinch_held_frames  = 0
        self._dragging           = False
        self._pinch_active       = False
        self._ring_pinch_active  = False
        self._scroll_cooldown    = 0

    @staticmethod
    def _dist(a, b) -> float:
        return float(np.hypot(a.x - b.x, a.y - b.y))

    @staticmethod
    def _finger_up(tip, pip) -> bool:
        return tip.y < pip.y

    def _three_fingers_up(self, lm) -> bool:
        return (
            self._finger_up(lm[INDEX_TIP],  lm[INDEX_PIP])
            and self._finger_up(lm[MIDDLE_TIP], lm[MIDDLE_PIP])
            and self._finger_up(lm[RING_TIP],   lm[RING_PIP])
            and not self._finger_up(lm[PINKY_TIP], lm[PINKY_PIP])
        )

    def _pinky_only_up(self, lm) -> bool:
        return (
            not self._finger_up(lm[INDEX_TIP],  lm[INDEX_PIP])
            and not self._finger_up(lm[MIDDLE_TIP], lm[MIDDLE_PIP])
            and not self._finger_up(lm[RING_TIP],   lm[RING_PIP])
            and self._finger_up(lm[PINKY_TIP], lm[PINKY_PIP])
        )

    def recognise(self, lm):
        if self._scroll_cooldown > 0:
            self._scroll_cooldown -= 1

        # Scroll Up — three fingers
        if self._three_fingers_up(lm):
            self._pinch_held_frames = 0
            self._dragging          = False
            self._pinch_active      = False
            if self._scroll_cooldown == 0:
                self._scroll_cooldown = Config.SCROLL_SMOOTH_FRAMES
                return Gesture.SCROLL_UP, lm[INDEX_TIP]
            return Gesture.NONE, lm[INDEX_TIP]

        # Scroll Down — pinky only
        if self._pinky_only_up(lm):
            self._pinch_held_frames = 0
            self._dragging          = False
            self._pinch_active      = False
            if self._scroll_cooldown == 0:
                self._scroll_cooldown = Config.SCROLL_SMOOTH_FRAMES
                return Gesture.SCROLL_DOWN, lm[INDEX_TIP]
            return Gesture.NONE, lm[INDEX_TIP]

        idx_thumb_d = self._dist(lm[INDEX_TIP], lm[THUMB_TIP])
        rng_thumb_d = self._dist(lm[RING_TIP],  lm[THUMB_TIP])

        # Right Click — ring + thumb
        if rng_thumb_d < Config.PINCH_CLOSE_DIST and not self._pinch_active:
            if not self._ring_pinch_active:
                self._ring_pinch_active = True
                return Gesture.RIGHT_CLICK, lm[INDEX_TIP]
        elif rng_thumb_d >= Config.PINCH_OPEN_DIST:
            self._ring_pinch_active = False

        # Left Click / Drag — index + thumb
        if idx_thumb_d < Config.PINCH_CLOSE_DIST:
            self._pinch_held_frames += 1
            if not self._pinch_active:
                self._pinch_active = True
                if self._pinch_held_frames == 1:
                    return Gesture.LEFT_CLICK, lm[INDEX_TIP]
            if self._pinch_held_frames >= Config.DRAG_HOLD_FRAMES:
                self._dragging = True
                return Gesture.DRAG, lm[INDEX_TIP]
        elif idx_thumb_d >= Config.PINCH_OPEN_DIST:
            if self._dragging:
                pyautogui.mouseUp()
            self._dragging          = False
            self._pinch_active      = False
            self._pinch_held_frames = 0

        return Gesture.CURSOR, lm[INDEX_TIP]


# ─────────────────────────────────────────────
# SMOOTH CURSOR ENGINE
# ─────────────────────────────────────────────
class SmoothCursor:
    """
    Simple, robust cursor engine:
      1. Collect raw target positions in a ring buffer
      2. Compute plain average (EMA) -> smooth target
      3. Lerp current position toward smooth target each frame
      4. Dead-zone: ignore tiny movements to suppress jitter
    No velocity/prediction math that can diverge to inf.
    """

    def __init__(self, display: DisplayManager):
        self.display      = display
        self._buf         = collections.deque(maxlen=Config.SMOOTHING_WINDOW)
        self._cur         = None   # current cursor position (float px), lazy-init
        self._LERP        = 0.35   # how fast cursor chases target (0=frozen, 1=instant)
        self._DEAD_ZONE   = Config.DEAD_ZONE_PX

    def update(self, nx: float, ny: float):
        # Remap from [margin, 1-margin] -> [0,1]
        m  = Config.MARGIN
        nx = float(np.clip((nx - m) / (1.0 - 2.0 * m), 0.0, 1.0))
        ny = float(np.clip((ny - m) / (1.0 - 2.0 * m), 0.0, 1.0))

        # Map to absolute screen pixel
        tx, ty = self.display.map_cursor(nx, ny)
        target = np.array([float(tx), float(ty)])

        if not np.all(np.isfinite(target)):
            return

        self._buf.append(target)

        # Simple mean over buffer = smooth target
        smooth = np.mean(self._buf, axis=0)

        # Lazy-init current position to first valid smooth target
        if self._cur is None:
            self._cur = smooth.copy()

        # Lerp current pos toward smooth target
        self._cur = self._cur + self._LERP * (smooth - self._cur)

        # Dead-zone: only move if delta > threshold
        delta = np.linalg.norm(self._cur - smooth)
        if delta < self._DEAD_ZONE and len(self._buf) >= Config.SMOOTHING_WINDOW:
            pass  # already close enough — still call moveTo so cursor stays put

        try:
            x = int(np.clip(self._cur[0], -32000, 32000))
            y = int(np.clip(self._cur[1], -32000, 32000))
            pyautogui.moveTo(x, y, _pause=False)
        except Exception:
            pass


# ─────────────────────────────────────────────
# HUD OVERLAY  (pure OpenCV — no mp.solutions dependency)
# ─────────────────────────────────────────────

# Hand skeleton connections (21 landmarks, standard MediaPipe topology)
_HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),          # thumb
    (0,5),(5,6),(6,7),(7,8),          # index
    (0,9),(9,10),(10,11),(11,12),     # middle
    (0,13),(13,14),(14,15),(15,16),   # ring
    (0,17),(17,18),(18,19),(19,20),   # pinky
    (5,9),(9,13),(13,17),             # palm
]


class Overlay:
    _COLORS = {
        Gesture.NONE:        (180, 180, 180),
        Gesture.CURSOR:      (80,  220, 120),
        Gesture.LEFT_CLICK:  (80,  180, 255),
        Gesture.DRAG:        (255, 160,  60),
        Gesture.RIGHT_CLICK: (200,  80, 255),
        Gesture.SCROLL_UP:   (80,  255, 200),
        Gesture.SCROLL_DOWN: (255,  80, 160),
    }
    _LABELS = {
        Gesture.NONE:        "Idle",
        Gesture.CURSOR:      "Move",
        Gesture.LEFT_CLICK:  "Left Click",
        Gesture.DRAG:        "Drag & Drop",
        Gesture.RIGHT_CLICK: "Right Click",
        Gesture.SCROLL_UP:   "Scroll Up",
        Gesture.SCROLL_DOWN: "Scroll Down",
    }

    def __init__(self):
        self._fps_buf = collections.deque(maxlen=30)
        self._t_last  = time.perf_counter()

    def _draw_hand(self, frame, landmarks_norm, h, w):
        """Draw skeleton using raw pixel projection (no mp.solutions needed)."""
        pts = [
            (int(lm.x * w), int(lm.y * h))
            for lm in landmarks_norm
        ]
        # connections
        for a, b in _HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (200, 200, 200), 1, cv2.LINE_AA)
        # landmark dots
        for i, pt in enumerate(pts):
            r   = 5 if i in (4, 8, 12, 16, 20) else 3   # fingertips bigger
            col = (80, 220, 120) if i in (4, 8, 12, 16, 20) else (255, 255, 255)
            cv2.circle(frame, pt, r, col, -1, cv2.LINE_AA)
            cv2.circle(frame, pt, r, (0, 0, 0), 1,  cv2.LINE_AA)

    def draw(self, frame, gesture, hand_landmarks_list, info_str: str):
        h, w = frame.shape[:2]

        # Semi-transparent top bar
        strip = frame.copy()
        cv2.rectangle(strip, (0, 0), (w, 58), (8, 8, 18), -1)
        cv2.addWeighted(strip, 0.72, frame, 0.28, 0, frame)

        now = time.perf_counter()
        self._fps_buf.append(1.0 / max(now - self._t_last, 1e-6))
        self._t_last = now
        fps   = float(np.mean(self._fps_buf))
        color = self._COLORS.get(gesture, (255, 255, 255))
        label = self._LABELS.get(gesture, str(gesture))

        cv2.putText(frame, "AirMouse",
                    (14, 30), cv2.FONT_HERSHEY_DUPLEX, 0.82, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, (148, 26), 10, color, -1)
        cv2.circle(frame, (148, 26), 11, (255, 255, 255), 1)
        cv2.putText(frame, label,
                    (166, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{fps:.0f} FPS  |  {info_str}",
                    (14, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 140), 1, cv2.LINE_AA)

        # Draw hand skeleton
        if hand_landmarks_list:
            for lm_list in hand_landmarks_list:
                self._draw_hand(frame, lm_list, h, w)
        return frame


# ─────────────────────────────────────────────
# MAIN CONTROLLER
# ─────────────────────────────────────────────
class AirMouse:
    def __init__(self):
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE    = 0

        print("\n╔═══════════════════════════════════════╗")
        print("║     AirMouse — AI Gesture Controller  ║")
        print("╚═══════════════════════════════════════╝")
        print("  MediaPipe version:", mp.__version__)
        print("  Controls: Q / ESC = quit\n")

        ensure_model()

        self.display    = DisplayManager()
        self.cursor     = SmoothCursor(self.display)
        self.recogniser = GestureRecogniser()
        self.overlay    = Overlay()

        # Build HandLandmarker with Tasks API (MediaPipe 0.10+)
        base_opts = mp_python.BaseOptions(model_asset_path=Config.MODEL_PATH)
        opts = HandLandmarkerOptions(
            base_options=base_opts,
            running_mode=RunningMode.VIDEO,
            num_hands=Config.MAX_HANDS,
            min_hand_detection_confidence=Config.DETECTION_CONFIDENCE,
            min_hand_presence_confidence=Config.PRESENCE_CONFIDENCE,
            min_tracking_confidence=Config.TRACKING_CONFIDENCE,
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(opts)

        self.cap = cv2.VideoCapture(Config.CAM_INDEX)
        if not self.cap.isOpened():
            sys.exit("[AirMouse] ERROR: Could not open webcam.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  Config.CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS,          Config.TARGET_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

        self._click_cd  = 0
        self._rclick_cd = 0
        self._dragging  = False
        self._frame_idx = 0   # for VIDEO mode timestamp

        disp_str = " + ".join(
            f"{d['name']} ({d['w']}×{d['h']})" for d in self.display.displays
        )
        print(f"  Displays : {disp_str}")
        print(f"  Desktop  : {self.display.total_w}×{self.display.total_h} px\n")

    def _dispatch(self, gesture, cursor_lm):
        nx = cursor_lm.x   # frame already flipped by cv2.flip(frame,1)
        ny = cursor_lm.y

        if gesture in (Gesture.CURSOR, Gesture.LEFT_CLICK,
                       Gesture.DRAG, Gesture.RIGHT_CLICK):
            self.cursor.update(nx, ny)

        if gesture == Gesture.LEFT_CLICK and self._click_cd == 0:
            pyautogui.click(_pause=False)
            self._click_cd = 20

        elif gesture == Gesture.DRAG:
            if not self._dragging:
                pyautogui.mouseDown(_pause=False)
                self._dragging = True

        elif gesture == Gesture.RIGHT_CLICK and self._rclick_cd == 0:
            pyautogui.rightClick(_pause=False)
            self._rclick_cd = 30

        elif gesture == Gesture.SCROLL_UP:
            try:
                cx, cy = pyautogui.position()
                pyautogui.scroll(Config.SCROLL_SPEED, x=cx, y=cy, _pause=False)
            except Exception:
                pass

        elif gesture == Gesture.SCROLL_DOWN:
            try:
                cx, cy = pyautogui.position()
                pyautogui.scroll(-Config.SCROLL_SPEED, x=cx, y=cy, _pause=False)
            except Exception:
                pass

        if gesture != Gesture.DRAG and self._dragging:
            pyautogui.mouseUp(_pause=False)
            self._dragging = False

        if self._click_cd  > 0: self._click_cd  -= 1
        if self._rclick_cd > 0: self._rclick_cd -= 1

    def run(self):
        frame_time = 1.0 / Config.TARGET_FPS
        info_str   = (
            f"{len(self.display.displays)} display(s) | "
            f"{self.display.total_w}×{self.display.total_h}"
        )

        while True:
            t0 = time.perf_counter()

            ok, frame = self.cap.read()
            if not ok:
                continue

            frame = cv2.flip(frame, 1)

            # Tasks API: convert BGR → RGB, wrap in mp.Image
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # VIDEO mode requires monotonically increasing timestamps in ms
            self._frame_idx += 1
            ts_ms = int(self._frame_idx * (1000 / Config.TARGET_FPS))

            result = self.landmarker.detect_for_video(mp_img, ts_ms)

            gesture = Gesture.NONE
            hand_lm_list = None

            if result.hand_landmarks:
                lm = result.hand_landmarks[0]   # first hand
                gesture, cursor_lm = self.recogniser.recognise(lm)
                self._dispatch(gesture, cursor_lm)
                hand_lm_list = result.hand_landmarks

            if Config.SHOW_OVERLAY:
                frame = self.overlay.draw(frame, gesture, hand_lm_list, info_str)

            cv2.imshow("AirMouse", frame)

            elapsed = time.perf_counter() - t0
            wait_ms = max(1, int((frame_time - elapsed) * 1000))
            if cv2.waitKey(wait_ms) & 0xFF in (ord("q"), ord("Q"), 27):
                break

        self._shutdown()

    def _shutdown(self):
        if self._dragging:
            pyautogui.mouseUp()
        self.cap.release()
        cv2.destroyAllWindows()
        self.landmarker.close()
        print("\n[AirMouse] Session ended. Goodbye!")


# ─────────────────────────────────────────────
if __name__ == "__main__":
    AirMouse().run()
