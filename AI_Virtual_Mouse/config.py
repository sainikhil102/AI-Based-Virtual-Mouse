"""Configuration settings, constants, and theme palette for AI-Based Virtual Mouse."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict

# Base directory paths
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
ICONS_DIR = ASSETS_DIR / "icons"
IMAGES_DIR = ASSETS_DIR / "images"
MODELS_DIR = ASSETS_DIR / "models"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
SETTINGS_FILE = BASE_DIR / "settings.json"

# Official MediaPipe HandLandmarker model download URL (fallback if missing)
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Windows Virtual-Key codes for configurable keyboard hotkeys
WINDOWS_VK_MAP: Dict[str, int] = {
    "D": 0x44,
    "S": 0x53,
    "F": 0x46,
    "G": 0x47,
    "Z": 0x5A,
    "X": 0x58,
    "C": 0x43,
    "V": 0x56,
    "SPACE": 0x20,
    "LSHIFT": 0xA0,
    "RSHIFT": 0xA1,
    "LCTRL": 0xA2,
    "RCTRL": 0xA3,
    "F8": 0x77,
    "F9": 0x78,
    "F10": 0x79,
}


@dataclass
class ThemeColors:
    """Dark black & charcoal UI palette with purple and cyan accents."""

    bg_root: str = "#090A0F"
    bg_sidebar: str = "#0E1018"
    bg_card: str = "#131622"
    bg_card_elevated: str = "#191D2E"
    bg_input: str = "#1F2438"
    border: str = "#262C44"
    border_accent: str = "#4C1D95"

    purple_primary: str = "#7C3AED"
    purple_hover: str = "#6D28D9"
    purple_glow: str = "#A855F7"
    cyan_primary: str = "#06B6D4"
    cyan_hover: str = "#0891B2"
    cyan_glow: str = "#22D3EE"

    success: str = "#10B981"
    warning: str = "#F59E0B"
    danger: str = "#EF4444"
    danger_hover: str = "#DC2626"

    text_primary: str = "#F8FAFC"
    text_secondary: str = "#94A3B8"
    text_muted: str = "#64748B"


THEME = ThemeColors()


@dataclass
class GestureConfig:
    """Enable/disable flags and thresholds for gesture recognition."""

    enable_cursor_move: bool = True
    enable_left_click: bool = True
    enable_right_click: bool = True
    enable_double_click: bool = True
    enable_drag_drop: bool = True
    enable_scroll: bool = True

    # Normalized distance thresholds (distance / palm_size)
    left_click_threshold: float = 0.28
    right_click_threshold: float = 0.28
    scroll_pinch_threshold: float = 0.34

    # Hysteresis multiplier: fingers must separate beyond threshold * multiplier
    release_hysteresis: float = 1.38

    # Debounce and timing (seconds)
    click_cooldown: float = 0.25
    double_click_min_interval: float = 0.10
    double_click_max_interval: float = 0.55

    # Scroll tuning
    scroll_sensitivity: float = 1.25
    scroll_deadzone_norm: float = 0.012
    scroll_cooldown: float = 0.03


@dataclass
class CursorConfig:
    """Cursor movement, sensitivity, smoothing, and active movement area."""

    sensitivity: float = 1.15
    smoothing: float = 0.38  # 0.05 (very smooth/slow) to 0.90 (fast/direct)
    deadzone_px: float = 2.0
    max_jump_px: float = 240.0
    screen_edge_margin_px: int = 8

    # Active movement box inside webcam frame (normalized [0.0, 1.0])
    roi_left: float = 0.16
    roi_right: float = 0.16
    roi_top: float = 0.12
    roi_bottom: float = 0.24


@dataclass
class CameraConfig:
    """Webcam capture and MediaPipe HandLandmarker configuration."""

    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 30
    flip_horizontal: bool = True

    max_num_hands: int = 1
    min_detection_confidence: float = 0.65
    min_presence_confidence: float = 0.65
    min_tracking_confidence: float = 0.65


@dataclass
class AppConfig:
    """Master application configuration with thread-safe update helpers."""

    app_name: str = "AI-BASED VIRTUAL MOUSE"
    app_subtitle: str = "Control Your Computer with Hand Gestures Using Artificial Intelligence"
    version: str = "1.0.0"

    mouse_control_enabled: bool = False
    drag_mode_active: bool = False
    scroll_mode_active: bool = False

    drag_toggle_key: str = "D"
    scroll_toggle_key: str = "S"

    camera: CameraConfig = field(default_factory=CameraConfig)
    cursor: CursorConfig = field(default_factory=CursorConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)

    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False, compare=False)

    def set_roi_margin(self, horizontal: float, top: float | None = None, bottom: float | None = None) -> None:
        """Update the active movement area margins safely."""
        with self._lock:
            h = max(0.05, min(0.35, float(horizontal)))
            self.cursor.roi_left = h
            self.cursor.roi_right = h
            if top is not None:
                self.cursor.roi_top = max(0.05, min(0.35, float(top)))
            if bottom is not None:
                self.cursor.roi_bottom = max(0.08, min(0.40, float(bottom)))

    def reset_defaults(self) -> None:
        """Restore factory default settings while preserving lock."""
        with self._lock:
            defaults = AppConfig()
            self.drag_toggle_key = defaults.drag_toggle_key
            self.scroll_toggle_key = defaults.scroll_toggle_key
            self.camera = defaults.camera
            self.cursor = defaults.cursor
            self.gesture = defaults.gesture

    def to_dict(self) -> dict:
        """Serialize configuration to a JSON-compatible dictionary."""
        with self._lock:
            return {
                "drag_toggle_key": self.drag_toggle_key,
                "scroll_toggle_key": self.scroll_toggle_key,
                "camera": asdict(self.camera),
                "cursor": asdict(self.cursor),
                "gesture": asdict(self.gesture),
            }

    def save(self, filepath: Path = SETTINGS_FILE) -> None:
        """Persist configuration to JSON file."""
        data = self.to_dict()
        os.makedirs(filepath.parent, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)

    @classmethod
    def load(cls, filepath: Path = SETTINGS_FILE) -> "AppConfig":
        """Load configuration from JSON file if present, else return defaults."""
        cfg = cls()
        if not filepath.exists():
            return cfg
        try:
            with open(filepath, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if "drag_toggle_key" in raw and raw["drag_toggle_key"] in WINDOWS_VK_MAP:
                cfg.drag_toggle_key = raw["drag_toggle_key"]
            if "scroll_toggle_key" in raw and raw["scroll_toggle_key"] in WINDOWS_VK_MAP:
                cfg.scroll_toggle_key = raw["scroll_toggle_key"]
            if isinstance(raw.get("camera"), dict):
                for k, v in raw["camera"].items():
                    if hasattr(cfg.camera, k):
                        setattr(cfg.camera, k, v)
            if isinstance(raw.get("cursor"), dict):
                for k, v in raw["cursor"].items():
                    if hasattr(cfg.cursor, k):
                        setattr(cfg.cursor, k, v)
            if isinstance(raw.get("gesture"), dict):
                for k, v in raw["gesture"].items():
                    if hasattr(cfg.gesture, k):
                        setattr(cfg.gesture, k, v)
        except Exception:
            return cls()
        return cfg
