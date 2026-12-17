"""Real-time webcam capture and MediaPipe 21-point hand landmark tracking."""

from __future__ import annotations

import logging
import math
import os
import platform
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from config import HAND_LANDMARKER_MODEL_URL, MODEL_PATH, CameraConfig, CursorConfig

logger = logging.getLogger(__name__)


# MediaPipe 21-point landmark indices
class HandLandmarkIndex:
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


FINGERTIP_INDICES: Dict[str, int] = {
    "thumb": HandLandmarkIndex.THUMB_TIP,
    "index": HandLandmarkIndex.INDEX_TIP,
    "middle": HandLandmarkIndex.MIDDLE_TIP,
    "ring": HandLandmarkIndex.RING_TIP,
    "little": HandLandmarkIndex.PINKY_TIP,
}

# BGR colors for OpenCV visualization (matching purple/cyan dark theme)
COLOR_CYAN = (238, 211, 34)       # #22D3EE in BGR
COLOR_PURPLE = (247, 85, 168)     # #A855F7 in BGR
COLOR_PURPLE_DEEP = (237, 58, 124)
COLOR_GREEN = (129, 185, 16)      # #10B981 in BGR
COLOR_AMBER = (11, 158, 245)      # #F59E0B in BGR
COLOR_RED = (68, 68, 239)         # #EF4444 in BGR
COLOR_WHITE = (248, 250, 252)
COLOR_DARK_BG = (18, 16, 14)


@dataclass
class HandTrackingResult:
    """Structured output for a single processed frame."""

    hand_detected: bool = False
    handedness: str = "Unknown"
    confidence: float = 0.0
    landmarks_norm: List[Tuple[float, float, float]] = field(default_factory=list)
    landmarks_px: List[Tuple[int, int]] = field(default_factory=list)
    fingertips_norm: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    fingertips_px: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    fingers_up: Dict[str, bool] = field(
        default_factory=lambda: {
            "thumb": False,
            "index": False,
            "middle": False,
            "ring": False,
            "little": False,
        }
    )
    palm_size_norm: float = 0.1
    palm_size_px: float = 60.0
    bounding_box_px: Optional[Tuple[int, int, int, int]] = None


def ensure_hand_landmarker_model(model_path: Path = MODEL_PATH) -> Path:
    """Ensure the MediaPipe hand_landmarker.task file exists locally."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    os.makedirs(model_path.parent, exist_ok=True)
    logger.info("Downloading MediaPipe hand_landmarker.task to %s ...", model_path)
    try:
        urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, str(model_path))
    except Exception as exc:
        raise FileNotFoundError(
            f"Missing MediaPipe hand model at '{model_path}' and automatic download failed: {exc}"
        ) from exc

    if not model_path.exists() or model_path.stat().st_size == 0:
        raise FileNotFoundError(f"Downloaded hand model at '{model_path}' is empty or invalid.")
    return model_path


def probe_available_cameras(max_index: int = 4) -> List[int]:
    """Return a list of accessible camera indices."""
    available: List[int] = []
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend)
        try:
            if cap is not None and cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    available.append(idx)
        except Exception:
            pass
        finally:
            if cap is not None:
                cap.release()
    return available if available else [0]


class WebcamManager:
    """Manages safe single-instance webcam opening, frame capture, and release."""

    def __init__(self, camera_config: CameraConfig) -> None:
        self._config = camera_config
        self._cap: Optional[cv2.VideoCapture] = None
        self._is_open = False
        self._last_error: Optional[str] = None

    @property
    def is_open(self) -> bool:
        return self._is_open and self._cap is not None and self._cap.isOpened()

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def open(self, camera_index: Optional[int] = None) -> bool:
        """Open the webcam safely, releasing any prior handle first."""
        self.release()
        idx = self._config.camera_index if camera_index is None else int(camera_index)
        self._config.camera_index = idx
        self._last_error = None

        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        try:
            cap = cv2.VideoCapture(idx, backend)
            if not cap or not cap.isOpened():
                # Fallback to default backend if DSHOW failed
                if cap:
                    cap.release()
                cap = cv2.VideoCapture(idx)

            if not cap or not cap.isOpened():
                self._last_error = (
                    f"Unable to open camera {idx}. Check webcam connection and Windows camera permissions."
                )
                if cap:
                    cap.release()
                self._is_open = False
                return False

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.frame_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.frame_height)
            cap.set(cv2.CAP_PROP_FPS, self._config.target_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Verify a real frame can be grabbed
            ok, frame = cap.read()
            if not ok or frame is None:
                self._last_error = f"Camera {idx} opened but returned no video frames (permission or hardware issue)."
                cap.release()
                self._is_open = False
                return False

            self._cap = cap
            self._is_open = True
            return True
        except Exception as exc:
            self._last_error = f"Camera error on index {idx}: {exc}"
            self._is_open = False
            return False

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single BGR frame (mirrored if configured)."""
        if not self.is_open or self._cap is None:
            return False, None
        try:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._last_error = "Webcam disconnected or frame read failed."
                return False, None
            if self._config.flip_horizontal:
                frame = cv2.flip(frame, 1)
            return True, frame
        except Exception as exc:
            self._last_error = f"Webcam capture error: {exc}"
            return False, None

    def release(self) -> None:
        """Release camera resources cleanly."""
        self._is_open = False
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None


class HandTracker:
    """MediaPipe Tasks HandLandmarker wrapper for 21-point real-time tracking."""

    def __init__(self, camera_config: CameraConfig, model_path: Path = MODEL_PATH) -> None:
        self._config = camera_config
        self._model_path = ensure_hand_landmarker_model(model_path)
        self._landmarker: Optional[vision.HandLandmarker] = None
        self._last_timestamp_ms: int = 0
        self._connections = list(vision.HandLandmarksConnections.HAND_CONNECTIONS)
        self._initialize_landmarker()

    def _initialize_landmarker(self) -> None:
        """Create the MediaPipe HandLandmarker instance in VIDEO mode."""
        self.close()
        base_options = mp_tasks.BaseOptions(model_asset_path=str(self._model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self._config.max_num_hands,
            min_hand_detection_confidence=self._config.min_detection_confidence,
            min_hand_presence_confidence=self._config.min_presence_confidence,
            min_tracking_confidence=self._config.min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = 0

    def process_frame(self, bgr_frame: np.ndarray) -> HandTrackingResult:
        """Detect hand and extract all 21 landmarks from a BGR OpenCV frame."""
        if self._landmarker is None or bgr_frame is None or bgr_frame.size == 0:
            return HandTrackingResult()

        h, w = bgr_frame.shape[:2]
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        now_ms = int(time.monotonic() * 1000)
        if now_ms <= self._last_timestamp_ms:
            now_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = now_ms

        detection = self._landmarker.detect_for_video(mp_image, now_ms)
        if not detection.hand_landmarks:
            return HandTrackingResult()

        hand_lms = detection.hand_landmarks[0]
        handedness = "Unknown"
        confidence = 0.0
        if detection.handedness and detection.handedness[0]:
            cat = detection.handedness[0][0]
            handedness = cat.category_name or "Unknown"
            confidence = float(cat.score)

        landmarks_norm: List[Tuple[float, float, float]] = []
        landmarks_px: List[Tuple[int, int]] = []
        xs: List[int] = []
        ys: List[int] = []

        for lm in hand_lms:
            nx = float(min(1.0, max(0.0, lm.x)))
            ny = float(min(1.0, max(0.0, lm.y)))
            nz = float(lm.z)
            px = int(round(nx * (w - 1)))
            py = int(round(ny * (h - 1)))
            landmarks_norm.append((nx, ny, nz))
            landmarks_px.append((px, py))
            xs.append(px)
            ys.append(py)

        fingertips_norm = {
            name: (landmarks_norm[idx][0], landmarks_norm[idx][1])
            for name, idx in FINGERTIP_INDICES.items()
        }
        fingertips_px = {
            name: landmarks_px[idx]
            for name, idx in FINGERTIP_INDICES.items()
        }

        # Palm size (wrist 0 to middle MCP 9) used as a scale-invariant reference
        wx, wy, _ = landmarks_norm[HandLandmarkIndex.WRIST]
        mx, my, _ = landmarks_norm[HandLandmarkIndex.MIDDLE_MCP]
        palm_size_norm = max(0.04, math.hypot(mx - wx, my - wy))

        wpx, wpy = landmarks_px[HandLandmarkIndex.WRIST]
        mpx, mpy = landmarks_px[HandLandmarkIndex.MIDDLE_MCP]
        palm_size_px = max(20.0, math.hypot(mpx - wpx, mpy - wpy))

        fingers_up = self._compute_fingers_up(landmarks_norm)
        pad = 14
        bbox = (
            max(0, min(xs) - pad),
            max(0, min(ys) - pad),
            min(w - 1, max(xs) + pad),
            min(h - 1, max(ys) + pad),
        )

        return HandTrackingResult(
            hand_detected=True,
            handedness=handedness,
            confidence=confidence,
            landmarks_norm=landmarks_norm,
            landmarks_px=landmarks_px,
            fingertips_norm=fingertips_norm,
            fingertips_px=fingertips_px,
            fingers_up=fingers_up,
            palm_size_norm=palm_size_norm,
            palm_size_px=palm_size_px,
            bounding_box_px=bbox,
        )

    @staticmethod
    def _compute_fingers_up(lms: List[Tuple[float, float, float]]) -> Dict[str, bool]:
        """Determine extension state of all 5 fingers regardless of hand rotation."""
        wrist = lms[HandLandmarkIndex.WRIST]
        pinky_mcp = lms[HandLandmarkIndex.PINKY_MCP]
        index_mcp = lms[HandLandmarkIndex.INDEX_MCP]

        def dist2d(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
            return math.hypot(a[0] - b[0], a[1] - b[1])

        # Thumb: compare tip vs IP distance from pinky MCP and index MCP
        thumb_tip = lms[HandLandmarkIndex.THUMB_TIP]
        thumb_ip = lms[HandLandmarkIndex.THUMB_IP]
        thumb_up = dist2d(thumb_tip, pinky_mcp) > dist2d(thumb_ip, pinky_mcp) * 1.12 and (
            dist2d(thumb_tip, index_mcp) > dist2d(thumb_ip, index_mcp) * 0.95
        )

        def finger_extended(tip_idx: int, pip_idx: int) -> bool:
            return dist2d(lms[tip_idx], wrist) > dist2d(lms[pip_idx], wrist) * 1.08

        return {
            "thumb": thumb_up,
            "index": finger_extended(HandLandmarkIndex.INDEX_TIP, HandLandmarkIndex.INDEX_PIP),
            "middle": finger_extended(HandLandmarkIndex.MIDDLE_TIP, HandLandmarkIndex.MIDDLE_PIP),
            "ring": finger_extended(HandLandmarkIndex.RING_TIP, HandLandmarkIndex.RING_PIP),
            "little": finger_extended(HandLandmarkIndex.PINKY_TIP, HandLandmarkIndex.PINKY_PIP),
        }

    def draw_overlay(
        self,
        frame: np.ndarray,
        result: HandTrackingResult,
        cursor_cfg: CursorConfig,
        gesture_label: str = "",
        banner_text: str = "",
        banner_color: Tuple[int, int, int] = COLOR_CYAN,
        active_pair: Optional[str] = None,
    ) -> np.ndarray:
        """Draw ROI zone, 21 hand landmarks, connections, and live status HUD on frame."""
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # 1. Draw active movement ROI rectangle with sleek corner brackets
        x1 = int(cursor_cfg.roi_left * w)
        y1 = int(cursor_cfg.roi_top * h)
        x2 = int((1.0 - cursor_cfg.roi_right) * w)
        y2 = int((1.0 - cursor_cfg.roi_bottom) * h)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (70, 50, 110), 1)
        bracket = 18
        for (bx, by, dx, dy) in [
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ]:
            cv2.line(annotated, (bx, by), (bx + dx * bracket, by), COLOR_CYAN, 2, cv2.LINE_AA)
            cv2.line(annotated, (bx, by), (bx, by + dy * bracket), COLOR_CYAN, 2, cv2.LINE_AA)

        cv2.putText(
            annotated,
            "ACTIVE CURSOR ZONE",
            (x1 + 8, max(16, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            COLOR_CYAN,
            1,
            cv2.LINE_AA,
        )

        # 2. If no hand detected, render clear status overlay
        if not result.hand_detected:
            overlay = annotated.copy()
            box_w, box_h = 260, 42
            cx, cy = w // 2, h // 2
            cv2.rectangle(
                overlay,
                (cx - box_w // 2, cy - box_h // 2),
                (cx + box_w // 2, cy + box_h // 2),
                COLOR_DARK_BG,
                -1,
            )
            cv2.addWeighted(overlay, 0.72, annotated, 0.28, 0, annotated)
            cv2.rectangle(
                annotated,
                (cx - box_w // 2, cy - box_h // 2),
                (cx + box_w // 2, cy + box_h // 2),
                COLOR_PURPLE,
                1,
            )
            cv2.putText(
                annotated,
                "NO HAND DETECTED",
                (cx - 102, cy + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                COLOR_WHITE,
                2,
                cv2.LINE_AA,
            )
            return annotated

        # 3. Draw 21-point skeleton connections
        pts = result.landmarks_px
        for conn in self._connections:
            p1 = pts[conn.start]
            p2 = pts[conn.end]
            cv2.line(annotated, p1, p2, COLOR_PURPLE_DEEP, 2, cv2.LINE_AA)

        # Highlight active gesture pinch line
        if active_pair == "left" and "index" in result.fingertips_px and "middle" in result.fingertips_px:
            p_idx = result.fingertips_px["index"]
            p_mid = result.fingertips_px["middle"]
            cv2.line(annotated, p_idx, p_mid, COLOR_GREEN, 3, cv2.LINE_AA)
            mid_pt = ((p_idx[0] + p_mid[0]) // 2, (p_idx[1] + p_mid[1]) // 2)
            cv2.circle(annotated, mid_pt, 9, COLOR_GREEN, 2, cv2.LINE_AA)
        elif active_pair == "right" and "index" in result.fingertips_px and "thumb" in result.fingertips_px:
            p_idx = result.fingertips_px["index"]
            p_th = result.fingertips_px["thumb"]
            cv2.line(annotated, p_idx, p_th, COLOR_AMBER, 3, cv2.LINE_AA)
            mid_pt = ((p_idx[0] + p_th[0]) // 2, (p_idx[1] + p_th[1]) // 2)
            cv2.circle(annotated, mid_pt, 9, COLOR_AMBER, 2, cv2.LINE_AA)
        elif active_pair == "scroll" and "index" in result.fingertips_px and "middle" in result.fingertips_px:
            p_idx = result.fingertips_px["index"]
            p_mid = result.fingertips_px["middle"]
            cv2.line(annotated, p_idx, p_mid, COLOR_CYAN, 3, cv2.LINE_AA)

        # Draw landmark joints and distinct fingertip rings
        tip_colors = {
            HandLandmarkIndex.THUMB_TIP: COLOR_AMBER,
            HandLandmarkIndex.INDEX_TIP: COLOR_CYAN,
            HandLandmarkIndex.MIDDLE_TIP: COLOR_PURPLE,
            HandLandmarkIndex.RING_TIP: (180, 140, 220),
            HandLandmarkIndex.PINKY_TIP: (180, 140, 220),
        }
        for idx, (px, py) in enumerate(pts):
            if idx in tip_colors:
                color = tip_colors[idx]
                cv2.circle(annotated, (px, py), 8, color, 2, cv2.LINE_AA)
                cv2.circle(annotated, (px, py), 4, COLOR_WHITE, -1, cv2.LINE_AA)
            else:
                cv2.circle(annotated, (px, py), 4, COLOR_CYAN, -1, cv2.LINE_AA)

        # 4. Draw translucent top HUD banner when an explicit action/gesture triggers
        display_msg = banner_text or gesture_label
        if display_msg:
            overlay = annotated.copy()
            cv2.rectangle(overlay, (12, h - 46), (min(w - 12, 340), h - 12), COLOR_DARK_BG, -1)
            cv2.addWeighted(overlay, 0.78, annotated, 0.22, 0, annotated)
            cv2.rectangle(annotated, (12, h - 46), (min(w - 12, 340), h - 12), banner_color, 1)
            cv2.putText(
                annotated,
                display_msg,
                (22, h - 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                banner_color,
                2,
                cv2.LINE_AA,
            )

        return annotated

    def close(self) -> None:
        """Release MediaPipe HandLandmarker resources."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
