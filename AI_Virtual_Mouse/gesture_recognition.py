"""Gesture recognition state machine using MediaPipe 21-point hand landmarks."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

from config import AppConfig
from hand_tracking import HandTrackingResult


class GestureType(str, Enum):
    NO_HAND = "No Hand Detected"
    MOVING_CURSOR = "Moving Cursor"
    LEFT_CLICK = "Left Click"
    RIGHT_CLICK = "Right Click"
    DOUBLE_CLICK = "Double Click"
    DRAG_MODE = "Drag Mode"
    SCROLLING = "Scrolling"
    IDLE = "Hand Idle"


@dataclass
class GestureDecision:
    """Output of a single gesture evaluation step."""

    gesture: GestureType = GestureType.NO_HAND
    action: Optional[str] = None  # "left_click", "right_click", "double_click", "scroll"
    move_cursor: bool = False
    cursor_norm: Optional[Tuple[float, float]] = None
    scroll_delta: int = 0
    banner_text: str = ""
    active_pair: Optional[str] = None  # "left", "right", "scroll"
    dist_index_middle: float = 1.0
    dist_index_thumb: float = 1.0


class GestureRecognizer:
    """Converts HandTrackingResult into debounced, conflict-free mouse gestures."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config

        # Latch / separation states (must separate fingers before re-triggering)
        self._left_latched: bool = False
        self._right_latched: bool = False
        self._left_release_frames: int = 0
        self._right_release_frames: int = 0

        # Timing & debounce
        self._last_left_trigger_time: float = 0.0
        self._last_right_trigger_time: float = 0.0
        self._last_left_click_for_double: float = 0.0
        self._last_scroll_time: float = 0.0

        # Scroll tracking
        self._prev_scroll_y: Optional[float] = None
        self._scroll_engaged: bool = False

        # Banner persistence so click indicators stay readable in UI & video HUD
        self._sticky_banner_text: str = ""
        self._sticky_gesture: Optional[GestureType] = None
        self._sticky_until: float = 0.0

    def reset(self) -> None:
        """Reset all transient gesture states."""
        self._left_latched = False
        self._right_latched = False
        self._left_release_frames = 0
        self._right_release_frames = 0
        self._prev_scroll_y = None
        self._scroll_engaged = False
        self._sticky_banner_text = ""
        self._sticky_gesture = None
        self._sticky_until = 0.0

    @staticmethod
    def _norm_distance(
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        palm_size_norm: float,
    ) -> float:
        """Compute scale-invariant Euclidean distance between two normalized points."""
        raw = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
        return raw / max(0.04, palm_size_norm)

    def _set_sticky(self, gesture: GestureType, banner: str, now: float, duration: float = 0.75) -> None:
        self._sticky_gesture = gesture
        self._sticky_banner_text = banner
        self._sticky_until = now + duration

    def evaluate(self, tracking: HandTrackingResult, now: Optional[float] = None) -> GestureDecision:
        """Evaluate current frame's landmarks and return the active gesture decision."""
        ts = time.monotonic() if now is None else now
        g_cfg = self._config.gesture

        if not tracking.hand_detected:
            self._left_latched = False
            self._right_latched = False
            self._prev_scroll_y = None
            self._scroll_engaged = False
            banner = "DRAG MODE ON" if self._config.drag_mode_active else ""
            return GestureDecision(
                gesture=GestureType.NO_HAND,
                banner_text=banner,
            )

        index_pt = tracking.fingertips_norm["index"]
        middle_pt = tracking.fingertips_norm["middle"]
        thumb_pt = tracking.fingertips_norm["thumb"]
        palm = tracking.palm_size_norm

        d_idx_mid = self._norm_distance(index_pt, middle_pt, palm)
        d_idx_th = self._norm_distance(index_pt, thumb_pt, palm)

        # Update finger separation / release hysteresis
        left_release_thresh = g_cfg.left_click_threshold * g_cfg.release_hysteresis
        right_release_thresh = g_cfg.right_click_threshold * g_cfg.release_hysteresis

        if self._left_latched:
            if d_idx_mid > left_release_thresh:
                self._left_release_frames += 1
                if self._left_release_frames >= 2:
                    self._left_latched = False
                    self._left_release_frames = 0
            else:
                self._left_release_frames = 0

        if self._right_latched:
            if d_idx_th > right_release_thresh:
                self._right_release_frames += 1
                if self._right_release_frames >= 2:
                    self._right_latched = False
                    self._right_release_frames = 0
            else:
                self._right_release_frames = 0

        # 1. PRIORITY: DRAG MODE (dedicated keyboard toggle)
        if self._config.drag_mode_active and g_cfg.enable_drag_drop:
            self._prev_scroll_y = None
            self._scroll_engaged = False
            return GestureDecision(
                gesture=GestureType.DRAG_MODE,
                move_cursor=g_cfg.enable_cursor_move,
                cursor_norm=index_pt,
                banner_text="DRAG MODE ON",
                dist_index_middle=d_idx_mid,
                dist_index_thumb=d_idx_th,
            )

        # 2. PRIORITY: DEDICATED SCROLLING MODE
        if self._config.scroll_mode_active and g_cfg.enable_scroll:
            # Never trigger left or right clicks while in dedicated scroll mode
            scroll_engage_thresh = g_cfg.scroll_pinch_threshold
            scroll_release_thresh = scroll_engage_thresh * 1.28

            if not self._scroll_engaged and d_idx_mid <= scroll_engage_thresh:
                self._scroll_engaged = True
                self._prev_scroll_y = (index_pt[1] + middle_pt[1]) * 0.5
            elif self._scroll_engaged and d_idx_mid > scroll_release_thresh:
                self._scroll_engaged = False
                self._prev_scroll_y = None

            if self._scroll_engaged:
                mid_y = (index_pt[1] + middle_pt[1]) * 0.5
                scroll_delta = 0
                banner = "SCROLL MODE READY"

                if self._prev_scroll_y is not None and (ts - self._last_scroll_time) >= g_cfg.scroll_cooldown:
                    dy = mid_y - self._prev_scroll_y
                    if abs(dy) >= g_cfg.scroll_deadzone_norm:
                        # Moving fingers UP (dy < 0) scrolls UP (+delta)
                        raw_scroll = -dy * 1800.0 * g_cfg.scroll_sensitivity
                        scroll_delta = int(max(-900, min(900, round(raw_scroll))))
                        if scroll_delta != 0:
                            self._last_scroll_time = ts
                            self._prev_scroll_y = mid_y
                            banner = "SCROLLING UP" if scroll_delta > 0 else "SCROLLING DOWN"
                            self._set_sticky(GestureType.SCROLLING, banner, ts, duration=0.35)
                else:
                    if self._prev_scroll_y is None:
                        self._prev_scroll_y = mid_y

                if scroll_delta == 0 and ts < self._sticky_until and self._sticky_gesture == GestureType.SCROLLING:
                    banner = self._sticky_banner_text

                return GestureDecision(
                    gesture=GestureType.SCROLLING,
                    action="scroll" if scroll_delta != 0 else None,
                    move_cursor=False,
                    scroll_delta=scroll_delta,
                    banner_text=banner,
                    active_pair="scroll",
                    dist_index_middle=d_idx_mid,
                    dist_index_thumb=d_idx_th,
                )

            return GestureDecision(
                gesture=GestureType.SCROLLING,
                move_cursor=False,
                banner_text="SCROLL MODE: PINCH INDEX + MIDDLE",
                dist_index_middle=d_idx_mid,
                dist_index_thumb=d_idx_th,
            )

        # Not in scroll mode -> reset scroll anchor
        self._scroll_engaged = False
        self._prev_scroll_y = None

        # 3. PRIORITY: LEFT CLICK / DOUBLE CLICK (Index + Middle fingertips together)
        left_candidate = (
            g_cfg.enable_left_click
            and not self._left_latched
            and not self._right_latched
            and d_idx_mid <= g_cfg.left_click_threshold
            and d_idx_mid < d_idx_th * 0.92
            and d_idx_th > g_cfg.right_click_threshold * 0.95
            and (ts - self._last_left_trigger_time) >= g_cfg.click_cooldown
        )
        if left_candidate:
            self._left_latched = True
            self._left_release_frames = 0
            self._last_left_trigger_time = ts

            elapsed = ts - self._last_left_click_for_double
            if (
                g_cfg.enable_double_click
                and self._last_left_click_for_double > 0.0
                and g_cfg.double_click_min_interval <= elapsed <= g_cfg.double_click_max_interval
            ):
                self._last_left_click_for_double = 0.0
                self._set_sticky(GestureType.DOUBLE_CLICK, "DOUBLE CLICK DETECTED", ts, duration=0.90)
                return GestureDecision(
                    gesture=GestureType.DOUBLE_CLICK,
                    action="double_click",
                    move_cursor=False,
                    cursor_norm=index_pt,
                    banner_text="DOUBLE CLICK DETECTED",
                    active_pair="left",
                    dist_index_middle=d_idx_mid,
                    dist_index_thumb=d_idx_th,
                )

            self._last_left_click_for_double = ts
            self._set_sticky(GestureType.LEFT_CLICK, "LEFT CLICK DETECTED", ts, duration=0.75)
            return GestureDecision(
                gesture=GestureType.LEFT_CLICK,
                action="left_click",
                move_cursor=False,
                cursor_norm=index_pt,
                banner_text="LEFT CLICK DETECTED",
                active_pair="left",
                dist_index_middle=d_idx_mid,
                dist_index_thumb=d_idx_th,
            )

        # 4. PRIORITY: RIGHT CLICK (Index + Thumb tips together)
        right_candidate = (
            g_cfg.enable_right_click
            and not self._right_latched
            and not self._left_latched
            and d_idx_th <= g_cfg.right_click_threshold
            and d_idx_th < d_idx_mid * 0.92
            and d_idx_mid > g_cfg.left_click_threshold * 0.95
            and (ts - self._last_right_trigger_time) >= g_cfg.click_cooldown
        )
        if right_candidate:
            self._right_latched = True
            self._right_release_frames = 0
            self._last_right_trigger_time = ts
            # Reset pending double-click sequence if user right-clicks
            self._last_left_click_for_double = 0.0
            self._set_sticky(GestureType.RIGHT_CLICK, "RIGHT CLICK DETECTED", ts, duration=0.75)
            return GestureDecision(
                gesture=GestureType.RIGHT_CLICK,
                action="right_click",
                move_cursor=False,
                cursor_norm=index_pt,
                banner_text="RIGHT CLICK DETECTED",
                active_pair="right",
                dist_index_middle=d_idx_mid,
                dist_index_thumb=d_idx_th,
            )

        # 5. Freeze cursor slightly while a pinch is held or nearly engaged so clicks stay accurate
        approaching_left = d_idx_mid <= g_cfg.left_click_threshold * 1.12
        approaching_right = d_idx_th <= g_cfg.right_click_threshold * 1.12
        pinch_holding = self._left_latched or self._right_latched

        if pinch_holding or approaching_left or approaching_right:
            active_pair = "left" if (self._left_latched or approaching_left) else "right"
            if ts < self._sticky_until and self._sticky_gesture is not None:
                return GestureDecision(
                    gesture=self._sticky_gesture,
                    move_cursor=False,
                    cursor_norm=index_pt,
                    banner_text=self._sticky_banner_text,
                    active_pair=active_pair,
                    dist_index_middle=d_idx_mid,
                    dist_index_thumb=d_idx_th,
                )

        # 6. PRIORITY: CURSOR MOVEMENT (Index finger tracked inside movement zone)
        if g_cfg.enable_cursor_move:
            # Move cursor whenever index is extended OR at least not a closed fist
            any_extended = any(tracking.fingers_up.values())
            if tracking.fingers_up.get("index", False) or any_extended:
                banner = self._sticky_banner_text if ts < self._sticky_until else ""
                active_gesture = (
                    self._sticky_gesture
                    if (ts < self._sticky_until and self._sticky_gesture is not None)
                    else GestureType.MOVING_CURSOR
                )
                return GestureDecision(
                    gesture=active_gesture,
                    move_cursor=True,
                    cursor_norm=index_pt,
                    banner_text=banner,
                    dist_index_middle=d_idx_mid,
                    dist_index_thumb=d_idx_th,
                )

        return GestureDecision(
            gesture=GestureType.IDLE,
            move_cursor=False,
            banner_text="HAND IDLE",
            dist_index_middle=d_idx_mid,
            dist_index_thumb=d_idx_th,
        )
