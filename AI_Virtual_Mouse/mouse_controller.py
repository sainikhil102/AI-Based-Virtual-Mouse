"""Windows mouse control, coordinate smoothing, and global hotkey detection."""

from __future__ import annotations

import ctypes
import logging
import math
import platform
from typing import Dict, Optional, Tuple

import numpy as np
import pyautogui

from config import WINDOWS_VK_MAP, AppConfig

logger = logging.getLogger(__name__)

# Configure PyAutoGUI for responsive real-time control
pyautogui.PAUSE = 0.0
pyautogui.FAILSAFE = True


class GlobalKeyMonitor:
    """Edge-triggered global keyboard key monitor using Windows GetAsyncKeyState."""

    def __init__(self) -> None:
        self._prev_state: Dict[str, bool] = {}
        self._is_windows = platform.system() == "Windows"
        self._user32 = ctypes.windll.user32 if self._is_windows else None

    def poll_pressed(self, key_name: str) -> bool:
        """Return True once on the rising edge when the configured key is pressed."""
        if not self._is_windows or self._user32 is None:
            return False

        vk_code = WINDOWS_VK_MAP.get(key_name.upper())
        if vk_code is None:
            return False

        try:
            state = bool(self._user32.GetAsyncKeyState(vk_code) & 0x8000)
        except Exception:
            return False

        was_pressed = self._prev_state.get(key_name, False)
        self._prev_state[key_name] = state
        return state and not was_pressed

    def reset(self) -> None:
        self._prev_state.clear()


class MouseController:
    """Translates normalized hand coordinates and gestures into real Windows mouse actions."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._screen_w, self._screen_h = pyautogui.size()

        self._smooth_x: Optional[float] = None
        self._smooth_y: Optional[float] = None
        self._last_click_pos: Optional[Tuple[int, int]] = None
        self._is_dragging: bool = False

    @property
    def screen_size(self) -> Tuple[int, int]:
        return self._screen_w, self._screen_h

    @property
    def is_dragging(self) -> bool:
        return self._is_dragging

    def reset_smoothing(self) -> None:
        """Reset cursor interpolation state (e.g., when hand disappears)."""
        self._smooth_x = None
        self._smooth_y = None

    def map_to_screen(self, norm_x: float, norm_y: float) -> Tuple[float, float]:
        """Convert normalized webcam ROI coordinates into clamped screen coordinates."""
        c_cfg = self._config.cursor

        roi_x1 = c_cfg.roi_left
        roi_x2 = max(roi_x1 + 0.10, 1.0 - c_cfg.roi_right)
        roi_y1 = c_cfg.roi_top
        roi_y2 = max(roi_y1 + 0.10, 1.0 - c_cfg.roi_bottom)

        # Normalize within active ROI [0.0, 1.0]
        rel_x = float(np.interp(norm_x, [roi_x1, roi_x2], [0.0, 1.0]))
        rel_y = float(np.interp(norm_y, [roi_y1, roi_y2], [0.0, 1.0]))

        # Apply sensitivity centered at (0.5, 0.5)
        sens = max(0.3, min(3.0, c_cfg.sensitivity))
        scaled_x = 0.5 + (rel_x - 0.5) * sens
        scaled_y = 0.5 + (rel_y - 0.5) * sens

        margin = c_cfg.screen_edge_margin_px
        target_x = float(np.clip(scaled_x * self._screen_w, margin, self._screen_w - margin))
        target_y = float(np.clip(scaled_y * self._screen_h, margin, self._screen_h - margin))
        return target_x, target_y

    def move_cursor(self, norm_x: float, norm_y: float) -> Optional[Tuple[int, int]]:
        """Smoothly move the actual Windows cursor to the mapped fingertip location."""
        if not self._config.mouse_control_enabled:
            return None

        target_x, target_y = self.map_to_screen(norm_x, norm_y)
        c_cfg = self._config.cursor

        if self._smooth_x is None or self._smooth_y is None:
            try:
                cur_x, cur_y = pyautogui.position()
                self._smooth_x = float(cur_x)
                self._smooth_y = float(cur_y)
            except Exception:
                self._smooth_x = target_x
                self._smooth_y = target_y

        dx = target_x - self._smooth_x
        dy = target_y - self._smooth_y
        dist = math.hypot(dx, dy)

        # Deadzone eliminates sub-pixel shaking when hand is steady
        if dist < c_cfg.deadzone_px:
            return int(round(self._smooth_x)), int(round(self._smooth_y))

        # Prevent sudden single-frame cursor jumps
        if dist > c_cfg.max_jump_px:
            scale = c_cfg.max_jump_px / dist
            dx *= scale
            dy *= scale
            dist = c_cfg.max_jump_px

        # Adaptive interpolation: smoother when moving slowly, snappier when moving fast
        base_alpha = max(0.06, min(0.92, c_cfg.smoothing))
        speed_boost = min(0.35, dist / 260.0)
        alpha = min(0.95, base_alpha + speed_boost * (1.0 - base_alpha))

        self._smooth_x += dx * alpha
        self._smooth_y += dy * alpha

        ix = int(round(self._smooth_x))
        iy = int(round(self._smooth_y))

        try:
            pyautogui.moveTo(ix, iy)
        except pyautogui.FailSafeException:
            logger.warning("PyAutoGUI fail-safe triggered near screen corner.")
        except Exception as exc:
            logger.debug("Cursor move failed: %s", exc)

        return ix, iy

    def left_click(self) -> None:
        """Perform an actual Windows left mouse click."""
        if not self._config.mouse_control_enabled:
            return
        try:
            pos = pyautogui.position()
            self._last_click_pos = (int(pos.x), int(pos.y))
            pyautogui.click(button="left")
        except pyautogui.FailSafeException:
            logger.warning("PyAutoGUI fail-safe prevented left click.")
        except Exception as exc:
            logger.error("Left click error: %s", exc)

    def right_click(self) -> None:
        """Perform an actual Windows right mouse click."""
        if not self._config.mouse_control_enabled:
            return
        try:
            pyautogui.click(button="right")
        except pyautogui.FailSafeException:
            logger.warning("PyAutoGUI fail-safe prevented right click.")
        except Exception as exc:
            logger.error("Right click error: %s", exc)

    def double_click(self, reuse_anchor: bool = True) -> None:
        """Perform an actual Windows double click."""
        if not self._config.mouse_control_enabled:
            return
        try:
            if reuse_anchor and self._last_click_pos is not None:
                # 1st click already fired on first pinch; move back to anchor and click again
                ax, ay = self._last_click_pos
                pyautogui.click(x=ax, y=ay, button="left")
                self._last_click_pos = None
            else:
                pyautogui.doubleClick(button="left")
        except pyautogui.FailSafeException:
            logger.warning("PyAutoGUI fail-safe prevented double click.")
        except Exception as exc:
            logger.error("Double click error: %s", exc)

    def start_drag(self) -> None:
        """Hold down the left mouse button for drag-and-drop."""
        if not self._config.mouse_control_enabled:
            return
        if not self._is_dragging:
            try:
                pyautogui.mouseDown(button="left")
                self._is_dragging = True
            except Exception as exc:
                logger.error("Start drag error: %s", exc)

    def stop_drag(self) -> None:
        """Release the left mouse button safely."""
        if self._is_dragging:
            try:
                pyautogui.mouseUp(button="left")
            except Exception as exc:
                logger.error("Stop drag error: %s", exc)
            finally:
                self._is_dragging = False

    def scroll(self, delta: int) -> None:
        """Scroll vertically on Windows (positive = up, negative = down)."""
        if not self._config.mouse_control_enabled or delta == 0:
            return
        try:
            pyautogui.scroll(int(delta))
        except pyautogui.FailSafeException:
            logger.warning("PyAutoGUI fail-safe prevented scroll.")
        except Exception as exc:
            logger.error("Scroll error: %s", exc)

    def release_all(self) -> None:
        """Ensure no mouse buttons remain held down when stopping or exiting."""
        self.stop_drag()
        self.reset_smoothing()
