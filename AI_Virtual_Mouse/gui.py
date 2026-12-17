"""Modern CustomTkinter desktop interface for AI-Based Virtual Mouse."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageDraw

from config import ICONS_DIR, IMAGES_DIR, THEME, WINDOWS_VK_MAP, AppConfig
from gesture_recognition import GestureDecision, GestureRecognizer, GestureType
from hand_tracking import (
    COLOR_AMBER,
    COLOR_CYAN,
    COLOR_GREEN,
    COLOR_PURPLE,
    COLOR_WHITE,
    HandTracker,
    HandTrackingResult,
    WebcamManager,
    probe_available_cameras,
)
from mouse_controller import GlobalKeyMonitor, MouseController

logger = logging.getLogger(__name__)


GESTURE_META: Dict[GestureType, Tuple[str, str, str]] = {
    GestureType.MOVING_CURSOR: ("Moving Cursor", THEME.cyan_glow, "Index finger steers cursor"),
    GestureType.LEFT_CLICK: ("Left Click", THEME.success, "LEFT CLICK DETECTED"),
    GestureType.RIGHT_CLICK: ("Right Click", THEME.warning, "RIGHT CLICK DETECTED"),
    GestureType.DOUBLE_CLICK: ("Double Click", THEME.purple_glow, "DOUBLE CLICK DETECTED"),
    GestureType.DRAG_MODE: ("Drag Mode", THEME.purple_primary, "DRAG MODE ON"),
    GestureType.SCROLLING: ("Scrolling", THEME.cyan_primary, "SCROLLING ACTIVE"),
    GestureType.NO_HAND: ("No Hand Detected", THEME.danger, "NO HAND DETECTED"),
}


@dataclass
class RuntimeSnapshot:
    """Thread-safe snapshot shared between worker thread and GUI thread."""

    camera_running: bool = False
    camera_status: str = "Disconnected"
    camera_error: str = ""
    hand_detected: bool = False
    handedness: str = "--"
    gesture: GestureType = GestureType.NO_HAND
    banner_text: str = "CAMERA STOPPED"
    fps: float = 0.0
    drag_mode: bool = False
    scroll_mode: bool = False
    fingers_up: Dict[str, bool] = field(
        default_factory=lambda: {
            "thumb": False,
            "index": False,
            "middle": False,
            "ring": False,
            "little": False,
        }
    )
    frame_rgb: Optional[Image.Image] = None
    frame_id: int = 0


class VirtualMouseApp(ctk.CTk):
    """Main desktop application window for AI-Based Virtual Mouse."""

    PREVIEW_W = 640
    PREVIEW_H = 440

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.config_data = config or AppConfig.load()
        self.mouse = MouseController(self.config_data)
        self.recognizer = GestureRecognizer(self.config_data)
        self.key_monitor = GlobalKeyMonitor()

        self._webcam: Optional[WebcamManager] = None
        self._tracker: Optional[HandTracker] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._snapshot = RuntimeSnapshot()
        self._last_rendered_frame_id: int = -1
        self._closing: bool = False

        self._active_tab: str = "dashboard"
        self._pulse_phase: int = 0
        self._available_cameras: List[int] = [self.config_data.camera.camera_index]

        # Image references kept alive for Tkinter
        self._logo_ctk_image: Optional[ctk.CTkImage] = None
        self._preview_ctk_image: Optional[ctk.CTkImage] = None
        self._placeholder_ctk_image: Optional[ctk.CTkImage] = None
        self._guide_images: List[ctk.CTkImage] = []

        # Dynamic widget maps
        self._nav_buttons: Dict[str, ctk.CTkButton] = {}
        self._gesture_rows: Dict[GestureType, Tuple[ctk.CTkFrame, ctk.CTkLabel, ctk.CTkLabel]] = {}
        self._finger_pills: Dict[str, ctk.CTkLabel] = {}
        self._tab_frames: Dict[str, ctk.CTkFrame] = {}

        self._configure_window()
        self._build_layout()
        self._select_tab("dashboard")
        self._schedule_ui_refresh()

    def _configure_window(self) -> None:
        self.title("AI-Based Virtual Mouse — Hand Gesture Control")
        self.geometry("1260x800")
        self.minsize(1100, 720)
        self.configure(fg_color=THEME.bg_root)

        ico_path = ICONS_DIR / "app_logo.ico"
        if ico_path.exists():
            try:
                self.iconbitmap(str(ico_path))
            except Exception:
                pass

        self.protocol("WM_DELETE_WINDOW", self.on_exit)

    # ------------------------------------------------------------------
    # Layout Construction
    # ------------------------------------------------------------------
    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_sidebar()

        self._main_container = ctk.CTkFrame(self, fg_color=THEME.bg_root, corner_radius=0)
        self._main_container.grid(row=0, column=1, sticky="nsew", padx=(0, 14), pady=14)
        self._main_container.grid_columnconfigure(0, weight=1)
        self._main_container.grid_rowconfigure(1, weight=1)

        self._build_top_header()

        self._content_holder = ctk.CTkFrame(self._main_container, fg_color="transparent")
        self._content_holder.grid(row=1, column=0, sticky="nsew", pady=(12, 0))
        self._content_holder.grid_columnconfigure(0, weight=1)
        self._content_holder.grid_rowconfigure(0, weight=1)

        self._build_dashboard_tab()
        self._build_settings_tab()
        self._build_how_to_use_tab()

    def _build_sidebar(self) -> None:
        sidebar = ctk.CTkFrame(
            self,
            width=238,
            fg_color=THEME.bg_sidebar,
            corner_radius=0,
            border_width=1,
            border_color=THEME.border,
        )
        sidebar.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        sidebar.grid_propagate(False)
        sidebar.grid_rowconfigure(6, weight=1)

        # Brand Header
        brand = ctk.CTkFrame(sidebar, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="ew", padx=16, pady=(20, 18))

        logo_path = ICONS_DIR / "app_logo.png"
        if logo_path.exists():
            pil_logo = Image.open(logo_path)
            self._logo_ctk_image = ctk.CTkImage(light_image=pil_logo, dark_image=pil_logo, size=(48, 48))
            ctk.CTkLabel(brand, text="", image=self._logo_ctk_image).pack(side="left", padx=(0, 10))

        title_col = ctk.CTkFrame(brand, fg_color="transparent")
        title_col.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(
            title_col,
            text="AI VIRTUAL",
            font=ctk.CTkFont(family="Segoe UI", size=15, weight="bold"),
            text_color=THEME.text_primary,
            anchor="w",
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_col,
            text="MOUSE  v1.0",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=THEME.cyan_glow,
            anchor="w",
        ).pack(anchor="w")

        # Navigation Section
        ctk.CTkLabel(
            sidebar,
            text="NAVIGATION",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            text_color=THEME.text_muted,
        ).grid(row=1, column=0, sticky="w", padx=20, pady=(4, 8))

        nav_items = [
            ("dashboard", "  Dashboard"),
            ("settings", "  Settings"),
            ("guide", "  How to Use"),
        ]
        for idx, (key, label) in enumerate(nav_items, start=2):
            btn = ctk.CTkButton(
                sidebar,
                text=label,
                height=42,
                corner_radius=12,
                anchor="w",
                font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
                fg_color="transparent",
                hover_color=THEME.bg_card_elevated,
                text_color=THEME.text_secondary,
                command=lambda k=key: self._select_tab(k),
            )
            btn.grid(row=idx, column=0, sticky="ew", padx=14, pady=4)
            self._nav_buttons[key] = btn

        # Live System Summary Card
        summary = ctk.CTkFrame(
            sidebar,
            fg_color=THEME.bg_card,
            corner_radius=16,
            border_width=1,
            border_color=THEME.border,
        )
        summary.grid(row=5, column=0, sticky="ew", padx=14, pady=(24, 12))

        ctk.CTkLabel(
            summary,
            text="ACTIVE MODES",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            text_color=THEME.text_muted,
        ).pack(anchor="w", padx=14, pady=(12, 8))

        self._sidebar_mouse_badge = ctk.CTkLabel(
            summary,
            text="Mouse Control: OFF",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=THEME.text_secondary,
        )
        self._sidebar_mouse_badge.pack(anchor="w", padx=14, pady=3)

        self._sidebar_drag_badge = ctk.CTkLabel(
            summary,
            text="DRAG MODE OFF",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=THEME.text_secondary,
        )
        self._sidebar_drag_badge.pack(anchor="w", padx=14, pady=3)

        self._sidebar_scroll_badge = ctk.CTkLabel(
            summary,
            text="SCROLL MODE OFF",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=THEME.text_secondary,
        )
        self._sidebar_scroll_badge.pack(anchor="w", padx=14, pady=(3, 12))

        # Exit Button
        ctk.CTkButton(
            sidebar,
            text="Exit Application",
            height=42,
            corner_radius=12,
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            fg_color="#2A1219",
            hover_color=THEME.danger_hover,
            border_width=1,
            border_color=THEME.danger,
            text_color="#FCA5A5",
            command=self.on_exit,
        ).grid(row=7, column=0, sticky="ew", padx=14, pady=(8, 18))

    def _build_top_header(self) -> None:
        header = ctk.CTkFrame(
            self._main_container,
            fg_color=THEME.bg_card,
            corner_radius=16,
            border_width=1,
            border_color=THEME.border,
            height=74,
        )
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(0, weight=1)

        title_box = ctk.CTkFrame(header, fg_color="transparent")
        title_box.grid(row=0, column=0, sticky="w", padx=18, pady=12)
        ctk.CTkLabel(
            title_box,
            text=self.config_data.app_name,
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            text_color=THEME.text_primary,
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_box,
            text=self.config_data.app_subtitle,
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=THEME.text_secondary,
        ).pack(anchor="w")

        pills = ctk.CTkFrame(header, fg_color="transparent")
        pills.grid(row=0, column=1, sticky="e", padx=18, pady=12)

        self._cam_status_pill = ctk.CTkLabel(
            pills,
            text="● Camera: Disconnected",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            fg_color=THEME.bg_card_elevated,
            text_color=THEME.text_secondary,
            corner_radius=10,
            padx=12,
            pady=6,
        )
        self._cam_status_pill.pack(side="left", padx=5)

        self._hand_status_pill = ctk.CTkLabel(
            pills,
            text="● Hand: Not Detected",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            fg_color=THEME.bg_card_elevated,
            text_color=THEME.text_secondary,
            corner_radius=10,
            padx=12,
            pady=6,
        )
        self._hand_status_pill.pack(side="left", padx=5)

        self._fps_pill = ctk.CTkLabel(
            pills,
            text="FPS: 0.0",
            font=ctk.CTkFont(family="Consolas", size=13, weight="bold"),
            fg_color="#142334",
            text_color=THEME.cyan_glow,
            corner_radius=10,
            padx=12,
            pady=6,
        )
        self._fps_pill.pack(side="left", padx=(5, 0))

    # ------------------------------------------------------------------
    # Dashboard Tab
    # ------------------------------------------------------------------
    def _build_dashboard_tab(self) -> None:
        dash = ctk.CTkFrame(self._content_holder, fg_color="transparent")
        dash.grid(row=0, column=0, sticky="nsew")
        dash.grid_columnconfigure(0, weight=3)
        dash.grid_columnconfigure(1, weight=2)
        dash.grid_rowconfigure(0, weight=1)
        self._tab_frames["dashboard"] = dash

        # Left Column: Webcam Preview + Action Banner + Finger States
        left_card = ctk.CTkFrame(
            dash,
            fg_color=THEME.bg_card,
            corner_radius=18,
            border_width=1,
            border_color=THEME.border,
        )
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left_card.grid_rowconfigure(1, weight=1)
        left_card.grid_columnconfigure(0, weight=1)

        preview_header = ctk.CTkFrame(left_card, fg_color="transparent")
        preview_header.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 6))
        ctk.CTkLabel(
            preview_header,
            text="LIVE WEBCAM & AI LANDMARK FEED",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=THEME.cyan_glow,
        ).pack(side="left")
        self._gesture_indicator_dot = ctk.CTkLabel(
            preview_header,
            text="● STANDBY",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=THEME.text_muted,
        )
        self._gesture_indicator_dot.pack(side="right")

        # Video frame container
        video_box = ctk.CTkFrame(
            left_card,
            fg_color="#07080D",
            corner_radius=14,
            border_width=1,
            border_color=THEME.border,
        )
        video_box.grid(row=1, column=0, sticky="nsew", padx=16, pady=6)
        video_box.grid_rowconfigure(0, weight=1)
        video_box.grid_columnconfigure(0, weight=1)

        self._placeholder_ctk_image = self._create_placeholder_image()
        self._video_label = ctk.CTkLabel(
            video_box,
            text="",
            image=self._placeholder_ctk_image,
        )
        self._video_label.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        # Prominent Action Banner (e.g., LEFT CLICK DETECTED, RIGHT CLICK DETECTED)
        self._action_banner = ctk.CTkLabel(
            left_card,
            text="CURRENT GESTURE: CAMERA STOPPED",
            height=42,
            corner_radius=12,
            fg_color=THEME.bg_card_elevated,
            font=ctk.CTkFont(family="Segoe UI", size=15, weight="bold"),
            text_color=THEME.text_secondary,
        )
        self._action_banner.grid(row=2, column=0, sticky="ew", padx=16, pady=(6, 8))

        # 5-Finger Tracking Pills
        finger_bar = ctk.CTkFrame(left_card, fg_color="transparent")
        finger_bar.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 14))
        for i, (key, label) in enumerate(
            [
                ("thumb", "Thumb"),
                ("index", "Index"),
                ("middle", "Middle"),
                ("ring", "Ring"),
                ("little", "Little"),
            ]
        ):
            finger_bar.grid_columnconfigure(i, weight=1)
            pill = ctk.CTkLabel(
                finger_bar,
                text=f"{label}: --",
                height=30,
                corner_radius=8,
                fg_color=THEME.bg_card_elevated,
                text_color=THEME.text_muted,
                font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            )
            pill.grid(row=0, column=i, sticky="ew", padx=4)
            self._finger_pills[key] = pill

        # Right Column: Controls Card + Gesture Status Panel
        right_col = ctk.CTkFrame(dash, fg_color="transparent")
        right_col.grid(row=0, column=1, sticky="nsew")
        right_col.grid_columnconfigure(0, weight=1)
        right_col.grid_rowconfigure(1, weight=1)

        self._build_controls_card(right_col)
        self._build_gesture_status_panel(right_col)

    def _build_controls_card(self, parent: ctk.CTkFrame) -> None:
        ctrl = ctk.CTkFrame(
            parent,
            fg_color=THEME.bg_card,
            corner_radius=18,
            border_width=1,
            border_color=THEME.border,
        )
        ctrl.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        ctrl.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(
            ctrl,
            text="CAMERA & CURSOR CONTROLS",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=THEME.purple_glow,
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=16, pady=(14, 10))

        # Start / Stop Camera buttons
        self._start_btn = ctk.CTkButton(
            ctrl,
            text="▶  Start Camera",
            height=40,
            corner_radius=12,
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            fg_color=THEME.purple_primary,
            hover_color=THEME.purple_hover,
            command=self.start_camera,
        )
        self._start_btn.grid(row=1, column=0, sticky="ew", padx=(16, 6), pady=4)

        self._stop_btn = ctk.CTkButton(
            ctrl,
            text="■  Stop Camera",
            height=40,
            corner_radius=12,
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            fg_color=THEME.bg_card_elevated,
            hover_color=THEME.danger_hover,
            border_width=1,
            border_color=THEME.border,
            state="disabled",
            command=self.stop_camera,
        )
        self._stop_btn.grid(row=1, column=1, sticky="ew", padx=(6, 16), pady=4)

        # Mouse Control ON/OFF Switch
        self._mouse_var = ctk.BooleanVar(value=self.config_data.mouse_control_enabled)
        self._mouse_switch = ctk.CTkSwitch(
            ctrl,
            text="Mouse Control (ON / OFF)",
            variable=self._mouse_var,
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            progress_color=THEME.cyan_primary,
            button_color=THEME.text_primary,
            command=self._on_toggle_mouse_control,
        )
        self._mouse_switch.grid(row=2, column=0, columnspan=2, sticky="w", padx=16, pady=(12, 6))

        # Drag Mode & Scroll Mode quick switches
        mode_row = ctk.CTkFrame(ctrl, fg_color="transparent")
        mode_row.grid(row=3, column=0, columnspan=2, sticky="ew", padx=16, pady=(2, 8))
        mode_row.grid_columnconfigure((0, 1), weight=1)

        self._drag_var = ctk.BooleanVar(value=self.config_data.drag_mode_active)
        self._drag_switch = ctk.CTkSwitch(
            mode_row,
            text=f"Drag [{self.config_data.drag_toggle_key}]",
            variable=self._drag_var,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            progress_color=THEME.purple_primary,
            command=self._on_toggle_drag_mode,
        )
        self._drag_switch.grid(row=0, column=0, sticky="w")

        self._scroll_var = ctk.BooleanVar(value=self.config_data.scroll_mode_active)
        self._scroll_switch = ctk.CTkSwitch(
            mode_row,
            text=f"Scroll [{self.config_data.scroll_toggle_key}]",
            variable=self._scroll_var,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            progress_color=THEME.cyan_primary,
            command=self._on_toggle_scroll_mode,
        )
        self._scroll_switch.grid(row=0, column=1, sticky="w")

        # Cursor Sensitivity Slider
        sens_hdr = ctk.CTkFrame(ctrl, fg_color="transparent")
        sens_hdr.grid(row=4, column=0, columnspan=2, sticky="ew", padx=16, pady=(6, 0))
        ctk.CTkLabel(
            sens_hdr,
            text="Cursor Sensitivity",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=THEME.text_secondary,
        ).pack(side="left")
        self._dash_sens_val = ctk.CTkLabel(
            sens_hdr,
            text=f"{self.config_data.cursor.sensitivity:.2f}x",
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            text_color=THEME.cyan_glow,
        )
        self._dash_sens_val.pack(side="right")

        self._dash_sens_slider = ctk.CTkSlider(
            ctrl,
            from_=0.4,
            to=2.5,
            number_of_steps=42,
            progress_color=THEME.cyan_primary,
            button_color=THEME.cyan_glow,
            command=self._on_dash_sensitivity_change,
        )
        self._dash_sens_slider.set(self.config_data.cursor.sensitivity)
        self._dash_sens_slider.grid(row=5, column=0, columnspan=2, sticky="ew", padx=16, pady=(2, 8))

        # Scroll Speed Slider
        scr_hdr = ctk.CTkFrame(ctrl, fg_color="transparent")
        scr_hdr.grid(row=6, column=0, columnspan=2, sticky="ew", padx=16, pady=(2, 0))
        ctk.CTkLabel(
            scr_hdr,
            text="Scroll Speed",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=THEME.text_secondary,
        ).pack(side="left")
        self._dash_scroll_val = ctk.CTkLabel(
            scr_hdr,
            text=f"{self.config_data.gesture.scroll_sensitivity:.2f}x",
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            text_color=THEME.purple_glow,
        )
        self._dash_scroll_val.pack(side="right")

        self._dash_scroll_slider = ctk.CTkSlider(
            ctrl,
            from_=0.4,
            to=3.0,
            number_of_steps=52,
            progress_color=THEME.purple_primary,
            button_color=THEME.purple_glow,
            command=self._on_dash_scroll_change,
        )
        self._dash_scroll_slider.set(self.config_data.gesture.scroll_sensitivity)
        self._dash_scroll_slider.grid(row=7, column=0, columnspan=2, sticky="ew", padx=16, pady=(2, 16))

    def _build_gesture_status_panel(self, parent: ctk.CTkFrame) -> None:
        panel = ctk.CTkFrame(
            parent,
            fg_color=THEME.bg_card,
            corner_radius=18,
            border_width=1,
            border_color=THEME.border,
        )
        panel.grid(row=1, column=0, sticky="nsew")
        panel.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            panel,
            text="GESTURE STATUS PANEL",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=THEME.cyan_glow,
        ).grid(row=0, column=0, sticky="w", padx=16, pady=(14, 8))

        ordered_gestures = [
            GestureType.MOVING_CURSOR,
            GestureType.LEFT_CLICK,
            GestureType.RIGHT_CLICK,
            GestureType.DOUBLE_CLICK,
            GestureType.DRAG_MODE,
            GestureType.SCROLLING,
            GestureType.NO_HAND,
        ]
        for idx, g_type in enumerate(ordered_gestures, start=1):
            label, accent, desc = GESTURE_META[g_type]
            row = ctk.CTkFrame(
                panel,
                fg_color=THEME.bg_card_elevated,
                corner_radius=10,
                border_width=1,
                border_color=THEME.border,
                height=36,
            )
            row.grid(row=idx, column=0, sticky="ew", padx=14, pady=3)
            row.grid_columnconfigure(1, weight=1)

            dot = ctk.CTkLabel(
                row,
                text="●",
                font=ctk.CTkFont(size=14),
                text_color=THEME.text_muted,
                width=22,
            )
            dot.grid(row=0, column=0, padx=(10, 4), pady=5)

            name_lbl = ctk.CTkLabel(
                row,
                text=label,
                font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
                text_color=THEME.text_secondary,
                anchor="w",
            )
            name_lbl.grid(row=0, column=1, sticky="w", pady=5)

            hint_lbl = ctk.CTkLabel(
                row,
                text=desc,
                font=ctk.CTkFont(family="Segoe UI", size=10),
                text_color=THEME.text_muted,
                anchor="e",
            )
            hint_lbl.grid(row=0, column=2, sticky="e", padx=(4, 10), pady=5)

            self._gesture_rows[g_type] = (row, dot, name_lbl)

    # ------------------------------------------------------------------
    # Settings Tab
    # ------------------------------------------------------------------
    def _build_settings_tab(self) -> None:
        wrapper = ctk.CTkScrollableFrame(
            self._content_holder,
            fg_color="transparent",
            corner_radius=0,
        )
        wrapper.grid(row=0, column=0, sticky="nsew")
        wrapper.grid_columnconfigure((0, 1), weight=1)
        self._tab_frames["settings"] = wrapper

        # Card 1: Cursor & Movement Area
        c1 = self._make_settings_card(wrapper, "CURSOR & MOVEMENT ZONE", 0, 0)
        self._set_sens_slider, self._set_sens_lbl = self._add_slider_row(
            c1, "Cursor Sensitivity", 0.4, 2.5, self.config_data.cursor.sensitivity, "{:.2f}x",
            self._on_settings_sensitivity_change,
        )
        self._set_smooth_slider, self._set_smooth_lbl = self._add_slider_row(
            c1, "Cursor Smoothing (Lower = Smoother)", 0.10, 0.85, self.config_data.cursor.smoothing, "{:.2f}",
            self._on_settings_smoothing_change,
        )
        self._set_roi_slider, self._set_roi_lbl = self._add_slider_row(
            c1, "Movement Area Margin", 0.05, 0.32, self.config_data.cursor.roi_left, "{:.2f}",
            self._on_settings_roi_change,
        )

        # Card 2: Gesture Thresholds & Timing
        c2 = self._make_settings_card(wrapper, "GESTURE THRESHOLDS & TIMING", 0, 1)
        self._set_left_th_slider, self._set_left_th_lbl = self._add_slider_row(
            c2, "Left-Click Threshold (Index + Middle)", 0.15, 0.55,
            self.config_data.gesture.left_click_threshold, "{:.2f}",
            self._on_settings_left_th_change,
        )
        self._set_right_th_slider, self._set_right_th_lbl = self._add_slider_row(
            c2, "Right-Click Threshold (Index + Thumb)", 0.15, 0.55,
            self.config_data.gesture.right_click_threshold, "{:.2f}",
            self._on_settings_right_th_change,
        )
        self._set_scroll_slider, self._set_scroll_lbl = self._add_slider_row(
            c2, "Scroll Sensitivity", 0.40, 3.00,
            self.config_data.gesture.scroll_sensitivity, "{:.2f}x",
            self._on_settings_scroll_change,
        )
        self._set_dbl_slider, self._set_dbl_lbl = self._add_slider_row(
            c2, "Double-Click Window (sec)", 0.25, 1.00,
            self.config_data.gesture.double_click_max_interval, "{:.2f}s",
            self._on_settings_double_window_change,
        )

        # Card 3: Camera & Hotkey Selection
        c3 = self._make_settings_card(wrapper, "CAMERA & HOTKEYS", 1, 0)
        cam_row = ctk.CTkFrame(c3, fg_color="transparent")
        cam_row.pack(fill="x", padx=16, pady=(6, 10))
        ctk.CTkLabel(
            cam_row,
            text="Camera Device",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=THEME.text_secondary,
        ).pack(anchor="w", pady=(0, 4))

        cam_controls = ctk.CTkFrame(cam_row, fg_color="transparent")
        cam_controls.pack(fill="x")
        self._camera_var = ctk.StringVar(value=f"Camera {self.config_data.camera.camera_index}")
        self._camera_menu = ctk.CTkOptionMenu(
            cam_controls,
            values=[f"Camera {i}" for i in self._available_cameras],
            variable=self._camera_var,
            fg_color=THEME.bg_input,
            button_color=THEME.purple_primary,
            command=self._on_camera_selected,
        )
        self._camera_menu.pack(side="left", fill="x", expand=True, padx=(0, 8))

        ctk.CTkButton(
            cam_controls,
            text="Scan",
            width=80,
            fg_color=THEME.bg_input,
            hover_color=THEME.cyan_hover,
            command=self._scan_cameras,
        ).pack(side="right")

        key_choices = list(WINDOWS_VK_MAP.keys())
        self._drag_key_var = ctk.StringVar(value=self.config_data.drag_toggle_key)
        self._add_dropdown_row(c3, "Drag Mode Toggle Key", key_choices, self._drag_key_var, self._on_drag_key_change)

        self._scroll_key_var = ctk.StringVar(value=self.config_data.scroll_toggle_key)
        self._add_dropdown_row(c3, "Scroll Mode Toggle Key", key_choices, self._scroll_key_var, self._on_scroll_key_change)

        # Card 4: Enable / Disable Individual Gestures
        c4 = self._make_settings_card(wrapper, "ENABLE / DISABLE GESTURES", 1, 1)
        self._gesture_toggle_vars: Dict[str, ctk.BooleanVar] = {}
        toggle_specs = [
            ("enable_cursor_move", "Cursor Movement (Index Finger)"),
            ("enable_left_click", "Left Click (Index + Middle)"),
            ("enable_right_click", "Right Click (Index + Thumb)"),
            ("enable_double_click", "Double Click (2x Left Click)"),
            ("enable_drag_drop", "Drag and Drop (Keyboard Toggle)"),
            ("enable_scroll", "Scroll Control (Scroll Mode)"),
        ]
        for attr, text in toggle_specs:
            var = ctk.BooleanVar(value=getattr(self.config_data.gesture, attr))
            self._gesture_toggle_vars[attr] = var
            sw = ctk.CTkSwitch(
                c4,
                text=text,
                variable=var,
                progress_color=THEME.purple_primary,
                font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
                command=lambda a=attr, v=var: setattr(self.config_data.gesture, a, bool(v.get())),
            )
            sw.pack(anchor="w", padx=16, pady=6)

        # Action Bar
        actions = ctk.CTkFrame(wrapper, fg_color="transparent")
        actions.grid(row=2, column=0, columnspan=2, sticky="ew", padx=8, pady=(8, 16))
        ctk.CTkButton(
            actions,
            text="Save Settings",
            height=40,
            width=160,
            corner_radius=12,
            fg_color=THEME.cyan_primary,
            hover_color=THEME.cyan_hover,
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            command=self._save_settings,
        ).pack(side="left", padx=(0, 10))

        ctk.CTkButton(
            actions,
            text="Reset to Defaults",
            height=40,
            width=160,
            corner_radius=12,
            fg_color=THEME.bg_card_elevated,
            hover_color=THEME.purple_hover,
            border_width=1,
            border_color=THEME.border,
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            command=self._reset_settings,
        ).pack(side="left")

        self._settings_feedback = ctk.CTkLabel(
            actions,
            text="",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=THEME.success,
        )
        self._settings_feedback.pack(side="left", padx=16)

    def _make_settings_card(self, parent: ctk.CTkFrame, title: str, row: int, col: int) -> ctk.CTkFrame:
        card = ctk.CTkFrame(
            parent,
            fg_color=THEME.bg_card,
            corner_radius=16,
            border_width=1,
            border_color=THEME.border,
        )
        card.grid(row=row, column=col, sticky="nsew", padx=8, pady=8)
        ctk.CTkLabel(
            card,
            text=title,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=THEME.cyan_glow,
        ).pack(anchor="w", padx=16, pady=(14, 10))
        return card

    def _add_slider_row(
        self,
        parent: ctk.CTkFrame,
        label: str,
        min_v: float,
        max_v: float,
        initial: float,
        fmt: str,
        callback,
    ) -> Tuple[ctk.CTkSlider, ctk.CTkLabel]:
        hdr = ctk.CTkFrame(parent, fg_color="transparent")
        hdr.pack(fill="x", padx=16, pady=(4, 0))
        ctk.CTkLabel(
            hdr,
            text=label,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=THEME.text_secondary,
        ).pack(side="left")
        val_lbl = ctk.CTkLabel(
            hdr,
            text=fmt.format(initial),
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            text_color=THEME.cyan_glow,
        )
        val_lbl.pack(side="right")

        slider = ctk.CTkSlider(
            parent,
            from_=min_v,
            to=max_v,
            progress_color=THEME.purple_primary,
            button_color=THEME.cyan_glow,
            command=callback,
        )
        slider.set(initial)
        slider.pack(fill="x", padx=16, pady=(2, 10))
        return slider, val_lbl

    def _add_dropdown_row(
        self,
        parent: ctk.CTkFrame,
        label: str,
        values: List[str],
        variable: ctk.StringVar,
        callback,
    ) -> None:
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.pack(fill="x", padx=16, pady=(4, 10))
        ctk.CTkLabel(
            box,
            text=label,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=THEME.text_secondary,
        ).pack(anchor="w", pady=(0, 4))
        ctk.CTkOptionMenu(
            box,
            values=values,
            variable=variable,
            fg_color=THEME.bg_input,
            button_color=THEME.purple_primary,
            command=callback,
        ).pack(fill="x")

    # ------------------------------------------------------------------
    # How To Use Tab
    # ------------------------------------------------------------------
    def _build_how_to_use_tab(self) -> None:
        guide = ctk.CTkScrollableFrame(self._content_holder, fg_color="transparent", corner_radius=0)
        guide.grid(row=0, column=0, sticky="nsew")
        guide.grid_columnconfigure((0, 1), weight=1)
        self._tab_frames["guide"] = guide

        cards = [
            (
                "gesture_move.png",
                "1. Cursor Movement — Index Finger",
                "Raise your index finger inside the cyan Active Cursor Zone box. "
                "Move smoothly to guide the Windows cursor across your screen.",
            ),
            (
                "gesture_left_click.png",
                "2. Left Click — Index + Middle",
                "Bring your Index fingertip and Middle fingertip close together until "
                "LEFT CLICK DETECTED appears. Separate fingers before clicking again.",
            ),
            (
                "gesture_right_click.png",
                "3. Right Click — Index + Thumb",
                "Pinch your Index fingertip and Thumb tip together to trigger a right click. "
                "RIGHT CLICK DETECTED confirms the gesture.",
            ),
            (
                "gesture_double_click.png",
                "4. Double Click — Two Quick Pinches",
                "Perform two consecutive Index + Middle left-click pinches within the "
                "configured timing window to execute a Windows double click.",
            ),
            (
                "gesture_drag.png",
                "5. Drag & Drop — Keyboard Toggle",
                f"Press [{self.config_data.drag_toggle_key}] (works globally in any app) or use the Drag switch. "
                "Move with your index finger while holding left click; press again to drop.",
            ),
            (
                "gesture_scroll.png",
                "6. Scroll Control — Scroll Mode",
                f"Press [{self.config_data.scroll_toggle_key}] or toggle Scroll Mode. Bring Index + Middle together "
                "and move up or down to scroll safely without triggering left clicks.",
            ),
        ]

        for idx, (img_name, title, body) in enumerate(cards):
            r, c = divmod(idx, 2)
            card = ctk.CTkFrame(
                guide,
                fg_color=THEME.bg_card,
                corner_radius=16,
                border_width=1,
                border_color=THEME.border,
            )
            card.grid(row=r, column=c, sticky="nsew", padx=8, pady=8)

            img_path = IMAGES_DIR / img_name
            if img_path.exists():
                pil_im = Image.open(img_path)
                ctk_im = ctk.CTkImage(light_image=pil_im, dark_image=pil_im, size=(300, 178))
                self._guide_images.append(ctk_im)
                ctk.CTkLabel(card, text="", image=ctk_im).pack(padx=14, pady=(14, 8))

            ctk.CTkLabel(
                card,
                text=title,
                font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
                text_color=THEME.text_primary,
                anchor="w",
            ).pack(fill="x", padx=16, pady=(2, 4))

            ctk.CTkLabel(
                card,
                text=body,
                font=ctk.CTkFont(family="Segoe UI", size=12),
                text_color=THEME.text_secondary,
                wraplength=360,
                justify="left",
                anchor="w",
            ).pack(fill="x", padx=16, pady=(0, 14))

    # ------------------------------------------------------------------
    # Tab Switching & Camera Lifecycle
    # ------------------------------------------------------------------
    def _select_tab(self, tab_key: str) -> None:
        self._active_tab = tab_key
        for key, frame in self._tab_frames.items():
            if key == tab_key:
                frame.tkraise()
        for key, btn in self._nav_buttons.items():
            if key == tab_key:
                btn.configure(fg_color=THEME.purple_primary, text_color=THEME.text_primary)
            else:
                btn.configure(fg_color="transparent", text_color=THEME.text_secondary)

    def start_camera(self) -> None:
        """Start webcam and background hand/gesture processing thread safely."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return

        self._stop_event.clear()
        self.recognizer.reset()
        self.key_monitor.reset()
        self.mouse.reset_smoothing()

        self._start_btn.configure(state="disabled")
        self._stop_btn.configure(state="normal")

        with self._state_lock:
            self._snapshot.camera_running = True
            self._snapshot.camera_status = "Connecting..."
            self._snapshot.camera_error = ""
            self._snapshot.banner_text = "INITIALIZING CAMERA & AI MODEL..."

        self._worker_thread = threading.Thread(
            target=self._camera_worker_loop,
            name="VirtualMouseWorker",
            daemon=True,
        )
        self._worker_thread.start()

    def stop_camera(self) -> None:
        """Stop background thread and safely release camera and mouse resources."""
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.5)
        self._worker_thread = None

        self._disengage_drag_mode()
        self.mouse.release_all()

        if self._webcam is not None:
            self._webcam.release()
            self._webcam = None
        if self._tracker is not None:
            self._tracker.close()
            self._tracker = None

        with self._state_lock:
            self._snapshot = RuntimeSnapshot(
                camera_running=False,
                camera_status="Disconnected",
                banner_text="CAMERA STOPPED",
                frame_id=self._snapshot.frame_id + 1,
            )

        if not self._closing:
            self._start_btn.configure(state="normal")
            self._stop_btn.configure(state="disabled")
            self._video_label.configure(image=self._placeholder_ctk_image)

    def _camera_worker_loop(self) -> None:
        """Background thread: capture frames, detect landmarks, recognize gestures, control mouse."""
        try:
            webcam = WebcamManager(self.config_data.camera)
            if not webcam.open():
                err = webcam.last_error or "Could not access webcam."
                with self._state_lock:
                    self._snapshot.camera_running = False
                    self._snapshot.camera_status = "Error"
                    self._snapshot.camera_error = err
                    self._snapshot.banner_text = err
                return
            self._webcam = webcam

            tracker = HandTracker(self.config_data.camera)
            self._tracker = tracker
        except Exception as exc:
            with self._state_lock:
                self._snapshot.camera_running = False
                self._snapshot.camera_status = "Error"
                self._snapshot.camera_error = str(exc)
                self._snapshot.banner_text = f"Init Error: {exc}"
            return

        fps_smooth = 0.0
        prev_time = time.monotonic()

        try:
            while not self._stop_event.is_set():
                ok, frame = webcam.read_frame()
                if not ok or frame is None:
                    err = webcam.last_error or "Webcam disconnected."
                    with self._state_lock:
                        self._snapshot.camera_status = "Disconnected"
                        self._snapshot.camera_error = err
                        self._snapshot.banner_text = err
                    break

                # Poll global hotkeys for Drag Mode and Scroll Mode
                if self.config_data.gesture.enable_drag_drop:
                    if self.key_monitor.poll_pressed(self.config_data.drag_toggle_key):
                        self._toggle_drag_from_worker()

                if self.config_data.gesture.enable_scroll:
                    if self.key_monitor.poll_pressed(self.config_data.scroll_toggle_key):
                        self._toggle_scroll_from_worker()

                tracking: HandTrackingResult = tracker.process_frame(frame)
                decision: GestureDecision = self.recognizer.evaluate(tracking)

                # Execute real Windows mouse actions
                self._execute_mouse_decision(tracking, decision)

                # Choose overlay colors
                banner_bgr = self._banner_color_bgr(decision.gesture)
                annotated = tracker.draw_overlay(
                    frame,
                    tracking,
                    self.config_data.cursor,
                    gesture_label=decision.gesture.value.upper(),
                    banner_text=decision.banner_text,
                    banner_color=banner_bgr,
                    active_pair=decision.active_pair,
                )

                now = time.monotonic()
                dt = max(1e-4, now - prev_time)
                prev_time = now
                inst_fps = 1.0 / dt
                fps_smooth = inst_fps if fps_smooth == 0.0 else (0.82 * fps_smooth + 0.18 * inst_fps)

                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)

                with self._state_lock:
                    self._snapshot.camera_running = True
                    self._snapshot.camera_status = "Connected"
                    self._snapshot.camera_error = ""
                    self._snapshot.hand_detected = tracking.hand_detected
                    self._snapshot.handedness = tracking.handedness
                    self._snapshot.gesture = decision.gesture
                    self._snapshot.banner_text = decision.banner_text or decision.gesture.value.upper()
                    self._snapshot.fps = fps_smooth
                    self._snapshot.drag_mode = self.config_data.drag_mode_active
                    self._snapshot.scroll_mode = self.config_data.scroll_mode_active
                    self._snapshot.fingers_up = dict(tracking.fingers_up)
                    self._snapshot.frame_rgb = pil_img
                    self._snapshot.frame_id += 1
        finally:
            self.mouse.release_all()
            webcam.release()
            tracker.close()

    def _execute_mouse_decision(self, tracking: HandTrackingResult, decision: GestureDecision) -> None:
        if not self.config_data.mouse_control_enabled:
            if self.mouse.is_dragging:
                self.mouse.stop_drag()
            return

        if self.config_data.drag_mode_active and self.config_data.gesture.enable_drag_drop:
            self.mouse.start_drag()
        elif self.mouse.is_dragging:
            self.mouse.stop_drag()

        if not tracking.hand_detected:
            self.mouse.reset_smoothing()
            return

        if decision.move_cursor and decision.cursor_norm is not None:
            self.mouse.move_cursor(decision.cursor_norm[0], decision.cursor_norm[1])

        if decision.action == "left_click":
            self.mouse.left_click()
        elif decision.action == "right_click":
            self.mouse.right_click()
        elif decision.action == "double_click":
            self.mouse.double_click(reuse_anchor=True)
        elif decision.action == "scroll" and decision.scroll_delta != 0:
            self.mouse.scroll(decision.scroll_delta)

    @staticmethod
    def _banner_color_bgr(gesture: GestureType) -> Tuple[int, int, int]:
        return {
            GestureType.LEFT_CLICK: COLOR_GREEN,
            GestureType.RIGHT_CLICK: COLOR_AMBER,
            GestureType.DOUBLE_CLICK: COLOR_PURPLE,
            GestureType.DRAG_MODE: COLOR_PURPLE,
            GestureType.SCROLLING: COLOR_CYAN,
            GestureType.MOVING_CURSOR: COLOR_CYAN,
        }.get(gesture, COLOR_WHITE)

    # ------------------------------------------------------------------
    # UI Refresh Loop (runs on main Tkinter thread)
    # ------------------------------------------------------------------
    def _schedule_ui_refresh(self) -> None:
        if self._closing:
            return
        self._update_ui_from_snapshot()
        self.after(30, self._schedule_ui_refresh)

    def _update_ui_from_snapshot(self) -> None:
        with self._state_lock:
            snap = RuntimeSnapshot(
                camera_running=self._snapshot.camera_running,
                camera_status=self._snapshot.camera_status,
                camera_error=self._snapshot.camera_error,
                hand_detected=self._snapshot.hand_detected,
                handedness=self._snapshot.handedness,
                gesture=self._snapshot.gesture,
                banner_text=self._snapshot.banner_text,
                fps=self._snapshot.fps,
                drag_mode=self._snapshot.drag_mode,
                scroll_mode=self._snapshot.scroll_mode,
                fingers_up=dict(self._snapshot.fingers_up),
                frame_rgb=self._snapshot.frame_rgb,
                frame_id=self._snapshot.frame_id,
            )

        # Recover button state if worker exited due to error
        if not snap.camera_running and (self._worker_thread is None or not self._worker_thread.is_alive()):
            if str(self._start_btn.cget("state")) == "disabled":
                self._start_btn.configure(state="normal")
                self._stop_btn.configure(state="disabled")

        # Update preview image only when a new frame arrives
        if snap.frame_rgb is not None and snap.frame_id != self._last_rendered_frame_id:
            self._last_rendered_frame_id = snap.frame_id
            self._preview_ctk_image = ctk.CTkImage(
                light_image=snap.frame_rgb,
                dark_image=snap.frame_rgb,
                size=(self.PREVIEW_W, self.PREVIEW_H),
            )
            self._video_label.configure(image=self._preview_ctk_image)

        # Sync drag/scroll switch states if toggled via keyboard hotkey
        if self._drag_var.get() != self.config_data.drag_mode_active:
            self._drag_var.set(self.config_data.drag_mode_active)
        if self._scroll_var.get() != self.config_data.scroll_mode_active:
            self._scroll_var.set(self.config_data.scroll_mode_active)

        # Top header status pills
        if snap.camera_status == "Connected":
            self._cam_status_pill.configure(text="● Camera: Connected", text_color=THEME.success)
        elif snap.camera_status == "Error":
            self._cam_status_pill.configure(text="● Camera: Error", text_color=THEME.danger)
        else:
            self._cam_status_pill.configure(text=f"● Camera: {snap.camera_status}", text_color=THEME.text_secondary)

        if snap.hand_detected:
            self._hand_status_pill.configure(
                text=f"● Hand: Detected ({snap.handedness})",
                text_color=THEME.cyan_glow,
            )
        else:
            self._hand_status_pill.configure(text="● Hand: Not Detected", text_color=THEME.text_muted)

        self._fps_pill.configure(text=f"FPS: {snap.fps:4.1f}")

        # Sidebar mode badges
        mouse_on = self.config_data.mouse_control_enabled
        self._sidebar_mouse_badge.configure(
            text=f"Mouse Control: {'ON' if mouse_on else 'OFF'}",
            text_color=THEME.success if mouse_on else THEME.text_secondary,
        )
        drag_on = self.config_data.drag_mode_active
        self._sidebar_drag_badge.configure(
            text="DRAG MODE ON" if drag_on else "DRAG MODE OFF",
            text_color=THEME.purple_glow if drag_on else THEME.text_secondary,
        )
        scroll_on = self.config_data.scroll_mode_active
        self._sidebar_scroll_badge.configure(
            text="SCROLL MODE ON" if scroll_on else "SCROLL MODE OFF",
            text_color=THEME.cyan_glow if scroll_on else THEME.text_secondary,
        )

        # Subtle pulsing indicator
        self._pulse_phase = (self._pulse_phase + 1) % 20
        pulse_char = "●" if self._pulse_phase < 12 else "◉"
        _, active_accent, _ = GESTURE_META.get(snap.gesture, ("Standby", THEME.text_muted, ""))
        if snap.camera_running:
            self._gesture_indicator_dot.configure(
                text=f"{pulse_char} {snap.gesture.value.upper()}",
                text_color=active_accent,
            )
        else:
            self._gesture_indicator_dot.configure(text="● STANDBY", text_color=THEME.text_muted)

        # Banner text
        banner_display = snap.banner_text
        if drag_on and snap.camera_running:
            banner_display = "DRAG MODE ON — MOVE INDEX FINGER"
        elif snap.camera_error:
            banner_display = snap.camera_error
        self._action_banner.configure(
            text=banner_display,
            text_color=active_accent if snap.camera_running else THEME.text_secondary,
        )

        # Finger pills
        for key, pill in self._finger_pills.items():
            is_up = snap.hand_detected and snap.fingers_up.get(key, False)
            short_name = key.capitalize()
            if is_up:
                pill.configure(
                    text=f"{short_name}: UP",
                    fg_color="#162B3A",
                    text_color=THEME.cyan_glow,
                )
            else:
                pill.configure(
                    text=f"{short_name}: --",
                    fg_color=THEME.bg_card_elevated,
                    text_color=THEME.text_muted,
                )

        # Highlight active row in Gesture Status Panel
        for g_type, (row, dot, name_lbl) in self._gesture_rows.items():
            _, accent, _ = GESTURE_META[g_type]
            is_active = snap.camera_running and (
                snap.gesture == g_type or (g_type == GestureType.DRAG_MODE and drag_on)
            )
            if is_active:
                row.configure(border_color=accent, fg_color="#1E2338")
                dot.configure(text_color=accent)
                name_lbl.configure(text_color=THEME.text_primary)
            else:
                row.configure(border_color=THEME.border, fg_color=THEME.bg_card_elevated)
                dot.configure(text_color=THEME.text_muted)
                name_lbl.configure(text_color=THEME.text_secondary)

    # ------------------------------------------------------------------
    # Control & Settings Callbacks
    # ------------------------------------------------------------------
    def _on_toggle_mouse_control(self) -> None:
        enabled = bool(self._mouse_var.get())
        self.config_data.mouse_control_enabled = enabled
        if not enabled:
            self._disengage_drag_mode()
            self.mouse.release_all()

    def _toggle_drag_from_worker(self) -> None:
        new_state = not self.config_data.drag_mode_active
        self.config_data.drag_mode_active = new_state
        if new_state:
            self.config_data.scroll_mode_active = False
        else:
            self.mouse.stop_drag()

    def _toggle_scroll_from_worker(self) -> None:
        new_state = not self.config_data.scroll_mode_active
        self.config_data.scroll_mode_active = new_state
        if new_state:
            self._disengage_drag_mode()

    def _disengage_drag_mode(self) -> None:
        self.config_data.drag_mode_active = False
        self.mouse.stop_drag()

    def _on_toggle_drag_mode(self) -> None:
        new_state = bool(self._drag_var.get())
        self.config_data.drag_mode_active = new_state
        if new_state:
            self.config_data.scroll_mode_active = False
            self._scroll_var.set(False)
            if self.config_data.mouse_control_enabled:
                self.mouse.start_drag()
        else:
            self.mouse.stop_drag()

    def _on_toggle_scroll_mode(self) -> None:
        new_state = bool(self._scroll_var.get())
        self.config_data.scroll_mode_active = new_state
        if new_state:
            self._disengage_drag_mode()
            self._drag_var.set(False)

    def _on_dash_sensitivity_change(self, value: float) -> None:
        v = round(float(value), 2)
        self.config_data.cursor.sensitivity = v
        self._dash_sens_val.configure(text=f"{v:.2f}x")
        self._set_sens_slider.set(v)
        self._set_sens_lbl.configure(text=f"{v:.2f}x")

    def _on_dash_scroll_change(self, value: float) -> None:
        v = round(float(value), 2)
        self.config_data.gesture.scroll_sensitivity = v
        self._dash_scroll_val.configure(text=f"{v:.2f}x")
        self._set_scroll_slider.set(v)
        self._set_scroll_lbl.configure(text=f"{v:.2f}x")

    def _on_settings_sensitivity_change(self, value: float) -> None:
        v = round(float(value), 2)
        self.config_data.cursor.sensitivity = v
        self._set_sens_lbl.configure(text=f"{v:.2f}x")
        self._dash_sens_slider.set(v)
        self._dash_sens_val.configure(text=f"{v:.2f}x")

    def _on_settings_smoothing_change(self, value: float) -> None:
        v = round(float(value), 2)
        self.config_data.cursor.smoothing = v
        self._set_smooth_lbl.configure(text=f"{v:.2f}")

    def _on_settings_roi_change(self, value: float) -> None:
        v = round(float(value), 2)
        self.config_data.set_roi_margin(v, top=max(0.06, v * 0.8), bottom=min(0.36, v + 0.06))
        self._set_roi_lbl.configure(text=f"{v:.2f}")

    def _on_settings_left_th_change(self, value: float) -> None:
        v = round(float(value), 2)
        self.config_data.gesture.left_click_threshold = v
        self._set_left_th_lbl.configure(text=f"{v:.2f}")

    def _on_settings_right_th_change(self, value: float) -> None:
        v = round(float(value), 2)
        self.config_data.gesture.right_click_threshold = v
        self._set_right_th_lbl.configure(text=f"{v:.2f}")

    def _on_settings_scroll_change(self, value: float) -> None:
        v = round(float(value), 2)
        self.config_data.gesture.scroll_sensitivity = v
        self._set_scroll_lbl.configure(text=f"{v:.2f}x")
        self._dash_scroll_slider.set(v)
        self._dash_scroll_val.configure(text=f"{v:.2f}x")

    def _on_settings_double_window_change(self, value: float) -> None:
        v = round(float(value), 2)
        self.config_data.gesture.double_click_max_interval = v
        self._set_dbl_lbl.configure(text=f"{v:.2f}s")

    def _on_camera_selected(self, choice: str) -> None:
        try:
            idx = int(choice.split()[-1])
        except ValueError:
            idx = 0
        was_running = self._worker_thread is not None and self._worker_thread.is_alive()
        if was_running:
            self.stop_camera()
        self.config_data.camera.camera_index = idx
        if was_running:
            self.start_camera()

    def _scan_cameras(self) -> None:
        was_running = self._worker_thread is not None and self._worker_thread.is_alive()
        if was_running:
            self.stop_camera()
        self._available_cameras = probe_available_cameras(4)
        labels = [f"Camera {i}" for i in self._available_cameras]
        self._camera_menu.configure(values=labels)
        if self.config_data.camera.camera_index not in self._available_cameras:
            self.config_data.camera.camera_index = self._available_cameras[0]
        self._camera_var.set(f"Camera {self.config_data.camera.camera_index}")
        self._settings_feedback.configure(text=f"Found cameras: {', '.join(labels)}", text_color=THEME.cyan_glow)
        if was_running:
            self.start_camera()

    def _on_drag_key_change(self, key: str) -> None:
        self.config_data.drag_toggle_key = key
        self._drag_switch.configure(text=f"Drag [{key}]")

    def _on_scroll_key_change(self, key: str) -> None:
        self.config_data.scroll_toggle_key = key
        self._scroll_switch.configure(text=f"Scroll [{key}]")

    def _save_settings(self) -> None:
        self.config_data.save()
        self._settings_feedback.configure(text="Settings saved to settings.json", text_color=THEME.success)

    def _reset_settings(self) -> None:
        self.config_data.reset_defaults()
        self._set_sens_slider.set(self.config_data.cursor.sensitivity)
        self._on_settings_sensitivity_change(self.config_data.cursor.sensitivity)
        self._set_smooth_slider.set(self.config_data.cursor.smoothing)
        self._on_settings_smoothing_change(self.config_data.cursor.smoothing)
        self._set_roi_slider.set(self.config_data.cursor.roi_left)
        self._on_settings_roi_change(self.config_data.cursor.roi_left)
        self._set_left_th_slider.set(self.config_data.gesture.left_click_threshold)
        self._on_settings_left_th_change(self.config_data.gesture.left_click_threshold)
        self._set_right_th_slider.set(self.config_data.gesture.right_click_threshold)
        self._on_settings_right_th_change(self.config_data.gesture.right_click_threshold)
        self._set_scroll_slider.set(self.config_data.gesture.scroll_sensitivity)
        self._on_settings_scroll_change(self.config_data.gesture.scroll_sensitivity)
        self._set_dbl_slider.set(self.config_data.gesture.double_click_max_interval)
        self._on_settings_double_window_change(self.config_data.gesture.double_click_max_interval)
        self._drag_key_var.set(self.config_data.drag_toggle_key)
        self._on_drag_key_change(self.config_data.drag_toggle_key)
        self._scroll_key_var.set(self.config_data.scroll_toggle_key)
        self._on_scroll_key_change(self.config_data.scroll_toggle_key)
        for attr, var in self._gesture_toggle_vars.items():
            var.set(getattr(self.config_data.gesture, attr))
        self._settings_feedback.configure(text="Restored default settings", text_color=THEME.cyan_glow)

    def _create_placeholder_image(self) -> ctk.CTkImage:
        img = Image.new("RGB", (self.PREVIEW_W, self.PREVIEW_H), (10, 12, 19))
        draw = ImageDraw.Draw(img)
        cx, cy = self.PREVIEW_W // 2, self.PREVIEW_H // 2
        draw.rounded_rectangle((cx - 170, cy - 68, cx + 170, cy + 68), radius=18, fill=(19, 22, 34), outline=(124, 58, 237), width=2)
        draw.text((cx - 115, cy - 22), "WEBCAM PREVIEW STANDBY", fill=(34, 211, 238))
        draw.text((cx - 128, cy + 8), "Click 'Start Camera' to begin tracking", fill=(148, 163, 184))
        return ctk.CTkImage(light_image=img, dark_image=img, size=(self.PREVIEW_W, self.PREVIEW_H))

    def on_exit(self) -> None:
        """Safely release all webcam, MediaPipe, and mouse resources on exit."""
        self._closing = True
        try:
            self.stop_camera()
        except Exception:
            pass
        try:
            self.mouse.release_all()
        except Exception:
            pass
        self.destroy()
