"""Application entry point for AI-Based Virtual Mouse."""

from __future__ import annotations

import ctypes
import importlib
import logging
import platform
import sys
from tkinter import messagebox


REQUIRED_DEPENDENCIES = [
    ("cv2", "opencv-python"),
    ("mediapipe", "mediapipe"),
    ("pyautogui", "PyAutoGUI"),
    ("numpy", "numpy"),
    ("customtkinter", "customtkinter"),
    ("PIL", "pillow"),
]


def _check_dependencies() -> list[str]:
    """Verify all required third-party packages are importable."""
    missing: list[str] = []
    for module_name, pip_name in REQUIRED_DEPENDENCIES:
        try:
            importlib.import_module(module_name)
        except ImportError:
            missing.append(pip_name)
    return missing


def _enable_windows_dpi_awareness() -> None:
    """Ensure crisp rendering and accurate screen coordinates on Windows 10/11."""
    if platform.system() != "Windows":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def main() -> int:
    """Initialize logging, validate dependencies, and launch the desktop GUI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    missing = _check_dependencies()
    if missing:
        msg = (
            "Missing required dependencies:\n\n"
            + "\n".join(f"  - {pkg}" for pkg in missing)
            + "\n\nInstall them using:\n  pip install -r requirements.txt"
        )
        logging.error(msg)
        try:
            messagebox.showerror("Missing Dependencies — AI-Based Virtual Mouse", msg)
        except Exception:
            print(msg, file=sys.stderr)
        return 1

    _enable_windows_dpi_awareness()

    from config import AppConfig
    from gui import VirtualMouseApp

    app = VirtualMouseApp(AppConfig.load())
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
