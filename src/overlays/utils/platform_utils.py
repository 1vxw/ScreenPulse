import ctypes
import os

from PyQt6.QtWidgets import QWidget

def apply_dpi_awareness() -> None:
    
    return

def set_click_through(widget: QWidget, enabled: bool) -> None:
    if os.name != "nt":
        return
    hwnd = int(widget.winId())
    GWL_EXSTYLE = -20
    WS_EX_LAYERED = 0x00080000
    WS_EX_TRANSPARENT = 0x00000020
    SWP_NOSIZE = 0x0001
    SWP_NOMOVE = 0x0002
    SWP_NOZORDER = 0x0004
    SWP_NOACTIVATE = 0x0010
    SWP_FRAMECHANGED = 0x0020

    user32 = ctypes.windll.user32
    get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
    set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)

    ex_style = int(get_long(hwnd, GWL_EXSTYLE))
    ex_style |= WS_EX_LAYERED
    if enabled:
        ex_style |= WS_EX_TRANSPARENT
    else:
        ex_style &= ~WS_EX_TRANSPARENT
    set_long(hwnd, GWL_EXSTYLE, ex_style)
    user32.SetWindowPos(
        hwnd,
        0,
        0,
        0,
        0,
        0,
        SWP_NOSIZE | SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
    )

def ensure_tesseract(_parent: QWidget | None = None) -> bool:
    return True
