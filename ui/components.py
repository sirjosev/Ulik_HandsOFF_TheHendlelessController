"""
Custom Gradio UI helper components.
"""

import time


class LogBuffer:
    """Thread-safe log buffer for the UI log panel."""

    def __init__(self, max_lines: int = 200):
        self.max_lines = max_lines
        self._lines: list[str] = []

    def add(self, message: str):
        """Add a timestamped log entry."""
        ts = time.strftime("%H:%M:%S")
        self._lines.append(f"[{ts}] {message}")
        if len(self._lines) > self.max_lines:
            self._lines = self._lines[-self.max_lines:]

    def get_text(self) -> str:
        """Return all log lines as a single string."""
        return "\n".join(self._lines)

    def get_recent(self, n: int = 20) -> str:
        """Return the last n lines."""
        return "\n".join(self._lines[-n:])

    def clear(self):
        self._lines.clear()


def status_badge(gesture_name: str, confidence: float = 0.0) -> str:
    """Generate an HTML badge for the current gesture status."""
    color_map = {
        "IDLE": "#6c757d",
        "POINT": "#0d6efd",
        "PINCH_TAP": "#198754",
        "PINCH_HOLD": "#ffc107",
        "OPEN_PINCH_MOVE": "#0dcaf0",
        "TWO_FINGER_PINCH": "#dc3545",
        "SCROLL": "#6610f2",
        "FIST": "#fd7e14",
        "SIGN_LETTER": "#20c997",
    }
    color = color_map.get(gesture_name, "#6c757d")

    return (
        f'<div style="display:inline-flex;align-items:center;gap:8px;'
        f'padding:8px 16px;background:{color};border-radius:20px;'
        f'color:white;font-weight:600;font-family:Inter,sans-serif;'
        f'font-size:14px;">'
        f'<span style="width:8px;height:8px;background:white;'
        f'border-radius:50%;display:inline-block;"></span>'
        f'{gesture_name}'
        f'{"  " + f"{confidence:.0%}" if confidence > 0 else ""}'
        f'</div>'
    )
