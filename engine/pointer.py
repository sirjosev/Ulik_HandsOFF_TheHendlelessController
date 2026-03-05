"""
Pointer controller — maps hand position to screen coordinates
with EMA smoothing and dead-zone filtering.
"""

import numpy as np
from config import Config


class PointerController:
    """Smooth pointer tracking from index-finger position."""

    def __init__(self):
        self.x = 0.5  # Normalised [0, 1]
        self.y = 0.5
        self.screen_x = Config.SCREEN_W // 2
        self.screen_y = Config.SCREEN_H // 2
        self.alpha = Config.POINTER_SMOOTHING
        self.deadzone = Config.POINTER_DEADZONE

    def update(self, raw_x: float, raw_y: float) -> tuple[int, int]:
        """
        Update pointer with new raw position (normalised 0-1).

        Returns pixel coordinates (screen_x, screen_y).
        """
        # Dead-zone: ignore tiny movements
        dx = raw_x - self.x
        dy = raw_y - self.y
        if abs(dx) < self.deadzone and abs(dy) < self.deadzone:
            return self.screen_x, self.screen_y

        # EMA smoothing
        self.x = self.x * self.alpha + raw_x * (1 - self.alpha)
        self.y = self.y * self.alpha + raw_y * (1 - self.alpha)

        # Clamp
        self.x = max(0.0, min(1.0, self.x))
        self.y = max(0.0, min(1.0, self.y))

        # Map to screen
        self.screen_x = int(self.x * Config.SCREEN_W)
        self.screen_y = int(self.y * Config.SCREEN_H)

        return self.screen_x, self.screen_y

    def get_position(self) -> tuple[int, int]:
        """Return current screen pixel position."""
        return self.screen_x, self.screen_y

    def get_normalised(self) -> tuple[float, float]:
        """Return current normalised position."""
        return self.x, self.y

    def draw_cursor(self, frame: np.ndarray, radius: int = 10,
                    color: tuple = (0, 255, 255)) -> np.ndarray:
        """Draw a cursor circle on the camera frame."""
        import cv2
        h, w = frame.shape[:2]
        cx = int(self.x * w)
        cy = int(self.y * h)
        cv2.circle(frame, (cx, cy), radius, color, 2)
        cv2.circle(frame, (cx, cy), 3, color, -1)  # Center dot
        return frame
