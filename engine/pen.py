"""
Pen-mode drawing engine.

Tracks index finger position when pen mode is active and
accumulates strokes on a canvas.
"""

import numpy as np
import cv2
from config import Config


class PenEngine:
    """Manages pen-mode drawing on an overlay canvas."""

    def __init__(self):
        self.canvas = np.zeros(
            (Config.PEN_CANVAS_H, Config.PEN_CANVAS_W, 3),
            dtype=np.uint8,
        )
        self.strokes: list[list[tuple[int, int]]] = []  # List of stroke point-lists
        self._current_stroke: list[tuple[int, int]] = []
        self.color = Config.PEN_COLOR
        self.thickness = Config.PEN_THICKNESS
        self.is_drawing = False

    def start_stroke(self):
        """Begin a new stroke."""
        self._current_stroke = []
        self.is_drawing = True

    def add_point(self, x_norm: float, y_norm: float):
        """Add a point to the current stroke (normalised 0-1 coords)."""
        if not self.is_drawing:
            self.start_stroke()

        px = int(x_norm * Config.PEN_CANVAS_W)
        py = int(y_norm * Config.PEN_CANVAS_H)
        px = max(0, min(Config.PEN_CANVAS_W - 1, px))
        py = max(0, min(Config.PEN_CANVAS_H - 1, py))

        self._current_stroke.append((px, py))

        # Draw line segment
        if len(self._current_stroke) >= 2:
            cv2.line(
                self.canvas,
                self._current_stroke[-2],
                self._current_stroke[-1],
                self.color,
                self.thickness,
            )

    def end_stroke(self):
        """End the current stroke."""
        if self._current_stroke:
            self.strokes.append(self._current_stroke.copy())
        self._current_stroke = []
        self.is_drawing = False

    def undo(self):
        """Undo the last stroke."""
        if self.strokes:
            self.strokes.pop()
            self._redraw()

    def clear(self):
        """Clear all strokes."""
        self.strokes.clear()
        self._current_stroke.clear()
        self.canvas = np.zeros(
            (Config.PEN_CANVAS_H, Config.PEN_CANVAS_W, 3),
            dtype=np.uint8,
        )

    def set_color(self, color: tuple[int, int, int]):
        """Set pen color (BGR)."""
        self.color = color

    def get_canvas(self) -> np.ndarray:
        """Return the current canvas image (BGR)."""
        return self.canvas.copy()

    def get_canvas_rgb(self) -> np.ndarray:
        """Return canvas as RGB for Gradio display."""
        return cv2.cvtColor(self.canvas, cv2.COLOR_BGR2RGB)

    def _redraw(self):
        """Redraw all strokes on a fresh canvas."""
        self.canvas = np.zeros(
            (Config.PEN_CANVAS_H, Config.PEN_CANVAS_W, 3),
            dtype=np.uint8,
        )
        for stroke in self.strokes:
            for i in range(1, len(stroke)):
                cv2.line(self.canvas, stroke[i - 1], stroke[i],
                         self.color, self.thickness)
