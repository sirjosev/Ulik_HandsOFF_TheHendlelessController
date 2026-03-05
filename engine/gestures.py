"""
Gesture state machine — Apple Vision-style + open-pinch extension.

Recognises gestures from hand landmarks and maintains state.
"""

import logging
import time
from enum import Enum, auto
from dataclasses import dataclass, field

import numpy as np

from config import Config
from engine.landmarks import (
    THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP,
    INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP, THUMB_IP, WRIST,
    FINGER_TIPS,
)

logger = logging.getLogger(__name__)


class GestureType(Enum):
    """All recognised gesture types."""
    IDLE = auto()
    POINT = auto()           # Index pointing — proxy for eye-track
    PINCH_TAP = auto()       # Quick thumb-index pinch → click
    PINCH_HOLD = auto()      # Sustained pinch → drag
    OPEN_PINCH_MOVE = auto() # Pinch releasing while moving → free move ★
    TWO_FINGER_PINCH = auto()  # Thumb-middle → right-click
    SCROLL = auto()          # Two-finger vertical movement
    FIST = auto()            # All fingers curled → toggle pen mode
    SIGN_LETTER = auto()     # Sign language letter detected


@dataclass
class GestureState:
    """Holds the current gesture context."""
    current: GestureType = GestureType.IDLE
    previous: GestureType = GestureType.IDLE
    pinch_start_time: float = 0.0
    pinch_frames: int = 0
    stable_frames: int = 0
    pointer_x: float = 0.5
    pointer_y: float = 0.5
    last_index_pos: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.5]))
    scroll_start_y: float = 0.0
    pen_active: bool = False


class GestureEngine:
    """Processes hand landmarks and produces gesture events."""

    def __init__(self):
        self.state = GestureState()
        self._log_buffer: list[str] = []

    def reset(self):
        self.state = GestureState()

    @property
    def logs(self) -> list[str]:
        """Drain and return buffered log lines."""
        lines = self._log_buffer.copy()
        self._log_buffer.clear()
        return lines

    def _log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        self._log_buffer.append(f"[{ts}] {msg}")
        logger.info(msg)

    # ── Public API ────────────────────────────────────────

    def update(self, landmarks: np.ndarray, handedness: str,
               finger_states: dict, extractor) -> GestureType:
        """
        Process one frame of hand landmarks.

        Parameters
        ----------
        landmarks : (21, 3) normalised
        handedness : 'Left' or 'Right'
        finger_states : dict from LandmarkExtractor.get_finger_states
        extractor : LandmarkExtractor instance (for distance helper)

        Returns
        -------
        GestureType detected this frame.
        """
        thumb_index_dist = extractor.get_distance(landmarks, THUMB_TIP, INDEX_TIP)
        thumb_middle_dist = extractor.get_distance(landmarks, THUMB_TIP, MIDDLE_TIP)

        # Detect gesture priority
        gesture = self._classify(
            landmarks, finger_states, thumb_index_dist, thumb_middle_dist, extractor,
        )

        # State transitions
        self.state.previous = self.state.current

        if gesture == self.state.current:
            self.state.stable_frames += 1
        else:
            self.state.stable_frames = 0

        # Only emit after debounce
        if self.state.stable_frames >= Config.GESTURE_DEBOUNCE_FRAMES:
            if gesture != self.state.current:
                self._on_transition(self.state.current, gesture)
            self.state.current = gesture

        # Update pointer from index finger
        self.state.last_index_pos = landmarks[INDEX_TIP][:2].copy()

        return self.state.current

    # ── Classification ────────────────────────────────────

    def _classify(self, landmarks, finger_states, thumb_index_dist,
                  thumb_middle_dist, extractor) -> GestureType:
        """Classify the current gesture from landmark data."""

        # ▸ Fist: all fingers curled
        if self._is_fist(landmarks, extractor):
            return GestureType.FIST

        # ▸ Two-finger pinch (thumb + middle, index extended)
        if (thumb_middle_dist < Config.PINCH_THRESHOLD
                and finger_states["index"]):
            return GestureType.TWO_FINGER_PINCH

        # ▸ Pinch (thumb + index)
        if thumb_index_dist < Config.PINCH_THRESHOLD:
            self.state.pinch_frames += 1
            if self.state.pinch_frames == 1:
                self.state.pinch_start_time = time.time()

            held = time.time() - self.state.pinch_start_time
            if held > 0.3:
                return GestureType.PINCH_HOLD
            return GestureType.PINCH_TAP

        # ▸ Open-pinch move: just released pinch while hand is moving
        if (self.state.current in (GestureType.PINCH_TAP, GestureType.PINCH_HOLD)
                and thumb_index_dist >= Config.PINCH_THRESHOLD):
            velocity = np.linalg.norm(
                landmarks[INDEX_TIP][:2] - self.state.last_index_pos
            )
            if velocity > 0.01:
                self.state.pinch_frames = 0
                return GestureType.OPEN_PINCH_MOVE

        self.state.pinch_frames = 0

        # ▸ Scroll: index + middle extended, others curled, vertical motion
        if (finger_states["index"] and finger_states["middle"]
                and not finger_states["ring"] and not finger_states["pinky"]):
            return GestureType.SCROLL

        # ▸ Point: only index extended
        if (finger_states["index"]
                and not finger_states["middle"]
                and not finger_states["ring"]
                and not finger_states["pinky"]):
            return GestureType.POINT

        # ▸ Idle
        return GestureType.IDLE

    def _is_fist(self, landmarks: np.ndarray, extractor) -> bool:
        """Check if all finger tips are close to wrist (fist)."""
        for tip in FINGER_TIPS:
            dist = extractor.get_distance(landmarks, tip, WRIST)
            if dist > Config.FIST_CURL_THRESHOLD * 3:
                return False
        return True

    # ── State transitions ─────────────────────────────────

    def _on_transition(self, old: GestureType, new: GestureType):
        """Called when gesture changes after debounce."""
        self._log(f"Gesture: {old.name} → {new.name}")

        if new == GestureType.FIST:
            self.state.pen_active = not self.state.pen_active
            self._log(f"Pen mode: {'ON' if self.state.pen_active else 'OFF'}")

        if new == GestureType.PINCH_TAP:
            self._log("Click!")

        if new == GestureType.PINCH_HOLD:
            self._log("Drag started")

        if new == GestureType.TWO_FINGER_PINCH:
            self._log("Right-click!")

        if new == GestureType.SCROLL:
            self.state.scroll_start_y = self.state.last_index_pos[1]
