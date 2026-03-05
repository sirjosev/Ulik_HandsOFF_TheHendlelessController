"""
Sign-language letter recognition (ASL fingerspelling).

Uses MediaPipe hand landmarks as feature vectors and classifies
letters A–Z with a rule-based + distance approach for the prototype.
In production, this would be replaced by a trained CNN/MLP classifier.
"""

import logging
import time
import numpy as np
from collections import deque

from config import Config
from engine.landmarks import (
    WRIST, THUMB_TIP, THUMB_IP, THUMB_MCP,
    INDEX_TIP, INDEX_DIP, INDEX_PIP, INDEX_MCP,
    MIDDLE_TIP, MIDDLE_DIP, MIDDLE_PIP, MIDDLE_MCP,
    RING_TIP, RING_DIP, RING_PIP, RING_MCP,
    PINKY_TIP, PINKY_DIP, PINKY_PIP, PINKY_MCP,
)

logger = logging.getLogger(__name__)


class SignLanguageRecognizer:
    """
    Classifies hand landmarks into ASL fingerspelling letters.

    This prototype uses a rule-based approach based on finger states
    and relative positions. For production, swap with a trained model.
    """

    def __init__(self):
        self.prediction_buffer = deque(maxlen=Config.SIGN_STABLE_FRAMES)
        self.last_emitted: str | None = None
        self.last_emit_time: float = 0.0
        self.cooldown = 1.0  # seconds between same letter

    def classify(self, landmarks: np.ndarray, finger_states: dict) -> tuple[str, float]:
        """
        Classify hand pose into an ASL letter.

        Returns (letter, confidence). Letter is '' if uncertain.
        """
        # Normalise landmarks relative to wrist for translation invariance
        wrist = landmarks[WRIST]
        norm_lm = landmarks - wrist

        # Scale invariance: normalise by palm size (wrist to middle MCP)
        palm_size = np.linalg.norm(norm_lm[MIDDLE_MCP][:2])
        if palm_size < 1e-6:
            return "", 0.0
        norm_lm = norm_lm / palm_size

        letter, conf = self._rule_classify(norm_lm, finger_states)
        return letter, conf

    def update(self, landmarks: np.ndarray, finger_states: dict) -> str | None:
        """
        Process one frame. Returns the letter if stable prediction
        reaches the threshold, else None.
        """
        letter, conf = self.classify(landmarks, finger_states)

        if conf < Config.SIGN_CONFIDENCE_THRESHOLD:
            self.prediction_buffer.clear()
            return None

        self.prediction_buffer.append(letter)

        # Check if buffer is all the same letter
        if len(self.prediction_buffer) >= Config.SIGN_STABLE_FRAMES:
            if len(set(self.prediction_buffer)) == 1:
                now = time.time()
                # Cooldown to prevent repeated emission
                if (letter != self.last_emitted
                        or now - self.last_emit_time > self.cooldown):
                    self.last_emitted = letter
                    self.last_emit_time = now
                    self.prediction_buffer.clear()
                    return letter

        return None

    def _rule_classify(self, lm: np.ndarray, fs: dict) -> tuple[str, float]:
        """
        Rule-based classification of ASL static letters.

        This covers common static signs. Letters requiring motion
        (J, Z) are simplified to their starting pose.
        """
        thumb = fs["thumb"]
        index = fs["index"]
        middle = fs["middle"]
        ring = fs["ring"]
        pinky = fs["pinky"]

        extended_count = sum([index, middle, ring, pinky])

        # ── A: Fist with thumb to the side ──
        if not index and not middle and not ring and not pinky and thumb:
            return "A", 0.85

        # ── B: Four fingers up, thumb across palm ──
        if index and middle and ring and pinky and not thumb:
            return "B", 0.85

        # ── C: Curved hand (all fingers partially bent) ──
        if (not index and not middle and not ring and not pinky and not thumb):
            # Approximate — all fingers partially curled
            return "C", 0.65

        # ── D: Index up, others touch thumb ──
        if index and not middle and not ring and not pinky:
            thumb_middle_d = np.linalg.norm(lm[THUMB_TIP][:2] - lm[MIDDLE_TIP][:2])
            if thumb_middle_d < 0.5:
                return "D", 0.80

        # ── E: All fingers curled, thumb tucked ──
        if not index and not middle and not ring and not pinky and not thumb:
            return "E", 0.60

        # ── F: OK sign — index+thumb circle, others up ──
        if not index and middle and ring and pinky:
            thumb_index_d = np.linalg.norm(lm[THUMB_TIP][:2] - lm[INDEX_TIP][:2])
            if thumb_index_d < 0.5:
                return "F", 0.80

        # ── I: pinky up only ──
        if not index and not middle and not ring and pinky:
            return "I", 0.85

        # ── K: index + middle up, spread ──
        if index and middle and not ring and not pinky:
            spread = np.linalg.norm(lm[INDEX_TIP][:2] - lm[MIDDLE_TIP][:2])
            if spread > 0.4:
                return "K", 0.75
            else:
                return "U", 0.75

        # ── L: L-shape — index + thumb extended ──
        if index and not middle and not ring and not pinky and thumb:
            return "L", 0.85

        # ── V: peace sign ──
        if index and middle and not ring and not pinky:
            return "V", 0.80

        # ── W: three fingers up ──
        if index and middle and ring and not pinky:
            return "W", 0.80

        # ── Y: thumb + pinky out ──
        if not index and not middle and not ring and pinky and thumb:
            return "Y", 0.85

        # ── Five / open hand ──
        if index and middle and ring and pinky and thumb:
            return "5", 0.70

        # Fallback
        return "", 0.0

    def get_display_info(self) -> dict:
        """Get current recognition state for UI display."""
        return {
            "last_letter": self.last_emitted or "",
            "buffer_count": len(self.prediction_buffer),
            "buffer_target": Config.SIGN_STABLE_FRAMES,
        }
