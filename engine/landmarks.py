"""
MediaPipe hand landmark extractor.

Extracts 21 keypoints per hand with sub-pixel accuracy.
Keypoint IDs:
    0  = WRIST
    4  = THUMB_TIP
    8  = INDEX_FINGER_TIP
    12 = MIDDLE_FINGER_TIP
    16 = RING_FINGER_TIP
    20 = PINKY_TIP
"""

import logging
import numpy as np
import cv2

logger = logging.getLogger(__name__)

# MediaPipe finger tip landmark indices
WRIST = 0
THUMB_TIP = 4
THUMB_IP = 3
THUMB_MCP = 2
INDEX_TIP = 8
INDEX_DIP = 7
INDEX_PIP = 6
INDEX_MCP = 5
MIDDLE_TIP = 12
MIDDLE_DIP = 11
MIDDLE_PIP = 10
MIDDLE_MCP = 9
RING_TIP = 16
RING_DIP = 15
RING_PIP = 14
RING_MCP = 13
PINKY_TIP = 20
PINKY_DIP = 19
PINKY_PIP = 18
PINKY_MCP = 17

FINGER_TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
FINGER_DIPS = [THUMB_IP, INDEX_DIP, MIDDLE_DIP, RING_DIP, PINKY_DIP]
FINGER_PIPS = [THUMB_MCP, INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]


class LandmarkExtractor:
    """Extracts hand landmarks using MediaPipe Hands."""

    def __init__(self, max_hands: int = 2, min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        import mediapipe as mp
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        logger.info("MediaPipe Hands initialised (max_hands=%d)", max_hands)

    def extract(self, frame: np.ndarray):
        """
        Extract hand landmarks from a BGR frame.

        Returns
        -------
        hands : list[dict]
            Each dict has:
              - 'landmarks': np.ndarray of shape (21, 3) — normalised (x, y, z)
              - 'handedness': str — 'Left' or 'Right'
              - 'landmarks_px': np.ndarray of shape (21, 2) — pixel coordinates
        """
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        hands = []
        if results.multi_hand_landmarks:
            for hand_lm, hand_info in zip(
                results.multi_hand_landmarks,
                results.multi_handedness,
            ):
                # Normalised (x, y, z)
                lm = np.array(
                    [(p.x, p.y, p.z) for p in hand_lm.landmark],
                    dtype=np.float32,
                )
                # Pixel coordinates
                lm_px = np.array(
                    [(int(p.x * w), int(p.y * h)) for p in hand_lm.landmark],
                    dtype=np.int32,
                )
                handedness = hand_info.classification[0].label  # 'Left'/'Right'

                hands.append({
                    "landmarks": lm,
                    "landmarks_px": lm_px,
                    "handedness": handedness,
                    "raw": hand_lm,  # Keep for drawing
                })
        return hands

    def draw(self, frame: np.ndarray, hands: list) -> np.ndarray:
        """Draw hand landmarks on the frame."""
        for hand in hands:
            self.mp_draw.draw_landmarks(
                frame,
                hand["raw"],
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_styles.get_default_hand_landmarks_style(),
                self.mp_styles.get_default_hand_connections_style(),
            )
        return frame

    def get_finger_states(self, landmarks: np.ndarray) -> dict:
        """
        Determine whether each finger is extended.

        Parameters
        ----------
        landmarks : np.ndarray shape (21, 3)
            Normalised hand landmarks.

        Returns
        -------
        dict with keys: thumb, index, middle, ring, pinky → bool (True = extended)
        """
        # Thumb: compare tip.x vs IP.x (depends on handedness, simplified)
        thumb_extended = landmarks[THUMB_TIP][0] < landmarks[THUMB_IP][0]

        # Other fingers: tip.y < PIP.y means extended (lower y = higher in image)
        index_extended = landmarks[INDEX_TIP][1] < landmarks[INDEX_PIP][1]
        middle_extended = landmarks[MIDDLE_TIP][1] < landmarks[MIDDLE_PIP][1]
        ring_extended = landmarks[RING_TIP][1] < landmarks[RING_PIP][1]
        pinky_extended = landmarks[PINKY_TIP][1] < landmarks[PINKY_PIP][1]

        return {
            "thumb": thumb_extended,
            "index": index_extended,
            "middle": middle_extended,
            "ring": ring_extended,
            "pinky": pinky_extended,
        }

    def get_distance(self, landmarks: np.ndarray, id1: int, id2: int) -> float:
        """Euclidean distance between two landmarks (normalised coords)."""
        return float(np.linalg.norm(landmarks[id1][:2] - landmarks[id2][:2]))
