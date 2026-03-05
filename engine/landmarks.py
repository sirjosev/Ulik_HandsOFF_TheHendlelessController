"""
MediaPipe hand landmark extractor — using the new Tasks API.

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
import os
import urllib.request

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

# Model download URL
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
_MODEL_PATH = os.path.join(_MODEL_DIR, "hand_landmarker.task")


def _ensure_model():
    """Download the hand_landmarker.task model if not present."""
    if os.path.exists(_MODEL_PATH):
        return _MODEL_PATH
    os.makedirs(_MODEL_DIR, exist_ok=True)
    logger.info("Downloading hand_landmarker.task model …")
    urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
    logger.info("Model saved: %s", _MODEL_PATH)
    return _MODEL_PATH


class LandmarkExtractor:
    """Extracts hand landmarks using MediaPipe Tasks API (HandLandmarker)."""

    def __init__(self, max_hands: int = 2, min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        import mediapipe as mp

        model_path = _ensure_model()

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
        )

        self._landmarker = HandLandmarker.create_from_options(options)
        self._mp_image_cls = mp.Image
        logger.info("MediaPipe HandLandmarker initialised (max_hands=%d)", max_hands)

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
        import mediapipe as mp

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp_image_cls(
            image_format=mp.ImageFormat.SRGB, data=rgb
        )

        results = self._landmarker.detect(mp_image)

        hands = []
        if results.hand_landmarks:
            for idx, hand_lm_list in enumerate(results.hand_landmarks):
                # Normalised (x, y, z)
                lm = np.array(
                    [(p.x, p.y, p.z) for p in hand_lm_list],
                    dtype=np.float32,
                )
                # Pixel coordinates
                lm_px = np.array(
                    [(int(p.x * w), int(p.y * h)) for p in hand_lm_list],
                    dtype=np.int32,
                )
                # Handedness
                handedness = "Unknown"
                if results.handedness and idx < len(results.handedness):
                    handedness = results.handedness[idx][0].category_name

                hands.append({
                    "landmarks": lm,
                    "landmarks_px": lm_px,
                    "handedness": handedness,
                })
        return hands

    def draw(self, frame: np.ndarray, hands: list) -> np.ndarray:
        """Draw hand landmarks on the frame using OpenCV (no mp.solutions needed)."""
        # Define hand connections (same as MediaPipe HAND_CONNECTIONS)
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),       # Index
            (0, 9), (9, 10), (10, 11), (11, 12),  # Middle  (was 5,9)
            (0, 13), (13, 14), (14, 15), (15, 16), # Ring   (was 9,13)
            (0, 17), (17, 18), (18, 19), (19, 20), # Pinky  (was 13,17)
            (5, 9), (9, 13), (13, 17),              # Palm
        ]

        for hand in hands:
            lm_px = hand["landmarks_px"]

            # Draw connections
            for start, end in connections:
                pt1 = tuple(lm_px[start])
                pt2 = tuple(lm_px[end])
                cv2.line(frame, pt1, pt2, (0, 255, 0), 2)

            # Draw landmarks
            for i, pt in enumerate(lm_px):
                color = (0, 0, 255) if i in FINGER_TIPS else (0, 255, 0)
                cv2.circle(frame, tuple(pt), 5, color, -1)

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
