"""
YOLO-based hand / pose detector.

Uses Ultralytics YOLO pose model to detect hands and extract
coarse keypoints from each video frame.
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)


class HandDetector:
    """Wraps Ultralytics YOLO pose model for hand detection."""

    def __init__(self, model_path: str = None, confidence: float = 0.5,
                 force_cpu: bool = False):
        from ultralytics import YOLO
        from config import Config

        model_path = model_path or Config.YOLO_MODEL
        self.confidence = confidence

        device = "cpu" if force_cpu or Config.FORCE_CPU else "0"  # GPU 0
        try:
            self.model = YOLO(model_path)
            self.device = device
            logger.info("YOLO model loaded: %s (device=%s)", model_path, device)
        except Exception as e:
            logger.warning("GPU init failed, falling back to CPU: %s", e)
            self.device = "cpu"
            self.model = YOLO(model_path)

    def detect(self, frame: np.ndarray):
        """
        Run detection on a BGR frame.

        Returns
        -------
        results : ultralytics Results object
            Contains .boxes (bounding boxes) and .keypoints (pose keypoints).
        """
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )
        return results[0] if results else None

    def draw(self, frame: np.ndarray, results) -> np.ndarray:
        """Draw detection results on the frame (in-place)."""
        if results is not None:
            annotated = results.plot()
            return annotated
        return frame
