"""
Hendleless Controller — Centralized Configuration
"""

import os


class Config:
    """All tunable parameters for the prototype."""

    # ── Model paths ───────────────────────────────────────
    YOLO_MODEL = os.getenv("YOLO_MODEL", "yolo11n-pose.pt")
    MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

    # ── Detection thresholds ──────────────────────────────
    HAND_CONFIDENCE = 0.5
    POSE_CONFIDENCE = 0.5

    # ── Gesture thresholds ────────────────────────────────
    PINCH_THRESHOLD = 0.05          # Normalised distance for pinch detection
    PINCH_HOLD_FRAMES = 9          # ~300 ms at 30 FPS
    FIST_CURL_THRESHOLD = 0.06     # Max tip-to-palm distance for fist
    SCROLL_SPEED = 15              # Pixels per scroll step
    GESTURE_DEBOUNCE_FRAMES = 3    # Frames to hold gesture before emitting

    # ── Pointer smoothing ─────────────────────────────────
    POINTER_SMOOTHING = 0.3        # EMA alpha (0 = no smoothing, 1 = no update)
    POINTER_DEADZONE = 0.01        # Normalised dead-zone radius
    SCREEN_W = 1920
    SCREEN_H = 1080

    # ── Sign-language recognition ─────────────────────────
    SIGN_CONFIDENCE_THRESHOLD = 0.6
    SIGN_STABLE_FRAMES = 8        # Frames of stable prediction before emitting
    ASL_LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["SPACE", "DELETE", "NOTHING"]

    # ── Pen mode ──────────────────────────────────────────
    PEN_CANVAS_W = 640
    PEN_CANVAS_H = 480
    PEN_COLOR = (0, 255, 0)        # BGR green
    PEN_THICKNESS = 3

    # ── LLM / Ollama ──────────────────────────────────────
    OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
    LLM_TIMEOUT = 10               # seconds

    # ── UI ────────────────────────────────────────────────
    CAMERA_W = 640
    CAMERA_H = 480
    LOG_MAX_LINES = 200
    GRADIO_PORT = int(os.getenv("GRADIO_SERVER_PORT", "7860"))

    # ── Runtime ───────────────────────────────────────────
    FORCE_CPU = os.getenv("FORCE_CPU", "0") == "1"
