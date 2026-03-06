"""
Hendleless Controller — Main Gradio Application
=================================================

Real-time hand gesture detection with:
  • Camera feed + detection overlay
  • Gesture status badge
  • Log panel
  • Virtual keyboard (ASL typing)
  • Text field
  • Pen-mode canvas
  • LLM admin chat
"""

import sys
import os
import logging
import time
import json

import cv2
import numpy as np
import gradio as gr

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from config import Config
from engine.landmarks import LandmarkExtractor, INDEX_TIP
from engine.gestures import GestureEngine, GestureType
from engine.pointer import PointerController
from engine.sign_language import SignLanguageRecognizer
from engine.pen import PenEngine
from llm.admin import LLMAdmin
from ui.keyboard import generate_keyboard_html
from ui.components import LogBuffer, status_badge

# ── Logging ───────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("app")

# ── Global engine instances ───────────────────────────────
landmark_extractor = LandmarkExtractor()
gesture_engine = GestureEngine()
pointer_ctrl = PointerController()
sign_recognizer = SignLanguageRecognizer()
pen_engine = PenEngine()
log_buffer = LogBuffer(max_lines=Config.LOG_MAX_LINES)
llm_admin = LLMAdmin()

# Typed text accumulator
typed_text = ""
active_key = ""


def log(msg: str):
    """Add to both log buffer and logger."""
    log_buffer.add(msg)
    logger.info(msg)


log("System initialised.")
if llm_admin.available:
    log(f"LLM connected: {Config.OLLAMA_MODEL}")
else:
    log("LLM offline — admin features limited.")


# ══════════════════════════════════════════════════════════
#  FRAME PROCESSING PIPELINE
# ══════════════════════════════════════════════════════════

def process_frame(frame):
    """
    Process a single webcam frame through the full pipeline.

    Parameters
    ----------
    frame : np.ndarray (RGB from Gradio)

    Returns
    -------
    tuple of updated UI component values.
    """
    global typed_text, active_key

    if frame is None:
        blank = np.zeros((Config.CAMERA_H, Config.CAMERA_W, 3), dtype=np.uint8)
        return (
            blank,
            status_badge("NO CAMERA"),
            log_buffer.get_text(),
            generate_keyboard_html(""),
            typed_text,
            pen_engine.get_canvas_rgb(),
            {"x": 0.5, "y": 0.5, "action": "idle"},
        )

    # Convert RGB (Gradio) → BGR (OpenCV)
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # ── Step 1: Extract hand landmarks ────────────────────
    hands = landmark_extractor.extract(bgr)

    # Draw landmarks on frame
    annotated = bgr.copy()
    annotated = landmark_extractor.draw(annotated, hands)

    current_gesture = GestureType.IDLE
    gesture_conf = 0.0

    if hands:
        # Use the first detected hand
        hand = hands[0]
        landmarks = hand["landmarks"]
        handedness = hand["handedness"]
        finger_states = landmark_extractor.get_finger_states(landmarks)

        # ── Step 2: Gesture recognition ───────────────────
        current_gesture = gesture_engine.update(
            landmarks, handedness, finger_states, landmark_extractor,
        )

        # Drain gesture engine logs
        for line in gesture_engine.logs:
            log_buffer.add(line)

        # ── Step 3: Pointer update ────────────────────────
        idx_pos = landmarks[INDEX_TIP]
        pointer_ctrl.update(idx_pos[0], idx_pos[1])
        annotated = pointer_ctrl.draw_cursor(annotated)

        # ── Step 4: Sign language recognition ─────────────
        letter = sign_recognizer.update(landmarks, finger_states)
        if letter:
            active_key = letter
            if letter == "SPACE":
                typed_text += " "
                log(f"Sign: [SPACE]")
            elif letter == "DELETE":
                typed_text = typed_text[:-1]
                log(f"Sign: [DELETE]")
            elif letter == "NOTHING":
                pass
            else:
                typed_text += letter
                log(f"Sign: {letter}")
        else:
            sign_info = sign_recognizer.get_display_info()
            if sign_info["last_letter"]:
                active_key = sign_info["last_letter"]
            else:
                active_key = ""

        # ── Step 5: Pen mode ──────────────────────────────
        if gesture_engine.state.pen_active:
            if current_gesture in (GestureType.POINT, GestureType.OPEN_PINCH_MOVE):
                pen_engine.add_point(idx_pos[0], idx_pos[1])
            elif current_gesture == GestureType.IDLE:
                pen_engine.end_stroke()

        # Confidence (simplified — from sign recognizer or gesture)
        gesture_conf = 0.85 if current_gesture != GestureType.IDLE else 0.0

    # ── Step 6: Build pointer state for virtual cursor ─────
    ptr_x, ptr_y = pointer_ctrl.get_normalised()
    if current_gesture == GestureType.PINCH_TAP:
        ptr_action = "click"
    elif current_gesture == GestureType.PINCH_HOLD:
        ptr_action = "drag"
    else:
        ptr_action = "idle"
    pointer_state = {"x": round(ptr_x, 4), "y": round(ptr_y, 4), "action": ptr_action}

    # ── Draw status overlay on frame ──────────────────────
    overlay_text = f"Gesture: {current_gesture.name}"
    if gesture_engine.state.pen_active:
        overlay_text += " | PEN MODE"
    cv2.putText(
        annotated, overlay_text, (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
    )

    # Pointer position display
    px, py = pointer_ctrl.get_position()
    cv2.putText(
        annotated, f"Ptr: ({px}, {py})", (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1,
    )

    # Convert back to RGB for Gradio
    rgb_out = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    return (
        rgb_out,
        status_badge(current_gesture.name, gesture_conf),
        log_buffer.get_text(),
        generate_keyboard_html(active_key),
        typed_text,
        pen_engine.get_canvas_rgb(),
        pointer_state,
    )


# ══════════════════════════════════════════════════════════
#  UI ACTION HANDLERS
# ══════════════════════════════════════════════════════════

def clear_text():
    global typed_text
    typed_text = ""
    log("Text cleared.")
    return ""


def clear_canvas():
    pen_engine.clear()
    log("Canvas cleared.")
    return pen_engine.get_canvas_rgb()


def undo_stroke():
    pen_engine.undo()
    log("Stroke undone.")
    return pen_engine.get_canvas_rgb()


def toggle_pen():
    gesture_engine.state.pen_active = not gesture_engine.state.pen_active
    state = "ON" if gesture_engine.state.pen_active else "OFF"
    log(f"Pen mode toggled: {state}")
    return f"🖊️ Pen: {state}"


def autocorrect_text():
    global typed_text
    if not typed_text.strip():
        return typed_text
    log("Running LLM auto-correct…")
    corrected = llm_admin.autocorrect(typed_text)
    if corrected and "[LLM" not in corrected:
        log(f"Corrected: '{typed_text}' → '{corrected}'")
        typed_text = corrected
    else:
        log(f"Auto-correct response: {corrected}")
    return typed_text


def llm_chat(user_msg, chat_history):
    """Handle LLM chat interaction."""
    if not user_msg.strip():
        return chat_history, ""

    log(f"LLM query: {user_msg}")
    context = log_buffer.get_recent(10)
    response = llm_admin.query(user_msg, context=context)
    log(f"LLM response: {response[:80]}…")

    chat_history = chat_history or []
    chat_history.append({"role": "user", "content": user_msg})
    chat_history.append({"role": "assistant", "content": response})
    return chat_history, ""


# ══════════════════════════════════════════════════════════
#  CUSTOM CSS
# ══════════════════════════════════════════════════════════

CUSTOM_CSS = """
/* Dark theme overrides */
.gradio-container {
    max-width: 1400px !important;
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
}
.panel-header {
    color: #e94560;
    font-weight: 700;
    font-size: 14px;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 8px;
}
#camera-feed {
    border: 2px solid #0f3460;
    border-radius: 12px;
    overflow: hidden;
}
#log-panel textarea {
    font-family: 'Fira Code', 'Consolas', monospace !important;
    font-size: 12px !important;
    background: #0a0a1a !important;
    color: #00ff88 !important;
}
#text-field textarea {
    font-size: 16px !important;
    background: #1a1a2e !important;
    color: #ffffff !important;
    border: 1px solid #0f3460 !important;
}
.control-btn {
    min-width: 100px;
}
"""


# ══════════════════════════════════════════════════════════
#  BUILD GRADIO UI
# ══════════════════════════════════════════════════════════

def build_ui():
    """Construct the Gradio Blocks interface."""

    with gr.Blocks(
        title="Hendleless Controller — Phase 1",
    ) as app:

        # ── Header ────────────────────────────────────────
        gr.Markdown(
            """
            # 🤚 Hendleless Controller
            **Phase 1 Prototype** — Hand gesture pointer control & sign-language typing
            """,
        )

        with gr.Row():
            # ══════════ LEFT COLUMN: Camera + Gesture ═════
            with gr.Column(scale=3):
                gr.HTML('<div class="panel-header">📷 Camera Feed</div>')
                camera_input = gr.Image(
                    sources=["webcam"],
                    streaming=True,
                    label="Webcam",
                    elem_id="camera-feed",
                    height=400,
                )
                camera_output = gr.Image(
                    label="Detection Output",
                    elem_id="camera-output",
                    height=400,
                    interactive=False,
                )

                gr.HTML('<div class="panel-header">🎯 Gesture Status</div>')
                gesture_status = gr.HTML(
                    value=status_badge("IDLE"),
                    elem_id="gesture-badge",
                )

            # ══════════ RIGHT COLUMN: Controls ════════════
            with gr.Column(scale=2):
                # ── Log Panel ─────────────────────────────
                gr.HTML('<div class="panel-header">📋 Activity Log</div>')
                log_panel = gr.Textbox(
                    value=log_buffer.get_text(),
                    label="Log",
                    lines=8,
                    max_lines=12,
                    interactive=False,
                    elem_id="log-panel",
                )

                # ── Virtual Keyboard ──────────────────────
                gr.HTML('<div class="panel-header">⌨️ Virtual Keyboard</div>')
                keyboard_html = gr.HTML(
                    value=generate_keyboard_html(""),
                    elem_id="virtual-keyboard",
                )

                # ── Text Field ────────────────────────────
                gr.HTML('<div class="panel-header">📝 Typed Text</div>')
                text_field = gr.Textbox(
                    value="",
                    label="Sign-Language Input",
                    lines=3,
                    interactive=True,
                    elem_id="text-field",
                    placeholder="Letters detected from sign language will appear here…",
                )

                with gr.Row():
                    clear_text_btn = gr.Button("🗑️ Clear Text", size="sm")
                    autocorrect_btn = gr.Button("✨ Auto-Correct (LLM)", size="sm")

        # ── Bottom row: Pen + LLM ─────────────────────────
        with gr.Row():
            with gr.Column(scale=1):
                gr.HTML('<div class="panel-header">🖊️ Pen Mode Canvas</div>')
                pen_canvas = gr.Image(
                    value=pen_engine.get_canvas_rgb(),
                    label="Drawing Canvas",
                    height=300,
                    interactive=False,
                )
                with gr.Row():
                    pen_toggle_btn = gr.Button("🖊️ Toggle Pen", size="sm")
                    clear_canvas_btn = gr.Button("🧹 Clear Canvas", size="sm")
                    undo_btn = gr.Button("↩️ Undo Stroke", size="sm")
                pen_status = gr.Textbox(
                    value=f"🖊️ Pen: {'ON' if gesture_engine.state.pen_active else 'OFF'}",
                    label="Pen Status",
                    interactive=False,
                )

            with gr.Column(scale=1):
                gr.HTML('<div class="panel-header">🤖 LLM Admin</div>')
                chatbot = gr.Chatbot(
                    label="Admin Chat",
                    height=250,
                )
                with gr.Row():
                    chat_input = gr.Textbox(
                        label="Ask the admin…",
                        placeholder="e.g. 'What gesture should I use to scroll?'",
                        scale=4,
                    )
                    chat_send = gr.Button("Send", size="sm", scale=1)

        # ── Hidden component for virtual pointer state ─────
        pointer_json = gr.JSON(
            value={"x": 0.5, "y": 0.5, "action": "idle"},
            visible=False,
            elem_id="pointer-state",
        )

        # ── Wire up events ────────────────────────────────

        # Camera streaming
        camera_input.stream(
            fn=process_frame,
            inputs=[camera_input],
            outputs=[
                camera_output,
                gesture_status,
                log_panel,
                keyboard_html,
                text_field,
                pen_canvas,
                pointer_json,
            ],
            stream_every=0.05,  # ~20 FPS
        )

        # Buttons
        clear_text_btn.click(fn=clear_text, outputs=[text_field])
        autocorrect_btn.click(fn=autocorrect_text, outputs=[text_field])
        clear_canvas_btn.click(fn=clear_canvas, outputs=[pen_canvas])
        undo_btn.click(fn=undo_stroke, outputs=[pen_canvas])
        pen_toggle_btn.click(fn=toggle_pen, outputs=[pen_status])

        # LLM Chat
        chat_send.click(
            fn=llm_chat,
            inputs=[chat_input, chatbot],
            outputs=[chatbot, chat_input],
        )
        chat_input.submit(
            fn=llm_chat,
            inputs=[chat_input, chatbot],
            outputs=[chatbot, chat_input],
        )

    return app


# ══════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════

# Load virtual pointer JS
_js_path = os.path.join(os.path.dirname(__file__), "ui", "virtual_pointer.js")
with open(_js_path, "r", encoding="utf-8") as _f:
    VIRTUAL_POINTER_JS = _f.read()


if __name__ == "__main__":
    log("Launching Gradio UI…")
    app = build_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=Config.GRADIO_PORT,
        share=False,
        show_error=True,
        css=CUSTOM_CSS,
        js=VIRTUAL_POINTER_JS,
        theme=gr.themes.Base(
            primary_hue=gr.themes.colors.red,
            secondary_hue=gr.themes.colors.blue,
            neutral_hue=gr.themes.colors.slate,
            font=gr.themes.GoogleFont("Inter"),
        ),
    )
