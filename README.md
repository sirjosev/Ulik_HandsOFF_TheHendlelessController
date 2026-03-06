# Hendleless Controller — Phase 1 Prototype

Hand-gesture pointer control & sign-language typing, running inside Docker with a Gradio GUI.

## Features

| Feature | Description |
|---------|-------------|
| 🖱️ Virtual Pointer | In-page cursor controlled by hand gestures — can click buttons within the UI |
| 🎯 Gesture Control | Apple Vision-style hand tracking (point, pinch tap/hold, open-pinch move) |
| ⌨️ Sign Language Typing | ASL fingerspelling recognition → virtual keyboard → text field |
| 🖊️ Pen Mode | Draw on canvas with index finger (toggle with fist gesture) |
| 🤖 LLM Admin | Ollama-powered assistant for auto-correct & command suggestions |
| 📋 Live Log | Timestamped activity log for all gesture events |

## Quick Start

```bash
# Make sure Ollama is running on host first
ollama serve

# Build and run (CPU mode, recommended for WSL)
docker-compose up --build

# Open in browser
# → http://localhost:7860
```

> **Note:** The container runs in CPU-only mode (`FORCE_CPU=1`) by default. Allow webcam access in your browser when prompted.

## Gesture Reference

| Gesture | How | Action |
|---------|-----|--------|
| Point | Index finger only | Move virtual pointer |
| Pinch Tap | Thumb + index touch quickly | Click (dispatches click on UI element) |
| Pinch Hold | Thumb + index hold > 300ms | Drag mode |
| Open-Pinch Move ★ | Release pinch while moving | Free pointer move |
| Two-Finger Pinch | Thumb + middle touch | Right-click |
| Scroll | Index + middle up, move vertically | Scroll |
| Fist | All fingers curled | Toggle pen mode |

★ = Custom extension (not in Apple Vision)

## Architecture

```
Camera → MediaPipe Hands → Gesture Engine → Pointer / ISL / Pen
                ↕                 ↕
           LandmarkDraw    Virtual Pointer (JS overlay)
                                ↕
                           LLM Admin (Ollama)
                                ↓
                           Gradio UI @ :7860
```

## Project Structure

```
├── app.py                  # Gradio entry point + frame pipeline
├── config.py               # Centralised configuration
├── engine/
│   ├── landmarks.py        # MediaPipe hand landmarks (Tasks API)
│   ├── gestures.py         # Gesture state machine
│   ├── pointer.py          # Pointer smoothing (EMA + dead-zone)
│   ├── sign_language.py    # ASL letter recognition
│   └── pen.py              # Pen-mode drawing
├── llm/admin.py            # Ollama LLM interface
├── ui/
│   ├── keyboard.py         # Virtual keyboard HTML
│   ├── components.py       # UI helpers (log buffer, status badge)
│   └── virtual_pointer.js  # In-page cursor overlay (JS)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Configuration

All parameters are in `config.py`. Key environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `FORCE_CPU` | `1` | Set to `1` to disable GPU |
| `YOLO_MODEL` | `yolo11n-pose.pt` | YOLO model file |
| `OLLAMA_HOST` | `http://host.docker.internal:11434` | Ollama API endpoint |
| `OLLAMA_MODEL` | `gemma3:4b` | LLM model name |

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `mediapipe has no attribute 'solutions'` | Already fixed — uses Tasks API |
| Webcam not detected | Allow camera in browser; no `/dev/video0` needed |
| Ollama connection refused | Make sure `ollama serve` is running on host |
| GPU not available (WSL) | Expected — runs CPU-only by default |

## License

Prototype — internal use only.
