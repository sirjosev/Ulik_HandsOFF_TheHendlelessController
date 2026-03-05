# Hendleless Controller — Phase 1 Prototype

Hand-gesture pointer control & sign-language typing, running inside Docker with a Gradio GUI.

## Features

| Feature | Description |
|---------|-------------|
| 🎯 Pointer Control | Apple Vision-style hand tracking (point, pinch tap/hold, open-pinch move) |
| ⌨️ Sign Language Typing | ASL fingerspelling recognition → virtual keyboard → text field |
| 🖊️ Pen Mode | Draw on canvas with index finger (toggle with fist gesture) |
| 🤖 LLM Admin | Ollama-powered assistant for auto-correct & command suggestions |
| 📋 Live Log | Timestamped activity log for all gesture events |

## Quick Start

```bash
# Build and run (GPU)
docker-compose up --build

# CPU-only mode
FORCE_CPU=1 docker-compose up --build

# Open in browser
# → http://localhost:7860
```

## Gesture Reference

| Gesture | How | Action |
|---------|-----|--------|
| Point | Index finger only | Move pointer |
| Pinch Tap | Thumb + index touch quickly | Click |
| Pinch Hold | Thumb + index hold > 300ms | Drag |
| Open-Pinch Move ★ | Release pinch while moving | Free pointer move |
| Two-Finger Pinch | Thumb + middle touch | Right-click |
| Scroll | Index + middle up, move vertically | Scroll |
| Fist | All fingers curled | Toggle pen mode |

★ = Custom extension (not in Apple Vision)

## Architecture

```
Camera → MediaPipe Hands → Gesture Engine → Pointer / ISL / Pen
                                ↕
                           LLM Admin (Ollama)
                                ↓
                           Gradio UI @ :7860
```

## Project Structure

```
├── app.py                  # Gradio entry point
├── config.py               # Centralised configuration
├── engine/
│   ├── detector.py         # YOLO pose detection
│   ├── landmarks.py        # MediaPipe hand landmarks
│   ├── gestures.py         # Gesture state machine
│   ├── pointer.py          # Pointer smoothing
│   ├── sign_language.py    # ASL letter recognition
│   └── pen.py              # Pen-mode drawing
├── llm/admin.py            # Ollama LLM interface
├── ui/
│   ├── keyboard.py         # Virtual keyboard HTML
│   └── components.py       # UI helpers
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Configuration

All parameters are in `config.py`. Key environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `FORCE_CPU` | `0` | Set to `1` to disable GPU |
| `YOLO_MODEL` | `yolo11n-pose.pt` | YOLO model file |
| `OLLAMA_HOST` | `http://ollama:11434` | Ollama API endpoint |
| `OLLAMA_MODEL` | `gemma3:4b` | LLM model name |

## License

Prototype — internal use only.
