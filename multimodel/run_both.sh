#!/bin/bash
# ==========================================
# Wildlife Monitoring System
# Runs both Animal Sound Detection and YOLO Object Detection
# Each in its own virtual environment
# ==========================================

# ---- PATH SETUP ----
#!/bin/bash

# ==========================================
# Multimodal Elephant Detection System
# Raspberry Pi - Audio and Visual Detection
# ==========================================

set -e

# ---- PROJECT PATHS ----

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

AUDIO_DIR="$PROJECT_DIR/acoustic_detection"
YOLO_DIR="$PROJECT_DIR/yolo"

AUDIO_PYTHON="$AUDIO_DIR/venv/bin/python"
YOLO_PYTHON="$YOLO_DIR/venv/bin/python"

AUDIO_SCRIPT="$AUDIO_DIR/detect_animal.py"
YOLO_SCRIPT="$YOLO_DIR/yolo_detect.py"

YOLO_MODEL="$YOLO_DIR/yolo11n_ncnn_model"
YOLO_SOURCE="picamera0"
YOLO_RESOLUTION="1280x720"

# ---- LOAD ENVIRONMENT VARIABLES ----

if [ -f "$PROJECT_DIR/.env" ]; then
    set -a
    source "$PROJECT_DIR/.env"
    set +a
fi

# ---- VERIFY REQUIRED FILES ----

for FILE in "$AUDIO_SCRIPT" "$YOLO_SCRIPT"; do
    if [ ! -f "$FILE" ]; then
        echo "ERROR: File not found: $FILE"
        exit 1
    fi
done

for PYTHON in "$AUDIO_PYTHON" "$YOLO_PYTHON"; do
    if [ ! -x "$PYTHON" ]; then
        echo "ERROR: Python environment not found: $PYTHON"
        exit 1
    fi
done

if [ ! -d "$YOLO_MODEL" ]; then
    echo "ERROR: NCNN model directory not found."
    exit 1
fi

# ---- PROCESS CLEANUP ----

cleanup() {
    echo "Stopping detection processes..."

    if [ -n "${AUDIO_PID:-}" ]; then
        kill "$AUDIO_PID" 2>/dev/null || true
    fi

    if [ -n "${YOLO_PID:-}" ]; then
        kill "$YOLO_PID" 2>/dev/null || true
    fi
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ---- START AUDIO DETECTION ----

echo "Starting animal sound detection..."

(
    cd "$AUDIO_DIR"
    exec "$AUDIO_PYTHON" "$AUDIO_SCRIPT"
) &

AUDIO_PID=$!

sleep 5

# ---- START VISUAL DETECTION ----

echo "Starting YOLO visual detection..."

(
    cd "$YOLO_DIR"

    exec "$YOLO_PYTHON" "$YOLO_SCRIPT" \
        --model="$YOLO_MODEL" \
        --source="$YOLO_SOURCE" \
        --resolution="$YOLO_RESOLUTION" \
        --thresh=0.5
) &

YOLO_PID=$!

# ---- SYSTEM STATUS ----

echo "Both detection processes launched."
echo "Audio PID: $AUDIO_PID"
echo "YOLO PID: $YOLO_PID"
echo "Press CTRL+C to stop both processes."

# Stop the system if either process exits
wait -n "$AUDIO_PID" "$YOLO_PID"