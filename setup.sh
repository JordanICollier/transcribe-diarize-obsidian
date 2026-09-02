#!/bin/bash
# One-time setup for the local transcription + diarization pipeline (macOS, Apple Silicon).
set -e

BREW_PREFIX="$(command -v brew >/dev/null 2>&1 && brew --prefix || echo /opt/homebrew)"
export PATH="$BREW_PREFIX/bin:$PATH"
VENV_DIR="${VENV_DIR:-$HOME/whisper-diarize/venv}"
MODEL_DIR="${MODEL_DIR:-$HOME/whisper-models}"
WHISPER_CPP_MODEL="${WHISPER_CPP_MODEL:-$MODEL_DIR/ggml-large-v3-turbo.bin}"

echo "== 1/6 Homebrew =="
if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew not found. Install it first (needs your password), then re-run:"
  echo '  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"'
  exit 1
fi

echo "== 2/6 System deps (ffmpeg, python@3.11, whisper-cpp) =="
# whisper-cpp gives us whisper-cli, which transcribes on the Apple GPU (Metal) — far
# faster than the CPU-only faster-whisper path.
brew install ffmpeg python@3.11 whisper-cpp

echo "== 3/6 whisper.cpp GPU model ($WHISPER_CPP_MODEL) =="
if [ ! -f "$WHISPER_CPP_MODEL" ]; then
  mkdir -p "$MODEL_DIR"
  echo "Downloading ggml-large-v3-turbo (~1.6 GB, one time)…"
  curl -L --fail -o "$WHISPER_CPP_MODEL" \
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin"
else
  echo "Already present."
fi

echo "== 4/6 Python venv at $VENV_DIR =="
mkdir -p "$(dirname "$VENV_DIR")"
"$BREW_PREFIX/bin/python3.11" -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install --upgrade pip wheel setuptools

echo "== 5/6 Python packages (pyannote + torch; WhisperX for the CPU fallback engine) =="
"$VENV_DIR/bin/pip" install -r "$(dirname "$0")/requirements.txt"

echo "== 6/6 Config =="
if [ ! -f "$(dirname "$0")/config.env" ]; then
  cp "$(dirname "$0")/config.env.example" "$(dirname "$0")/config.env"
  echo "Created config.env — edit VAULT_DIR / INBOX_DIR to taste."
fi

cat <<EOF

Setup complete. Two manual steps remain for speaker diarization:

1) Accept the pyannote model license (free, one click, while signed in to Hugging Face):
     https://huggingface.co/pyannote/speaker-diarization-community-1

2) Log in so the model can download (paste a HF 'Read' token when prompted):
     $VENV_DIR/bin/huggingface-cli login

Then process a recording:
     python3 process_recording.py --audio /path/to/recording.m4a --title "My Session"

By default it runs ALL on the Apple GPU: whisper.cpp (Metal) for transcription and
pyannote (MPS) for diarization. The pyannote model downloads on first run (~1 GB).
  - Slow/older Mac or non-Apple GPU issues? Force the CPU path:
      --engine whisperx --diarize-device cpu
  - Transcription-only (no HF token needed): add --no-diarize
EOF
