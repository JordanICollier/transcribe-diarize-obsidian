#!/bin/bash
# One-time setup for the local transcription + diarization pipeline (macOS, Apple Silicon).
set -e

BREW_PREFIX="$(command -v brew >/dev/null 2>&1 && brew --prefix || echo /opt/homebrew)"
export PATH="$BREW_PREFIX/bin:$PATH"
VENV_DIR="${VENV_DIR:-$HOME/whisper-diarize/venv}"

echo "== 1/5 Homebrew =="
if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew not found. Install it first (needs your password), then re-run:"
  echo '  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"'
  exit 1
fi

echo "== 2/5 System deps (ffmpeg, python@3.11) =="
brew install ffmpeg python@3.11

echo "== 3/5 Python venv at $VENV_DIR =="
mkdir -p "$(dirname "$VENV_DIR")"
"$BREW_PREFIX/bin/python3.11" -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install --upgrade pip wheel setuptools

echo "== 4/5 Python packages (WhisperX + pyannote + torch) =="
"$VENV_DIR/bin/pip" install -r "$(dirname "$0")/requirements.txt"

echo "== 5/5 Config =="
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

The whisper + pyannote models download automatically on first run (~2 GB, one time).
Transcription-only (no token needed): add --no-diarize.
EOF
