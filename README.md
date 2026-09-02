# transcribe-diarize-obsidian

A free, **fully local** macOS pipeline that turns an audio recording into a
speaker-labeled, timestamped transcript in a Markdown note — a self-hosted
replacement for paid services like Plaud or Otter. Nothing leaves your machine.

- **Transcription** — [whisper.cpp](https://github.com/ggml-org/whisper.cpp) on the Apple **GPU (Metal)** by default (large-v3-turbo); [WhisperX](https://github.com/m-bain/whisperX) (faster-whisper) is the CPU fallback
- **Speaker diarization** — [pyannote.audio](https://github.com/pyannote/pyannote-audio) on the Apple **GPU (MPS)**, merged with whisper.cpp's word-level timestamps (who spoke when)
- **Output** — a Markdown note (great for [Obsidian](https://obsidian.md)) with the source audio archived alongside

The dominant speaker (most talk-time) is labeled with your `MAIN_SPEAKER` name;
the rest come out as `Speaker 2`, `Speaker 3`, … to rename afterward. An AI
summary is left as a placeholder for you to fill however you like.

## Requirements

- macOS (built/tested on Apple Silicon, M3)
- [Homebrew](https://brew.sh)
- A free [Hugging Face](https://huggingface.co) account (for the diarization model)

## Setup

```bash
git clone <your-fork-url> transcribe-diarize-obsidian
cd transcribe-diarize-obsidian
./setup.sh
```

`setup.sh` installs ffmpeg, whisper.cpp, and Python 3.11, downloads the whisper.cpp
GPU model (~1.6 GB), builds an isolated venv, and installs the pinned dependencies.
Then, for diarization:

1. **Accept the model license** (free, one click, signed in to Hugging Face):
   <https://huggingface.co/pyannote/speaker-diarization-community-1>
2. **Log in** so it can download:
   ```bash
   ~/whisper-diarize/venv/bin/huggingface-cli login
   ```
3. **Edit `config.env`** (copied from `config.env.example`) — set `VAULT_DIR`
   (where notes/audio go) and `INBOX_DIR` (your drop folder).

## Usage

Process a specific file:

```bash
python3 process_recording.py --audio ~/Downloads/session.m4a --title "Session 1"
```

Or drop a file into your `INBOX_DIR` and run with no `--audio` (it picks the newest):

```bash
python3 process_recording.py --title "Session 1"
```

Output:
- Note → `VAULT_DIR/Summaries/Session 1 - YYYY-MM-DD.md`
- Audio → `VAULT_DIR/Audio Recordings/Session 1 - YYYY-MM-DD.m4a`

Useful flags: `--min-speakers N --max-speakers M` (hint the speaker count),
`--main-speaker "Name"`, `--no-diarize` (transcription only, no token needed),
`--keep-inbox` (don't delete the inbox copy). To force the CPU path (older Macs or
GPU issues): `--engine whisperx --diarize-device cpu`.

## Gotchas (things that cost me hours)

- **`torchcodec` vs. modern FFmpeg.** WhisperX pulls `torchcodec`, which only
  supports FFmpeg ≤ 7; Homebrew ships FFmpeg 9, so its built-in audio decoding
  fails with `Could not load libtorchcodec`. Fix: this pipeline decodes audio
  with WhisperX's ffmpeg-subprocess loader and passes the **in-memory array** to
  pyannote, sidestepping torchcodec entirely. The import-time warning is harmless.
- **pyannote 4.x routes to a different gated model.** Even if you accept and pin
  `pyannote/speaker-diarization-3.1`, pyannote.audio 4.x resolves diarization
  through **`pyannote/speaker-diarization-community-1`** — a *separately* gated
  model. Accept that one, not (only) 3.1.
- **Python version.** Use 3.11. The system Python (3.9 on current macOS) is too
  old for parts of the stack.
- **Why whisper.cpp is the default, not faster-whisper.** faster-whisper
  (ctranslate2) is **CPU-only on Apple Silicon** — it can't use Metal — so it's very
  slow on long files. This pipeline instead defaults to **whisper.cpp on the GPU
  (Metal)** for transcription and **pyannote on the GPU (MPS)** for diarization;
  whisper.cpp's word-level token timestamps are matched to pyannote's speaker turns so
  accuracy matches the old WhisperX path. Measured on an M3: a **59-min recording in
  ~14 min** (vs hours on the CPU path). `PYTORCH_ENABLE_MPS_FALLBACK=1` is set so any
  op MPS doesn't implement falls back to CPU rather than erroring.
- **Homebrew PATH in subprocesses.** WhisperX shells out to `ffmpeg`; scripts
  here prepend `/opt/homebrew/bin` (and `/usr/local/bin`) so it's found even
  from a minimal environment.
- **Keep the venv out of iCloud/Dropbox.** It's thousands of files and ~2 GB of
  PyTorch — syncing it is misery. Default location is `~/whisper-diarize/venv`.

## What this does NOT include

- The AI summary (generate it with your own LLM/tooling — the note has a
  placeholder heading).
- Any cloud upload. By design, everything is local.

## Credits & license

Built on [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (MIT),
[WhisperX](https://github.com/m-bain/whisperX) (BSD),
[pyannote.audio](https://github.com/pyannote/pyannote-audio) (MIT), and
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT). This wrapper
is MIT-licensed — see [LICENSE](LICENSE).
