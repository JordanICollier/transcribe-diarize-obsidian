#!/usr/bin/env python3
"""End-to-end: a dropped recording -> a markdown note (summary placeholder +
speaker-labeled, timestamped transcript) in your notes folder, with the audio
archived alongside.

Config is read from `config.env` (next to this script) or the environment:
  VAULT_DIR, INBOX_DIR, VENV_DIR, WHISPER_MODEL, DEVICE, MAIN_SPEAKER, DIARIZE_MODEL

Notes are written to  VAULT_DIR/Summaries/
Audio is archived to   VAULT_DIR/Audio Recordings/

The AI summary is intentionally left as a placeholder — generate it however you
like (an LLM, by hand). Transcription + diarization are fully local.

Usage:
  process_recording.py [--audio FILE] [--title "..."] [--tags "a, b"]
                       [--main-speaker "Speaker 1"] [--min-speakers N]
                       [--max-speakers M] [--no-diarize] [--keep-inbox]
"""
import argparse, json, os, re, subprocess, sys, glob, time

HERE = os.path.dirname(os.path.abspath(__file__))


def load_config():
    """Load KEY="value" lines into os.environ without overriding variables
    already set in the environment. Checks the user config dir first (writable
    even when the skill folder is read-only), then a config.env next to this
    script."""
    for path in (os.path.expanduser("~/.config/voice-notes/config.env"),
                 os.path.join(HERE, "config.env")):
        if not os.path.exists(path):
            continue
        for line in open(path):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            val = os.path.expandvars(os.path.expanduser(val))
            os.environ.setdefault(key, val)


load_config()

HOME = os.path.expanduser("~")
VAULT = os.environ.get("VAULT_DIR", os.path.join(HOME, "Documents", "Transcripts"))
INBOX = os.environ.get("INBOX_DIR", os.path.join(HOME, "TranscribeInbox"))
VENV_DIR = os.environ.get("VENV_DIR", os.path.join(HOME, "whisper-diarize", "venv"))
VENV_PY = os.path.join(VENV_DIR, "bin", "python")
DIARIZE = os.path.join(HERE, "diarize.py")
SUMMARIES_DIR = os.path.join(VAULT, "Summaries")
AUDIO_DIR_OUT = os.path.join(VAULT, "Audio Recordings")
AUDIO_EXTS = (".m4a", ".mp3", ".wav", ".aac", ".caf", ".aiff", ".mp4", ".m4b")


def sh_which(name, fallbacks):
    for c in [name] + fallbacks:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    from shutil import which
    return which(name) or fallbacks[0]


FFPROBE = sh_which("ffprobe", ["/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe"])


def materialize_icloud(directory):
    placeholders = glob.glob(os.path.join(directory, ".*.icloud"))
    for ph in placeholders:
        subprocess.run(["brctl", "download", ph], capture_output=True)
    if placeholders:
        for _ in range(60):
            if not glob.glob(os.path.join(directory, ".*.icloud")):
                break
            time.sleep(0.5)


def newest_audio(directory):
    materialize_icloud(directory)
    cands = [p for p in glob.glob(os.path.join(directory, "*"))
             if os.path.splitext(p)[1].lower() in AUDIO_EXTS]
    return max(cands, key=os.path.getmtime) if cands else None


def fmt_duration(sec):
    sec = int(round(sec)); h, r = divmod(sec, 3600); m, s = divmod(r, 60)
    return f"{h}h {m}m {s}s" if h else (f"{m}m {s}s" if m else f"{s}s")


def ms_to_clock(ms):
    s = int(round(ms / 1000)); h, r = divmod(s, 3600); m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def sanitize(name):
    return re.sub(r"\s+", " ", name.replace(":", " -").replace("/", "-")).strip()


def duration_of(path):
    try:
        out = subprocess.check_output(
            [FFPROBE, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path], text=True)
        return float(out.strip())
    except Exception:
        return 0.0


def build_transcript(segments):
    out, cur, start, parts = [], None, None, []
    def flush():
        if cur is not None:
            txt = " ".join(p.strip() for p in parts if p.strip())
            out.append(f"**{cur}** [{ms_to_clock(start)}]:  {txt}")
    for s in segments:
        spk = s.get("speaker") or s.get("original_speaker") or "Unknown"
        if spk != cur:
            flush(); cur = spk; start = s.get("start_time", 0); parts = [s.get("content", "")]
        else:
            parts.append(s.get("content", ""))
    flush()
    return "\n\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio")
    ap.add_argument("--title")
    ap.add_argument("--tags", default="transcript")
    ap.add_argument("--main-speaker", default=os.environ.get("MAIN_SPEAKER", "Speaker 1"))
    ap.add_argument("--min-speakers", type=int)
    ap.add_argument("--max-speakers", type=int)
    ap.add_argument("--no-diarize", action="store_true")
    ap.add_argument("--keep-inbox", action="store_true")
    ap.add_argument("--segments", help="use an existing segments JSON instead of "
                    "running diarization (skips transcribe/diarize)")
    args = ap.parse_args()

    if not os.path.isfile(VENV_PY):
        sys.exit(f"venv python not found at {VENV_PY}. Run setup.sh first, or set VENV_DIR.")

    audio = args.audio or newest_audio(INBOX)
    if not audio or not os.path.isfile(audio):
        sys.exit(f"No audio found. Drop a file in {INBOX} or pass --audio.")
    audio = os.path.abspath(audio)
    print(f"recording: {audio}")

    base = os.path.splitext(os.path.basename(audio))[0]
    title = args.title or base
    recorded = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(os.path.getmtime(audio)))
    date = recorded[:10]
    dur = duration_of(audio)

    # Working files go to a user-writable cache dir, not next to this script —
    # an installed skill folder may be read-only.
    work = os.path.join(os.path.expanduser("~/.cache/voice-notes"), "work")
    os.makedirs(work, exist_ok=True)
    if args.segments:
        seg_path = args.segments
        print("using existing segments:", seg_path)
    else:
        seg_path = os.path.join(work, sanitize(base) + ".segments.json")
        cmd = [VENV_PY, DIARIZE, "--audio", audio, "--out", seg_path,
               "--main-speaker", args.main_speaker]
        if args.min_speakers: cmd += ["--min-speakers", str(args.min_speakers)]
        if args.max_speakers: cmd += ["--max-speakers", str(args.max_speakers)]
        if args.no_diarize: cmd += ["--no-diarize"]
        print("running:", " ".join(cmd[1:]))
        subprocess.run(cmd, check=True)
    segments = json.load(open(seg_path))

    seen = []
    for s in segments:
        spk = s.get("speaker")
        if spk and spk not in seen:
            seen.append(spk)

    os.makedirs(AUDIO_DIR_OUT, exist_ok=True)
    ext = os.path.splitext(audio)[1].lower()
    archived = os.path.join(AUDIO_DIR_OUT, sanitize(f"{title} - {date}") + ext)
    subprocess.run(["cp", audio, archived], check=True)

    os.makedirs(SUMMARIES_DIR, exist_ok=True)
    note_path = os.path.join(SUMMARIES_DIR, sanitize(f"{title} - {date}") + ".md")
    fm = [
        "---", f"date: {date}", f'recorded_at: "{recorded}"', f'title: "{title}"',
        f'duration: "{fmt_duration(dur)}"',
        "participants: [" + ", ".join(seen) + "]",
        "speaker_labels: inferred",
        'source: "Local (WhisperX + pyannote)"',
        f'source_audio: "{archived}"',
        "tags: [" + args.tags + "]", "---",
    ]
    body = [
        f"# {title}", "",
        f"*{fmt_duration(dur)} · {', '.join(seen)} · recorded {recorded} · local pipeline*", "",
        "## Summary", "",
        "> _Summary pending._", "",
        "## Transcript", "", build_transcript(segments), "",
    ]
    with open(note_path, "w") as f:
        f.write("\n".join(fm) + "\n\n" + "\n".join(body))

    if not args.keep_inbox and os.path.dirname(audio) == os.path.abspath(INBOX):
        os.remove(audio)

    print("\nDONE")
    print("  note :", note_path)
    print("  audio:", archived)
    print("  speakers:", ", ".join(seen))


if __name__ == "__main__":
    main()
