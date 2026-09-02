#!/usr/bin/env python3
"""Local transcription + speaker diarization.

Outputs a segments JSON:
  [{start_time(ms), end_time(ms), content, speaker, original_speaker}, ...]

The dominant speaker (most talk-time) is labeled with --main-speaker; the rest
become "Speaker 2", "Speaker 3", ... in descending talk-time order.

Two transcription engines (--engine):
  whispercpp  (default) — whisper.cpp on the Apple Metal GPU. Much faster on this
                Mac than the CPU-only faster-whisper. Speaker turns still come from
                pyannote; each whisper segment is assigned the speaker it overlaps most.
  whisperx    — the original WhisperX/faster-whisper path (CPU-only on Apple Silicon)
                with wav2vec2 word alignment + word-level speaker assignment.

Diarization requires a Hugging Face token (pyannote gated models). Provide it via
`huggingface-cli login` (recommended) or the HF_TOKEN env var. Pass --no-diarize
for a transcription-only run (no token needed).

Usage:
  diarize.py --audio in.m4a --out segs.json [--engine whispercpp|whisperx]
             [--main-speaker "Speaker 1"] [--min-speakers N --max-speakers M]
"""
import os, sys, json, argparse, subprocess, tempfile
from collections import defaultdict

# Ensure Homebrew binaries (ffmpeg/ffprobe/whisper-cli, which we shell out to) are
# found even when this runs as a subprocess with a minimal PATH.
os.environ["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + os.environ.get("PATH", "")

# Let pyannote run on the Apple GPU (MPS): any op MPS doesn't implement falls back to
# CPU instead of erroring. Must be set before torch is imported (whisperx pulls it in).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def transcribe_whispercpp(audio, whisper_cli, model, language, threads):
    """Transcribe on the Metal GPU via whisper.cpp. Returns (segments, tokens), each a
    list of {start,end,text} in seconds. `segments` are sentence-level (readable);
    `tokens` are word-level (for fine-grained speaker assignment)."""
    if not os.path.exists(model):
        sys.exit(f"ERROR: whisper.cpp model not found: {model}\n"
                 "Set WHISPER_CPP_MODEL or download a ggml model.")
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "clip.wav")
        outbase = os.path.join(td, "clip")
        # whisper.cpp needs 16 kHz mono 16-bit PCM WAV
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", audio,
                        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", wav], check=True)
        # -ojf = full JSON (includes per-token timestamps)
        cmd = [whisper_cli, "-m", model, "-f", wav, "-ojf", "-of", outbase, "-l", language]
        if threads:
            cmd += ["-t", str(threads)]
        subprocess.run(cmd, check=True)
        data = json.load(open(outbase + ".json"))
    segments, tokens = [], []
    for t in data.get("transcription", []):
        off = t.get("offsets", {})
        text = (t.get("text") or "").strip()
        if text:
            segments.append({"start": off.get("from", 0) / 1000.0,
                             "end": off.get("to", 0) / 1000.0, "text": text})
        for tk in t.get("tokens", []):
            raw = tk.get("text") or ""
            st = raw.strip()
            if not st or st.startswith("[_") or st.startswith("<|"):
                continue  # skip whisper special/timestamp tokens
            o = tk.get("offsets", {})
            tokens.append({"start": o.get("from", 0) / 1000.0,
                           "end": o.get("to", 0) / 1000.0, "text": raw})
    return segments, tokens


def group_tokens_by_speaker(tokens, gap=1.2):
    """Merge consecutive same-speaker word tokens into readable segments, breaking on a
    speaker change or a silence gap > `gap` seconds. Token text keeps its leading space
    so concatenation reads naturally."""
    out, cur = [], None
    for t in tokens:
        if cur and t.get("speaker") == cur["speaker"] and (t["start"] - cur["end"]) <= gap:
            cur["text"] += t["text"]
            cur["end"] = max(cur["end"], t["end"])
        else:
            if cur:
                out.append(cur)
            cur = {"start": t["start"], "end": t["end"], "text": t["text"], "speaker": t.get("speaker")}
    if cur:
        out.append(cur)
    for s in out:
        s["text"] = s["text"].strip()
    return out


def assign_speaker_by_overlap(seg_start, seg_end, turns):
    """turns: list of (start, end, speaker) in seconds. Return the speaker with the
    most temporal overlap with [seg_start, seg_end]; fall back to the turn nearest
    the segment midpoint when there is no overlap at all."""
    best, best_ov = None, 0.0
    for st, en, spk in turns:
        ov = min(seg_end, en) - max(seg_start, st)
        if ov > best_ov:
            best_ov, best = ov, spk
    if best is None and turns:
        mid = (seg_start + seg_end) / 2.0
        best = min(turns, key=lambda t: min(abs(mid - t[0]), abs(mid - t[1])))[2]
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", default=os.environ.get("ENGINE", "whispercpp"),
                    choices=["whispercpp", "whisperx"])
    # whisper.cpp (Metal GPU) settings
    ap.add_argument("--whisper-cli", default=os.environ.get("WHISPER_CLI", "whisper-cli"))
    ap.add_argument("--whisper-cpp-model",
                    default=os.environ.get("WHISPER_CPP_MODEL",
                                           os.path.expanduser("~/whisper-models/ggml-large-v3-turbo.bin")))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("WHISPER_THREADS", "0")) or None)
    # WhisperX (faster-whisper) settings — only used for --engine whisperx
    ap.add_argument("--model", default=os.environ.get("WHISPER_MODEL", "large-v3-turbo"))
    ap.add_argument("--device", default=os.environ.get("DEVICE", "cpu"))
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--language", default="en")
    ap.add_argument("--min-speakers", type=int, default=None)
    ap.add_argument("--max-speakers", type=int, default=None)
    ap.add_argument("--main-speaker", default=os.environ.get("MAIN_SPEAKER", "Speaker 1"))
    # pyannote.audio 4.x resolves diarization through the community-1 model.
    ap.add_argument("--diarize-model",
                    default=os.environ.get("DIARIZE_MODEL",
                                           "pyannote/speaker-diarization-community-1"))
    # pyannote on the Apple GPU (MPS) by default; --diarize-device cpu is the escape hatch.
    ap.add_argument("--diarize-device", default=os.environ.get("DIARIZE_DEVICE", "mps"))
    ap.add_argument("--no-diarize", action="store_true")
    args = ap.parse_args()

    # --- 1) transcribe ---
    tokens = None
    if args.engine == "whispercpp":
        print(f"[1/3] transcribing on Metal GPU (whisper.cpp, {os.path.basename(args.whisper_cpp_model)})", flush=True)
        segments, tokens = transcribe_whispercpp(args.audio, args.whisper_cli,
                                                 args.whisper_cpp_model, args.language, args.threads)
        result = {"segments": segments}
    else:
        import whisperx
        print(f"[1/3] loading audio: {args.audio}", flush=True)
        wx_audio = whisperx.load_audio(args.audio)
        print(f"[2/3] transcribing (WhisperX model={args.model}, device={args.device})", flush=True)
        model = whisperx.load_model(args.model, args.device,
                                    compute_type=args.compute_type, language=args.language)
        result = model.transcribe(wx_audio, batch_size=args.batch_size)
        lang = result.get("language", args.language)
        try:
            model_a, metadata = whisperx.load_align_model(language_code=lang, device=args.device)
            result = whisperx.align(result["segments"], model_a, metadata, wx_audio,
                                    args.device, return_char_alignments=False)
        except Exception as e:
            print(f"    alignment skipped: {e}", file=sys.stderr, flush=True)
        segments = result["segments"]

    # --- 2) diarize (pyannote) + assign speakers ---
    name_map = {}
    if not args.no_diarize:
        token = os.environ.get("HF_TOKEN")
        if not token:
            try:
                from huggingface_hub import get_token
                token = get_token()
            except Exception:
                token = None
        if not token:
            sys.exit("ERROR: no Hugging Face token found. Run `huggingface-cli login` "
                     "(inside the venv) or set HF_TOKEN, or pass --no-diarize.")
        print(f"[2/3] diarizing speakers ({args.diarize_model}, device={args.diarize_device})", flush=True)
        import whisperx
        from whisperx.diarize import DiarizationPipeline
        # Pass the in-memory audio array (avoids torchcodec file decoding, which
        # breaks against FFmpeg >= 8).
        diar_audio = whisperx.load_audio(args.audio)
        diar = DiarizationPipeline(model_name=args.diarize_model, token=token, device=args.diarize_device)
        diar_df = diar(diar_audio, min_speakers=args.min_speakers, max_speakers=args.max_speakers)

        if args.engine == "whispercpp":
            turns = [(float(r["start"]), float(r["end"]), r["speaker"]) for _, r in diar_df.iterrows()]
            if tokens:
                # word-level: assign each token, then regroup into speaker-coherent segments
                for tk in tokens:
                    tk["speaker"] = assign_speaker_by_overlap(tk["start"], tk["end"], turns)
                segments = group_tokens_by_speaker(tokens)
            else:
                for s in segments:
                    s["speaker"] = assign_speaker_by_overlap(s["start"], s["end"], turns)
        else:
            result = whisperx.assign_word_speakers(diar_df, result)
            segments = result["segments"]

        talk = defaultdict(float)
        for s in segments:
            spk = s.get("speaker")
            if spk:
                talk[spk] += max(0.0, s.get("end", 0) - s.get("start", 0))
        ranked = [spk for spk, _ in sorted(talk.items(), key=lambda kv: kv[1], reverse=True)]
        for i, spk in enumerate(ranked):
            name_map[spk] = args.main_speaker if i == 0 else f"Speaker {i+1}"
        print("    speakers by talk-time: "
              + ", ".join(f"{name_map[s]}={round(talk[s])}s" for s in ranked), flush=True)
    else:
        print("[2/3] diarization skipped (--no-diarize)", flush=True)

    # --- 3) write segments JSON (unchanged output contract) ---
    out = []
    for s in segments:
        spk = s.get("speaker")
        out.append({
            "start_time": int(round(s.get("start", 0) * 1000)),
            "end_time": int(round(s.get("end", 0) * 1000)),
            "content": (s.get("text") or "").strip(),
            "speaker": name_map.get(spk, spk or args.main_speaker),
            "original_speaker": spk or "SPEAKER_00",
        })
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[3/3] done: wrote {len(out)} segments -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
