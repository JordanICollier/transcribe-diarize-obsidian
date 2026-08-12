#!/usr/bin/env python3
"""Local transcription + speaker diarization with WhisperX + pyannote.

Outputs a segments JSON:
  [{start_time(ms), end_time(ms), content, speaker, original_speaker}, ...]

The dominant speaker (most talk-time) is labeled with --main-speaker; the rest
become "Speaker 2", "Speaker 3", ... in descending talk-time order.

Diarization requires a Hugging Face token (pyannote gated models). Provide it via
`huggingface-cli login` (recommended) or the HF_TOKEN env var. Pass --no-diarize
for a transcription-only run (no token needed).

Usage:
  diarize.py --audio in.m4a --out segs.json [--model large-v3] [--device cpu]
             [--main-speaker "Speaker 1"] [--min-speakers N --max-speakers M]
"""
import os, sys, json, argparse
from collections import defaultdict

# Ensure Homebrew binaries (ffmpeg/ffprobe, which WhisperX shells out to) are
# found even when this runs as a subprocess with a minimal PATH.
os.environ["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + os.environ.get("PATH", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.environ.get("WHISPER_MODEL", "large-v3"))
    ap.add_argument("--device", default=os.environ.get("DEVICE", "cpu"))
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--language", default="en")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--min-speakers", type=int, default=None)
    ap.add_argument("--max-speakers", type=int, default=None)
    ap.add_argument("--main-speaker", default=os.environ.get("MAIN_SPEAKER", "Speaker 1"))
    # pyannote.audio 4.x resolves diarization through the community-1 model.
    ap.add_argument("--diarize-model",
                    default=os.environ.get("DIARIZE_MODEL",
                                           "pyannote/speaker-diarization-community-1"))
    ap.add_argument("--no-diarize", action="store_true")
    args = ap.parse_args()

    import whisperx

    print(f"[1/4] loading audio: {args.audio}", flush=True)
    audio = whisperx.load_audio(args.audio)             # ffmpeg subprocess -> 16k mono float32

    print(f"[2/4] transcribing (model={args.model}, device={args.device})", flush=True)
    model = whisperx.load_model(
        args.model, args.device, compute_type=args.compute_type, language=args.language
    )
    result = model.transcribe(audio, batch_size=args.batch_size)
    lang = result.get("language", args.language)

    print(f"[3/4] aligning word timestamps (lang={lang})", flush=True)
    try:
        model_a, metadata = whisperx.load_align_model(language_code=lang, device=args.device)
        result = whisperx.align(
            result["segments"], model_a, metadata, audio, args.device,
            return_char_alignments=False,
        )
    except Exception as e:
        print(f"    alignment skipped: {e}", file=sys.stderr, flush=True)

    segments = result["segments"]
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
        print(f"[4/4] diarizing speakers ({args.diarize_model})", flush=True)
        from whisperx.diarize import DiarizationPipeline
        diar = DiarizationPipeline(model_name=args.diarize_model, token=token, device=args.device)
        # Pass the in-memory audio array (avoids torchcodec file decoding, which
        # breaks against FFmpeg >= 8).
        diar_df = diar(audio, min_speakers=args.min_speakers, max_speakers=args.max_speakers)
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
        print("[4/4] diarization skipped (--no-diarize)", flush=True)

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
    print(f"done: wrote {len(out)} segments -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
