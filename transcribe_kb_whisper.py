"""Transcribe audio using faster-whisper (KB-Whisper-large or any Whisper model)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def _add_nvidia_dll_dirs() -> None:
    """Expose pip-installed NVIDIA CUDA/cuDNN DLL directories on Windows."""
    if os.name != "nt":
        return
    nvidia_dir = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not nvidia_dir.is_dir():
        return
    bin_dirs = sorted({str(p.parent) for p in nvidia_dir.rglob("*.dll")})
    if bin_dirs:
        os.environ["PATH"] = os.pathsep.join(bin_dirs + [os.environ.get("PATH", "")])
        for d in bin_dirs:
            try:
                os.add_dll_directory(d)
            except OSError:
                pass


def fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, round(seconds * 1000))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def main() -> None:
    root = Path(__file__).resolve().parent
    os.environ.setdefault("HF_HOME", str(root / ".cache" / "hf"))
    _add_nvidia_dll_dirs()

    parser = argparse.ArgumentParser(description="Transcribe audio with faster-whisper (CUDA 12 venv).")
    parser.add_argument("--audio", type=Path, required=True, help="Path to a 16 kHz mono WAV file.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for .txt/.srt/.json outputs.")
    parser.add_argument("--prefix", default="kb_whisper_large")
    parser.add_argument("--model", default="KBLab/kb-whisper-large")
    parser.add_argument("--language", default="sv", help="ISO language code, or 'auto' for auto-detection.")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu", "auto"])
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--prompt", default=None, help="Optional initial prompt with domain names/terms.")
    parser.add_argument("--no-vad", action="store_true", help="Disable Silero VAD filtering.")
    parser.add_argument(
        "--condition-on-previous-text",
        action="store_true",
        help="Carry previous text as context (off by default to prevent repetition loops).",
    )
    args = parser.parse_args()

    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel

    args.out_dir.mkdir(parents=True, exist_ok=True)
    compute_type = args.compute_type
    if args.device == "cpu" and compute_type == "float16":
        compute_type = "int8"

    print(f"Loading model: {args.model} ({args.device}, {compute_type})", flush=True)
    t0 = time.perf_counter()
    model = WhisperModel(
        args.model,
        device=args.device,
        compute_type=compute_type,
        download_root=str(Path(os.environ["HF_HOME"]) / "faster-whisper"),
    )
    load_secs = time.perf_counter() - t0
    print(f"Model ready in {load_secs:.1f}s", flush=True)

    print(f"Loading audio: {args.audio}", flush=True)
    audio, sr = sf.read(str(args.audio), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz WAV input, got {sr} Hz: {args.audio}")

    lang = None if not args.language or args.language.lower() == "auto" else args.language
    print(f"Transcribing ({len(audio) / sr:.1f}s, language={lang or 'auto'})...", flush=True)
    t1 = time.perf_counter()
    segments_iter, info = model.transcribe(
        np.ascontiguousarray(audio, dtype=np.float32),
        language=lang,
        beam_size=args.beam_size,
        vad_filter=not args.no_vad,
        vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=args.condition_on_previous_text,
        initial_prompt=args.prompt or None,
        word_timestamps=False,
    )

    segments = []
    for i, seg in enumerate(segments_iter, start=1):
        text = seg.text.strip()
        if not text:
            continue
        segments.append(
            {
                "id": i,
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": text,
                "avg_logprob": round(float(seg.avg_logprob), 4),
                "no_speech_prob": round(float(seg.no_speech_prob), 4),
                "compression_ratio": round(float(seg.compression_ratio), 4),
            }
        )
        if i % 50 == 0:
            print(f"  ... {i} segments ({seg.end / 60:.1f} min)", flush=True)

    transcribe_secs = time.perf_counter() - t1
    rtf = info.duration / transcribe_secs if transcribe_secs > 0 else 0.0
    print(
        f"Done: {len(segments)} segments, detected={info.language} ({info.language_probability:.2f}), "
        f"audio {info.duration:.1f}s, took {transcribe_secs:.1f}s ({rtf:.1f}x realtime)",
        flush=True,
    )

    txt_path = args.out_dir / f"{args.prefix}.txt"
    srt_path = args.out_dir / f"{args.prefix}.srt"
    json_path = args.out_dir / f"{args.prefix}.json"

    txt_path.write_text("\n".join(s["text"] for s in segments) + "\n", encoding="utf-8")
    srt_blocks = [
        f"{idx}\n{fmt_srt_time(s['start'])} --> {fmt_srt_time(s['end'])}\n{s['text']}"
        for idx, s in enumerate(segments, start=1)
    ]
    srt_path.write_text("\n\n".join(srt_blocks) + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "device": args.device,
                "compute_type": compute_type,
                "beam_size": args.beam_size,
                "vad_filter": not args.no_vad,
                "condition_on_previous_text": args.condition_on_previous_text,
                "initial_prompt": args.prompt,
                "language": info.language,
                "language_probability": round(float(info.language_probability), 4),
                "duration_seconds": round(float(info.duration), 3),
                "load_seconds": round(load_secs, 3),
                "transcribe_seconds": round(transcribe_secs, 3),
                "rtfx": round(rtf, 2),
                "segment_count": len(segments),
                "segments": segments,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved: {txt_path.name}, {srt_path.name}, {json_path.name}", flush=True)


if __name__ == "__main__":
    main()
