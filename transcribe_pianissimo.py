"""Transcribe audio using onnx-asr (Klang Pianissimo-sv or NVIDIA Parakeet TDT ONNX)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def _add_nvidia_dll_dirs() -> None:
    """Expose pip-installed NVIDIA CUDA/cuDNN DLL directories on Windows (CUDA 12 & 13 layouts)."""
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

    parser = argparse.ArgumentParser(description="Transcribe audio with onnx-asr (CUDA 13 venv).")
    parser.add_argument("--audio", type=Path, required=True, help="Path to a 16 kHz mono WAV file.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for .txt/.srt/.json outputs.")
    parser.add_argument("--prefix", default="pianissimo_sv")
    parser.add_argument("--model", default="KlangAI/pianissimo-sv-onnx")
    parser.add_argument("--quantization", default="fp16", choices=["fp32", "fp16", "int8", "int4"])
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu", "auto"])
    parser.add_argument("--providers", nargs="+", default=None, help="Explicit ONNX Runtime execution providers.")
    args = parser.parse_args()

    import onnx_asr
    import onnxruntime as ort
    import soundfile as sf

    available = ort.get_available_providers()
    print(f"Available ORT providers: {available}", flush=True)
    if args.providers is not None:
        providers = args.providers
    elif args.device == "cpu":
        providers = ["CPUExecutionProvider"]
    elif "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    quant = None if args.quantization == "fp32" else args.quantization
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading model: {args.model} (quantization={args.quantization}, providers={providers})", flush=True)
    t0 = time.perf_counter()
    model = onnx_asr.load_model(args.model, quantization=quant, providers=providers)
    vad = onnx_asr.load_vad("silero")
    load_secs = time.perf_counter() - t0
    print(f"Model + VAD ready in {load_secs:.1f}s", flush=True)

    info = sf.info(str(args.audio))
    duration = info.duration
    print(f"Transcribing: {args.audio} ({duration:.1f}s)", flush=True)

    t1 = time.perf_counter()
    segments = []
    for i, seg in enumerate(model.with_vad(vad).recognize(str(args.audio)), start=1):
        text = seg.text.strip()
        if not text:
            continue
        segments.append(
            {
                "id": i,
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": text,
            }
        )
        if i % 50 == 0:
            print(f"  ... {i} segments ({seg.end / 60:.1f} min)", flush=True)

    transcribe_secs = time.perf_counter() - t1
    rtf = duration / transcribe_secs if transcribe_secs > 0 else 0.0
    print(
        f"Done: {len(segments)} segments, audio {duration:.1f}s, "
        f"took {transcribe_secs:.1f}s ({rtf:.1f}x realtime)",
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
                "quantization": args.quantization,
                "providers": providers,
                "duration_seconds": round(float(duration), 3),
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
