"""Unified CLI orchestrator for dual-asr (Whisper + Pianissimo/Parakeet)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

from compare_transcripts import compare_folder
from dual_asr_config import (
    DEFAULT_HF_HOME,
    ONNX_VENV_PYTHON,
    ROOT,
    WHISPER_VENV_PYTHON,
    approx_size,
    ensure_wav_16k,
    get_route,
    is_onnx_cached,
    is_whisper_cached,
    onnx_runtime_name,
    resolve_onnx_repo,
    resolve_whisper_repo,
    whisper_prefix,
    whisper_runtime_name,
    write_proofreading_prompt,
)


def _stream_cmd(
    cmd: list[str],
    env: dict[str, str],
    log: Callable[[str], None],
    register_proc: Callable[[subprocess.Popen | None], None] | None = None,
) -> int:
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    if register_proc:
        register_proc(proc)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            log(line.rstrip("\r\n"))
        return proc.wait()
    finally:
        if register_proc:
            register_proc(None)


def run_pipeline(
    audio: Path,
    out_dir: Path,
    language: str = "sv",
    use_whisper: bool = True,
    use_secondary: bool = True,
    whisper_model: str | None = None,
    secondary_model: str | None = None,
    whisper_device: str = "cuda",
    secondary_device: str = "cuda",
    secondary_quant: str = "fp16",
    beam_size: int = 5,
    prompt: str | None = None,
    vad: bool = True,
    anti_loop: bool = True,
    make_comparison: bool = True,
    make_proofread_prompt: bool = True,
    hf_home: Path | None = None,
    log: Callable[[str], None] = print,
    status: Callable[[str], None] | None = None,
    register_proc: Callable[[subprocess.Popen | None], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> dict:
    def set_status(msg: str) -> None:
        if status:
            status(msg)

    audio = audio.resolve()
    out_dir = out_dir.resolve()
    if not audio.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio}")

    route = get_route(language)
    w_model = resolve_whisper_repo(whisper_model or route.whisper_model)
    w_runtime = whisper_runtime_name(w_model)
    s_model = resolve_onnx_repo(secondary_model) if secondary_model is not None else route.secondary_model
    s_runtime = onnx_runtime_name(s_model) if s_model else None
    s_prefix = route.secondary_prefix if secondary_model is None else "secondary"
    cache_home = (hf_home or DEFAULT_HF_HOME).resolve()

    env = os.environ.copy()
    env["HF_HOME"] = str(cache_home)
    env["PYTHONUTF8"] = "1"
    env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    set_status("Preparing 16 kHz WAV...")
    wav_path = ensure_wav_16k(audio, out_dir, log=log)

    primary_txt: Path | None = None
    secondary_txt: Path | None = None

    if use_whisper:
        if stop_requested and stop_requested():
            return {"cancelled": True}
        if not WHISPER_VENV_PYTHON.is_file():
            raise FileNotFoundError(f"Whisper venv missing: {WHISPER_VENV_PYTHON}. Run setup.ps1 first.")
        cached = is_whisper_cached(w_model, cache_home)
        log(
            f"\n=== Primary: {w_model} "
            f"({'cached' if cached else f'will download {approx_size(w_model)}'}) ==="
        )
        set_status(f"Running {w_model}...")
        w_prefix = whisper_prefix(w_model)
        cmd = [
            str(WHISPER_VENV_PYTHON),
            str(ROOT / "transcribe_kb_whisper.py"),
            "--audio",
            str(wav_path),
            "--out-dir",
            str(out_dir),
            "--prefix",
            w_prefix,
            "--model",
            w_runtime,
            "--language",
            language,
            "--device",
            whisper_device,
            "--beam-size",
            str(beam_size),
        ]
        if prompt:
            cmd.extend(["--prompt", prompt])
        if not vad:
            cmd.append("--no-vad")
        if not anti_loop:
            cmd.append("--condition-on-previous-text")
        rc = _stream_cmd(cmd, env, log, register_proc)
        if stop_requested and stop_requested():
            return {"cancelled": True}
        if rc != 0:
            raise RuntimeError(f"Whisper worker exited with code {rc}")
        primary_txt = out_dir / f"{w_prefix}.txt"

    if use_secondary and s_model:
        if stop_requested and stop_requested():
            return {"cancelled": True}
        if not ONNX_VENV_PYTHON.is_file():
            raise FileNotFoundError(f"ONNX/Pianissimo venv missing: {ONNX_VENV_PYTHON}. Run setup.ps1 first.")
        cached = is_onnx_cached(s_model, secondary_quant, cache_home)
        log(
            f"\n=== Second witness: {s_model} [{secondary_quant}] "
            f"({'cached' if cached else f'will download {approx_size(s_model)}'}) ==="
        )
        set_status(f"Running {s_model}...")
        cmd = [
            str(ONNX_VENV_PYTHON),
            str(ROOT / "transcribe_pianissimo.py"),
            "--audio",
            str(wav_path),
            "--out-dir",
            str(out_dir),
            "--prefix",
            s_prefix,
            "--model",
            s_runtime,
            "--quantization",
            secondary_quant,
            "--device",
            secondary_device,
        ]
        rc = _stream_cmd(cmd, env, log, register_proc)
        if stop_requested and stop_requested():
            return {"cancelled": True}
        if rc != 0:
            raise RuntimeError(f"ONNX worker exited with code {rc}")
        secondary_txt = out_dir / f"{s_prefix}.txt"
    elif use_secondary and not s_model:
        log(f"\n=== Second witness skipped: no default ONNX model configured for language '{language}' ===")

    report_path: Path | None = None
    if make_comparison and (primary_txt or secondary_txt):
        set_status("Generating comparison report...")
        report_text = compare_folder(out_dir)
        report_path = out_dir / "comparison_report.md"
        report_path.write_text(report_text, encoding="utf-8")
        log(f"\n{report_text}")
        log(f"Saved comparison report: {report_path}")

    prompt_path: Path | None = None
    if make_proofread_prompt and (primary_txt or secondary_txt):
        prompt_path = write_proofreading_prompt(
            out_dir,
            primary_txt,
            secondary_txt,
            language=language,
            prompt_hint=prompt,
        )
        log(f"Saved proofreading prompt bundle: {prompt_path}")

    set_status("Done")
    return {
        "cancelled": False,
        "wav": wav_path,
        "primary_txt": primary_txt,
        "secondary_txt": secondary_txt,
        "report": report_path,
        "proofreading_prompt": prompt_path,
        "out_dir": out_dir,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the dual-asr transcription pipeline (Whisper + ONNX).")
    parser.add_argument("audio", type=Path, help="Input audio/video file.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to audio's folder).")
    parser.add_argument("--lang", default="sv", help="ISO language code (e.g. sv, en, de, fr, da) or 'auto'.")
    parser.add_argument("--whisper-model", default=None, help="Override primary faster-whisper model.")
    parser.add_argument("--secondary-model", default=None, help="Override secondary onnx-asr model.")
    parser.add_argument("--no-whisper", action="store_true", help="Skip primary Whisper pass.")
    parser.add_argument("--no-secondary", action="store_true", help="Skip secondary ONNX pass.")
    parser.add_argument("--whisper-device", default="cuda", choices=["cuda", "cpu", "auto"])
    parser.add_argument("--secondary-device", default="cuda", choices=["cuda", "cpu", "auto"])
    parser.add_argument("--quant", default="fp16", choices=["fp32", "fp16", "int8", "int4"])
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--prompt", default=None, help="Initial vocabulary prompt for Whisper.")
    parser.add_argument("--no-vad", action="store_true", help="Disable Silero VAD for Whisper.")
    parser.add_argument("--allow-context-loop", action="store_true", help="Enable condition_on_previous_text.")
    parser.add_argument("--no-compare", action="store_true", help="Skip comparison report.")
    parser.add_argument("--no-proofread-bundle", action="store_true", help="Skip proofreading_prompt.md.")
    args = parser.parse_args()

    out_dir = args.out_dir or args.audio.resolve().parent
    try:
        res = run_pipeline(
            audio=args.audio,
            out_dir=out_dir,
            language=args.lang,
            use_whisper=not args.no_whisper,
            use_secondary=not args.no_secondary,
            whisper_model=args.whisper_model,
            secondary_model=args.secondary_model,
            whisper_device=args.whisper_device,
            secondary_device=args.secondary_device,
            secondary_quant=args.quant,
            beam_size=args.beam_size,
            prompt=args.prompt,
            vad=not args.no_vad,
            anti_loop=not args.allow_context_loop,
            make_comparison=not args.no_compare,
            make_proofread_prompt=not args.no_proofread_bundle,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    if res.get("cancelled"):
        sys.exit(130)


if __name__ == "__main__":
    main()
