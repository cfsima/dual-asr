"""Shared model routing, cache inspection, and audio preparation for dual-asr."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_HF_HOME = ROOT / ".cache" / "hf"
WHISPER_VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
ONNX_VENV_PYTHON = ROOT / ".venv-pianissimo" / "Scripts" / "python.exe"

# Approximate download sizes shown in the GUI/CLI before first-time downloads.
APPROX_MODEL_SIZES: dict[str, str] = {
    "KBLab/kb-whisper-large": "~3.1 GB",
    "large-v3": "~3.1 GB",
    "large-v3-turbo": "~1.6 GB",
    "medium": "~1.5 GB",
    "KlangAI/pianissimo-sv-onnx": "~1.3 GB (fp16) / ~660 MB (int8)",
    "nemo-parakeet-tdt-0.6b-v3": "~1.3 GB (fp16) / ~660 MB (int8)",
    "nemo-parakeet-tdt-0.6b-v2": "~1.3 GB (fp16) / ~660 MB (int8)",
}

# Whisper model aliases -> Hugging Face repo IDs used by faster-whisper.
WHISPER_REPO_MAP: dict[str, str] = {
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "medium": "Systran/faster-whisper-medium",
}

# onnx-asr model aliases -> Hugging Face repo IDs for cache detection.
ONNX_REPO_MAP: dict[str, str] = {
    "KlangAI/pianissimo-sv-onnx": "KlangAI/pianissimo-sv-onnx",
    "nemo-parakeet-tdt-0.6b-v3": "istupakov/parakeet-tdt-0.6b-v3-onnx",
    "nemo-parakeet-tdt-0.6b-v2": "istupakov/parakeet-tdt-0.6b-v2-onnx",
}


@dataclass(frozen=True)
class LanguageRoute:
    code: str
    label: str
    whisper_model: str
    secondary_model: str | None
    secondary_prefix: str
    secondary_label: str


# Supported language presets. Swedish uses the dedicated KB-Whisper + Pianissimo pair;
# major European languages pair Whisper with Parakeet TDT v3 (or v2 for English).
LANGUAGE_ROUTES: dict[str, LanguageRoute] = {
    "auto": LanguageRoute("auto", "Auto-detect", "large-v3", None, "secondary", "None (auto mode)"),
    "sv": LanguageRoute(
        "sv",
        "Swedish (sv)",
        "KBLab/kb-whisper-large",
        "KlangAI/pianissimo-sv-onnx",
        "pianissimo_sv",
        "Pianissimo-sv (ONNX)",
    ),
    "en": LanguageRoute(
        "en",
        "English (en)",
        "large-v3-turbo",
        "nemo-parakeet-tdt-0.6b-v2",
        "parakeet_en",
        "Parakeet TDT v2 (ONNX)",
    ),
    "da": LanguageRoute("da", "Danish (da)", "large-v3", "nemo-parakeet-tdt-0.6b-v3", "parakeet_v3", "Parakeet TDT v3 (ONNX)"),
    "de": LanguageRoute("de", "German (de)", "large-v3", "nemo-parakeet-tdt-0.6b-v3", "parakeet_v3", "Parakeet TDT v3 (ONNX)"),
    "es": LanguageRoute("es", "Spanish (es)", "large-v3", "nemo-parakeet-tdt-0.6b-v3", "parakeet_v3", "Parakeet TDT v3 (ONNX)"),
    "fi": LanguageRoute("fi", "Finnish (fi)", "large-v3", "nemo-parakeet-tdt-0.6b-v3", "parakeet_v3", "Parakeet TDT v3 (ONNX)"),
    "fr": LanguageRoute("fr", "French (fr)", "large-v3", "nemo-parakeet-tdt-0.6b-v3", "parakeet_v3", "Parakeet TDT v3 (ONNX)"),
    "it": LanguageRoute("it", "Italian (it)", "large-v3", "nemo-parakeet-tdt-0.6b-v3", "parakeet_v3", "Parakeet TDT v3 (ONNX)"),
    "nl": LanguageRoute("nl", "Dutch (nl)", "large-v3", "nemo-parakeet-tdt-0.6b-v3", "parakeet_v3", "Parakeet TDT v3 (ONNX)"),
    "pl": LanguageRoute("pl", "Polish (pl)", "large-v3", "nemo-parakeet-tdt-0.6b-v3", "parakeet_v3", "Parakeet TDT v3 (ONNX)"),
    "pt": LanguageRoute("pt", "Portuguese (pt)", "large-v3", "nemo-parakeet-tdt-0.6b-v3", "parakeet_v3", "Parakeet TDT v3 (ONNX)"),
    "nb": LanguageRoute("nb", "Norwegian Bokmål (nb)", "large-v3", None, "secondary", "None (ONNX pending)"),
    "nn": LanguageRoute("nn", "Norwegian Nynorsk (nn)", "large-v3", None, "secondary", "None (ONNX pending)"),
}


def get_route(lang_code: str) -> LanguageRoute:
    if lang_code in LANGUAGE_ROUTES:
        return LANGUAGE_ROUTES[lang_code]
    return LanguageRoute(lang_code, f"Other ({lang_code})", "large-v3", None, "secondary", "None")


def hf_home_path(override: Path | None = None) -> Path:
    if override is not None:
        return override
    env = os.environ.get("HF_HOME")
    return Path(env) if env else DEFAULT_HF_HOME


def _repo_cache_dir(base: Path, repo_id: str) -> Path:
    return base / f"models--{repo_id.replace('/', '--')}"


def is_whisper_cached(model_id: str, hf_home: Path | None = None) -> bool:
    repo_id = WHISPER_REPO_MAP.get(model_id, model_id)
    cache_dir = _repo_cache_dir(hf_home_path(hf_home) / "faster-whisper", repo_id)
    if not cache_dir.is_dir():
        return False
    return any(cache_dir.glob("snapshots/*/model.bin"))


def is_onnx_cached(model_id: str, quantization: str = "fp16", hf_home: Path | None = None) -> bool:
    repo_id = ONNX_REPO_MAP.get(model_id, model_id)
    cache_dir = _repo_cache_dir(hf_home_path(hf_home) / "hub", repo_id)
    if not cache_dir.is_dir():
        return False
    suffix = {
        "fp32": "encoder-model.onnx",
        "fp16": "encoder-model.fp16.onnx",
        "int8": "encoder-model.int8.onnx",
        "int4": "encoder-model.int4.onnx",
    }.get(quantization, "encoder-model.fp16.onnx")
    return any(cache_dir.glob(f"snapshots/*/{suffix}"))


def whisper_prefix(model_id: str) -> str:
    if "kb-whisper" in model_id.lower():
        return "kb_whisper_large"
    safe = model_id.lower().replace("/", "_").replace("-", "_")
    return f"whisper_{safe}"


def approx_size(model_id: str) -> str:
    return APPROX_MODEL_SIZES.get(model_id, "varies")


def probe_wav_16k_mono(audio_path: Path) -> bool:
    """Return True if audio_path is already a 16 kHz mono PCM WAV."""
    if audio_path.suffix.lower() != ".wav":
        return False
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_streams",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
        if not streams:
            return False
        s = streams[0]
        return s.get("sample_rate") == "16000" and s.get("channels") == 1 and str(s.get("codec_name", "")).startswith("pcm_")
    except Exception:
        return False


def ensure_wav_16k(audio_path: Path, out_dir: Path, log=print) -> Path:
    """Convert any audio/video file to 16 kHz mono PCM WAV using ffmpeg if needed."""
    audio_path = audio_path.resolve()
    if probe_wav_16k_mono(audio_path):
        log(f"Audio is already 16 kHz mono WAV: {audio_path.name}")
        return audio_path

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{audio_path.stem}_16k.wav"
    if target.is_file() and target.stat().st_mtime >= audio_path.stat().st_mtime and probe_wav_16k_mono(target):
        log(f"Reusing existing converted WAV: {target.name}")
        return target

    log(f"Converting to 16 kHz mono WAV via ffmpeg -> {target.name}")
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(audio_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(target),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (code {proc.returncode}):\n{proc.stderr[-1000:]}")
    return target


def write_proofreading_prompt(
    out_dir: Path,
    primary_txt: Path | None,
    secondary_txt: Path | None,
    language: str,
    prompt_hint: str | None = None,
) -> Path:
    """Write a ready-to-paste conservative proofreading prompt bundling both ASR outputs."""
    parts = [
        "# Proofreading Request",
        "",
        f"Language: `{language}`",
        "",
        "Please perform a **conservative proofreading pass** on the primary transcript below.",
        "- Keep the speaker's authentic wording, jokes, pauses, and spoken style — do **not** paraphrase or summarize.",
        "- Use the secondary transcript (from a different ASR architecture) as an independent cross-check to resolve misheard words, idioms, and proper nouns.",
        "- Add clean paragraph breaks and speaker dashes (`–`) only where a turn change is clear.",
        "- Mark genuinely uncertain words or names with `[?]` instead of guessing.",
        "- Also list a short changelog of notable fixes and `[?]` spots worth an ear-check.",
    ]
    if prompt_hint:
        parts.extend(["", f"Domain / vocabulary hint: {prompt_hint}"])
    if primary_txt and primary_txt.is_file():
        parts.extend(
            [
                "",
                f"## Primary Transcript (`{primary_txt.name}`)",
                "",
                primary_txt.read_text(encoding="utf-8").strip(),
            ]
        )
    if secondary_txt and secondary_txt.is_file():
        parts.extend(
            [
                "",
                f"## Secondary Transcript (`{secondary_txt.name}`)",
                "",
                secondary_txt.read_text(encoding="utf-8").strip(),
            ]
        )
    out_path = out_dir / "proofreading_prompt.md"
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return out_path
