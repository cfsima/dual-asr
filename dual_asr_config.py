"""Shared model routing, model metadata, cache inspection, and audio preparation for dual-asr."""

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


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    display_name: str
    engine: str  # "faster-whisper" or "onnx-asr"
    runtime_name: str  # Identifier passed directly to faster-whisper / onnx-asr
    developer: str
    architecture: str
    languages: str
    size_label: str
    summary: str
    notes: str


# Explicit Hugging Face repository IDs as canonical keys so UI/docs never show ambiguous short names.
MODEL_SPECS: dict[str, ModelSpec] = {
    "KBLab/kb-whisper-large": ModelSpec(
        repo_id="KBLab/kb-whisper-large",
        display_name="KB-Whisper Large (Swedish)",
        engine="faster-whisper",
        runtime_name="KBLab/kb-whisper-large",
        developer="KBLab (National Library of Sweden)",
        architecture="Whisper large-v3 fine-tune (CTranslate2)",
        languages="Swedish (sv)",
        size_label="~3.1 GB (CT2 model.bin)",
        summary="Best overall accuracy for Swedish speech — fine-tuned on 50,000+ hours of Swedish audio.",
        notes="Official KBLab CTranslate2 checkpoint. Pair with VAD and anti-looping on noisy recordings.",
    ),
    "Systran/faster-whisper-large-v3": ModelSpec(
        repo_id="Systran/faster-whisper-large-v3",
        display_name="Whisper large-v3 (OpenAI, CT2)",
        engine="faster-whisper",
        runtime_name="large-v3",
        developer="OpenAI (converted by Systran)",
        architecture="Whisper large-v3 (CTranslate2)",
        languages="~99 languages + auto-detect",
        size_label="~3.1 GB (CT2)",
        summary="Strongest general-purpose multilingual Whisper checkpoint for non-Swedish audio.",
        notes="Use this when language is auto-detect, Norwegian, Danish, German, French, etc.",
    ),
    "mobiuslabsgmbh/faster-whisper-large-v3-turbo": ModelSpec(
        repo_id="mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        display_name="Whisper large-v3-turbo (OpenAI, CT2)",
        engine="faster-whisper",
        runtime_name="large-v3-turbo",
        developer="OpenAI (converted by mobiuslabsgmbh)",
        architecture="Whisper large-v3-turbo (pruned decoder, CT2)",
        languages="~99 languages (strongest on English & major EU languages)",
        size_label="~1.6 GB (CT2)",
        summary="Much faster and smaller than large-v3 with near-identical quality on English.",
        notes="Default primary model for English; can be slower/weaker than KB-Whisper on Swedish.",
    ),
    "Systran/faster-whisper-medium": ModelSpec(
        repo_id="Systran/faster-whisper-medium",
        display_name="Whisper medium (OpenAI, CT2)",
        engine="faster-whisper",
        runtime_name="medium",
        developer="OpenAI (converted by Systran)",
        architecture="Whisper medium (CTranslate2)",
        languages="~99 languages",
        size_label="~1.5 GB (CT2)",
        summary="Lighter multilingual Whisper baseline — mainly useful on lower-VRAM/CPU machines.",
        notes="Significantly weaker than KB-Whisper Large on Swedish idioms and proper nouns.",
    ),
    "KlangAI/pianissimo-sv-onnx": ModelSpec(
        repo_id="KlangAI/pianissimo-sv-onnx",
        display_name="Klang Pianissimo-sv (ONNX)",
        engine="onnx-asr",
        runtime_name="KlangAI/pianissimo-sv-onnx",
        developer="Klang AI",
        architecture="FastConformer-TDT (~600M, fine-tuned from NVIDIA Parakeet v3)",
        languages="Swedish (sv)",
        size_label="~1.28 GB (fp16) / ~660 MB (int8) / ~515 MB (int4) / ~2.56 GB (fp32)",
        summary="Blazing-fast non-Whisper Swedish model (~71× realtime on RTX 3090); avoids Whisper repetition loops.",
        notes="Ideal second witness alongside KB-Whisper Large. Runs in .venv-pianissimo (CUDA 13 ONNX Runtime).",
    ),
    "istupakov/parakeet-tdt-0.6b-v3-onnx": ModelSpec(
        repo_id="istupakov/parakeet-tdt-0.6b-v3-onnx",
        display_name="NVIDIA Parakeet TDT 0.6B v3 (ONNX)",
        engine="onnx-asr",
        runtime_name="nemo-parakeet-tdt-0.6b-v3",
        developer="NVIDIA (ONNX export by istupakov)",
        architecture="FastConformer-TDT (~600M)",
        languages="25 European languages (da, de, es, fi, fr, it, nl, pl, pt, sv, ...)",
        size_label="~1.3 GB (fp16) / ~660 MB (int8)",
        summary="Very fast non-Whisper European ASR model for cross-checking Whisper outputs.",
        notes="Runs in .venv-pianissimo (CUDA 13). For Swedish, prefer KlangAI/pianissimo-sv-onnx instead.",
    ),
    "istupakov/parakeet-tdt-0.6b-v2-onnx": ModelSpec(
        repo_id="istupakov/parakeet-tdt-0.6b-v2-onnx",
        display_name="NVIDIA Parakeet TDT 0.6B v2 (ONNX)",
        engine="onnx-asr",
        runtime_name="nemo-parakeet-tdt-0.6b-v2",
        developer="NVIDIA (ONNX export by istupakov)",
        architecture="FastConformer-TDT (~600M)",
        languages="English (en)",
        size_label="~1.3 GB (fp16) / ~660 MB (int8)",
        summary="Fast, accurate English-focused FastConformer-TDT model.",
        notes="Default second witness for English alongside Whisper large-v3-turbo.",
    ),
}

# Short-name aliases kept for CLI convenience / backward compatibility.
WHISPER_ALIASES: dict[str, str] = {
    "kb-whisper-large": "KBLab/kb-whisper-large",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "medium": "Systran/faster-whisper-medium",
}

ONNX_ALIASES: dict[str, str] = {
    "pianissimo-sv": "KlangAI/pianissimo-sv-onnx",
    "nemo-parakeet-tdt-0.6b-v3": "istupakov/parakeet-tdt-0.6b-v3-onnx",
    "nemo-parakeet-tdt-0.6b-v2": "istupakov/parakeet-tdt-0.6b-v2-onnx",
}

# Convenience maps with explicit repo IDs.
WHISPER_MODEL_CHOICES: list[str] = [
    "KBLab/kb-whisper-large",
    "Systran/faster-whisper-large-v3",
    "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "Systran/faster-whisper-medium",
]

APPROX_MODEL_SIZES: dict[str, str] = {repo_id: spec.size_label for repo_id, spec in MODEL_SPECS.items()}

# Precision / quantization options for onnx-asr models (Pianissimo-sv & Parakeet TDT).
ONNX_QUANT_INFO: dict[str, tuple[str, str]] = {
    "fp16": (
        "16-bit float (~1.28 GB)",
        "Best for GPU (CUDA). Nearly identical accuracy to fp32 at half the download size.",
    ),
    "int8": (
        "8-bit integer (~660 MB)",
        "Best for CPU. ~2× faster than fp16 on CPU with very small accuracy loss (typically ~0.1–0.2% WER).",
    ),
    "int4": (
        "4-bit integer (~515 MB)",
        "Smallest download and memory footprint for tight hardware; slightly lower accuracy and often slower than int8 on CPU.",
    ),
    "fp32": (
        "32-bit float (~2.56 GB)",
        "Full reference precision. Highest memory/download size and slowest on CPU; rarely needed over fp16.",
    ),
}


@dataclass(frozen=True)
class LanguageRoute:
    code: str
    label: str
    whisper_model: str
    secondary_model: str | None
    secondary_prefix: str
    secondary_label: str


LANGUAGE_ROUTES: dict[str, LanguageRoute] = {
    "auto": LanguageRoute(
        "auto", "Auto-detect", "Systran/faster-whisper-large-v3", None, "secondary", "None (auto mode)"
    ),
    "sv": LanguageRoute(
        "sv",
        "Swedish (sv)",
        "KBLab/kb-whisper-large",
        "KlangAI/pianissimo-sv-onnx",
        "pianissimo_sv",
        "KlangAI/pianissimo-sv-onnx",
    ),
    "en": LanguageRoute(
        "en",
        "English (en)",
        "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "istupakov/parakeet-tdt-0.6b-v2-onnx",
        "parakeet_en",
        "istupakov/parakeet-tdt-0.6b-v2-onnx",
    ),
    "da": LanguageRoute(
        "da", "Danish (da)", "Systran/faster-whisper-large-v3", "istupakov/parakeet-tdt-0.6b-v3-onnx", "parakeet_v3", "istupakov/parakeet-tdt-0.6b-v3-onnx"
    ),
    "de": LanguageRoute(
        "de", "German (de)", "Systran/faster-whisper-large-v3", "istupakov/parakeet-tdt-0.6b-v3-onnx", "parakeet_v3", "istupakov/parakeet-tdt-0.6b-v3-onnx"
    ),
    "es": LanguageRoute(
        "es", "Spanish (es)", "Systran/faster-whisper-large-v3", "istupakov/parakeet-tdt-0.6b-v3-onnx", "parakeet_v3", "istupakov/parakeet-tdt-0.6b-v3-onnx"
    ),
    "fi": LanguageRoute(
        "fi", "Finnish (fi)", "Systran/faster-whisper-large-v3", "istupakov/parakeet-tdt-0.6b-v3-onnx", "parakeet_v3", "istupakov/parakeet-tdt-0.6b-v3-onnx"
    ),
    "fr": LanguageRoute(
        "fr", "French (fr)", "Systran/faster-whisper-large-v3", "istupakov/parakeet-tdt-0.6b-v3-onnx", "parakeet_v3", "istupakov/parakeet-tdt-0.6b-v3-onnx"
    ),
    "it": LanguageRoute(
        "it", "Italian (it)", "Systran/faster-whisper-large-v3", "istupakov/parakeet-tdt-0.6b-v3-onnx", "parakeet_v3", "istupakov/parakeet-tdt-0.6b-v3-onnx"
    ),
    "nl": LanguageRoute(
        "nl", "Dutch (nl)", "Systran/faster-whisper-large-v3", "istupakov/parakeet-tdt-0.6b-v3-onnx", "parakeet_v3", "istupakov/parakeet-tdt-0.6b-v3-onnx"
    ),
    "pl": LanguageRoute(
        "pl", "Polish (pl)", "Systran/faster-whisper-large-v3", "istupakov/parakeet-tdt-0.6b-v3-onnx", "parakeet_v3", "istupakov/parakeet-tdt-0.6b-v3-onnx"
    ),
    "pt": LanguageRoute(
        "pt", "Portuguese (pt)", "Systran/faster-whisper-large-v3", "istupakov/parakeet-tdt-0.6b-v3-onnx", "parakeet_v3", "istupakov/parakeet-tdt-0.6b-v3-onnx"
    ),
    "nb": LanguageRoute(
        "nb", "Norwegian Bokmål (nb)", "Systran/faster-whisper-large-v3", None, "secondary", "None (ONNX pending)"
    ),
    "nn": LanguageRoute(
        "nn", "Norwegian Nynorsk (nn)", "Systran/faster-whisper-large-v3", None, "secondary", "None (ONNX pending)"
    ),
}


def resolve_whisper_repo(model_id: str) -> str:
    return WHISPER_ALIASES.get(model_id.lower(), model_id)


def resolve_onnx_repo(model_id: str) -> str:
    return ONNX_ALIASES.get(model_id.lower(), model_id)


def whisper_runtime_name(model_id: str) -> str:
    repo = resolve_whisper_repo(model_id)
    spec = MODEL_SPECS.get(repo)
    return spec.runtime_name if spec else repo


def onnx_runtime_name(model_id: str) -> str:
    repo = resolve_onnx_repo(model_id)
    spec = MODEL_SPECS.get(repo)
    return spec.runtime_name if spec else repo


def get_model_spec(model_id: str) -> ModelSpec | None:
    if model_id in MODEL_SPECS:
        return MODEL_SPECS[model_id]
    w_repo = resolve_whisper_repo(model_id)
    if w_repo in MODEL_SPECS:
        return MODEL_SPECS[w_repo]
    o_repo = resolve_onnx_repo(model_id)
    return MODEL_SPECS.get(o_repo)


def get_route(lang_code: str) -> LanguageRoute:
    if lang_code in LANGUAGE_ROUTES:
        return LANGUAGE_ROUTES[lang_code]
    return LanguageRoute(lang_code, f"Other ({lang_code})", "Systran/faster-whisper-large-v3", None, "secondary", "None")


def hf_home_path(override: Path | None = None) -> Path:
    if override is not None:
        return override
    env = os.environ.get("HF_HOME")
    return Path(env) if env else DEFAULT_HF_HOME


def _repo_cache_dir(base: Path, repo_id: str) -> Path:
    return base / f"models--{repo_id.replace('/', '--')}"


def is_whisper_cached(model_id: str, hf_home: Path | None = None) -> bool:
    repo_id = resolve_whisper_repo(model_id)
    cache_dir = _repo_cache_dir(hf_home_path(hf_home) / "faster-whisper", repo_id)
    if not cache_dir.is_dir():
        return False
    return any(cache_dir.glob("snapshots/*/model.bin"))


def is_onnx_cached(model_id: str, quantization: str = "fp16", hf_home: Path | None = None) -> bool:
    repo_id = resolve_onnx_repo(model_id)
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
    repo = resolve_whisper_repo(model_id).lower()
    if "kb-whisper" in repo:
        return "kb_whisper_large"
    if "large-v3-turbo" in repo:
        return "whisper_large_v3_turbo"
    if "large-v3" in repo:
        return "whisper_large_v3"
    if "medium" in repo:
        return "whisper_medium"
    safe = repo.replace("/", "_").replace("-", "_")
    return f"whisper_{safe}"


def approx_size(model_id: str) -> str:
    spec = get_model_spec(model_id)
    return spec.size_label if spec else "varies"


def model_hf_url(model_id: str) -> str:
    spec = get_model_spec(model_id)
    repo = spec.repo_id if spec else model_id
    return f"https://huggingface.co/{repo}"


def probe_wav_16k_mono(audio_path: Path) -> bool:
    """Return True if audio_path is already a 16 kHz mono PCM WAV."""
    if audio_path.suffix.lower() != ".wav":
        return False
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(audio_path)],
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
        parts.extend(["", f"## Primary Transcript (`{primary_txt.name}`)", "", primary_txt.read_text(encoding="utf-8").strip()])
    if secondary_txt and secondary_txt.is_file():
        parts.extend(["", f"## Secondary Transcript (`{secondary_txt.name}`)", "", secondary_txt.read_text(encoding="utf-8").strip()])
    out_path = out_dir / "proofreading_prompt.md"
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return out_path
