"""Optional chunked LLM proofreading for dual-asr (Ollama or OpenAI-compatible servers).

Uses Python stdlib only (urllib.request) — no extra packages required.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from export_proofread_srt import align_and_export


@dataclass(frozen=True)
class LLMBackendSpec:
    key: str
    label: str
    default_url: str
    notes: str


LLM_BACKENDS: dict[str, LLMBackendSpec] = {
    "ollama": LLMBackendSpec(
        key="ollama",
        label="Ollama (native API)",
        default_url="http://localhost:11434",
        notes="Supports listing installed models (/api/tags) and pulling models on demand (/api/pull).",
    ),
    "openai": LLMBackendSpec(
        key="openai",
        label="OpenAI-compatible (llama.cpp / LM Studio / vLLM)",
        default_url="http://localhost:8080/v1",
        notes="Works with llama-server (http://localhost:8080/v1), LM Studio (http://localhost:1234/v1), vLLM, or hosted APIs.",
    ),
}


@dataclass(frozen=True)
class LLMModelSpec:
    model_id: str
    display_name: str
    developer: str
    vram_tier: str
    size_label: str
    summary: str
    notes: str


# General, language-agnostic recommendations spanning low-VRAM laptops to 24 GB+ GPUs.
# Any custom Ollama tag or server model name can also be typed directly into the model field.
LLM_MODEL_SPECS: dict[str, LLMModelSpec] = {
    "llama3.2:3b": LLMModelSpec(
        model_id="llama3.2:3b",
        display_name="Llama 3.2 3B",
        developer="Meta",
        vram_tier="4 GB VRAM / CPU",
        size_label="~2.0 GB (Q4)",
        summary="Ultra-lightweight option for basic punctuation and obvious typo cleanup on low-memory systems or CPU.",
        notes="Best kept to short chunks (3–4 min) and conservative instructions; weaker on rare proper nouns.",
    ),
    "qwen3.5:4b": LLMModelSpec(
        model_id="qwen3.5:4b",
        display_name="Qwen 3.5 4B",
        developer="Alibaba (Qwen)",
        vram_tier="6–8 GB VRAM",
        size_label="~3.3 GB (Q4)",
        summary="Strongest compact multilingual editor for entry-level GPUs and laptops.",
        notes="Follows strict proofreading rules well while leaving plenty of VRAM for context.",
    ),
    "gemma3:4b": LLMModelSpec(
        model_id="gemma3:4b",
        display_name="Gemma 3 4B",
        developer="Google",
        vram_tier="6–8 GB VRAM",
        size_label="~3.3 GB (Q4)",
        summary="Fast, lightweight alternative with clean sentence flow on 6–8 GB GPUs.",
        notes="Good general-purpose choice when speed and low footprint matter most.",
    ),
    "qwen3:8b": LLMModelSpec(
        model_id="qwen3:8b",
        display_name="Qwen 3 8B",
        developer="Alibaba (Qwen)",
        vram_tier="8–10 GB VRAM",
        size_label="~5.2 GB (Q4)",
        summary="Balanced 8B model with reliable multilingual grammar and low memory overhead.",
        notes="Comfortable fit on 8 GB cards with short-to-medium chunks.",
    ),
    "qwen3.5:9b": LLMModelSpec(
        model_id="qwen3.5:9b",
        display_name="Qwen 3.5 9B",
        developer="Alibaba (Qwen)",
        vram_tier="10–12 GB VRAM",
        size_label="~6.6 GB (Q4)",
        summary="Recommended 12 GB sweet spot — clear step up in grammar, punctuation, and dual-transcript reconciliation.",
        notes="Leaves ample headroom for context caching on 12 GB cards.",
    ),
    "gemma4:12b": LLMModelSpec(
        model_id="gemma4:12b",
        display_name="Gemma 4 12B",
        developer="Google",
        vram_tier="12–16 GB VRAM",
        size_label="~8.0 GB (Q4)",
        summary="Strong mid-tier option with natural phrasing, dependable instruction adherence, and generous context room.",
        notes="Great daily driver on 16 GB GPUs or unified-memory laptops.",
    ),
    "mistral-small": LLMModelSpec(
        model_id="mistral-small",
        display_name="Mistral Small (24B tier)",
        developer="Mistral AI",
        vram_tier="20–24 GB VRAM",
        size_label="~14–16 GB (Q4)",
        summary="Strong editorial polish and natural European-language cadence across general prose.",
        notes="Works well when you want clean readability without drifting from spoken meaning.",
    ),
    "qwen3.8:27b": LLMModelSpec(
        model_id="qwen3.8:27b",
        display_name="Qwen 3.8 27B (Dense)",
        developer="Alibaba (Qwen)",
        vram_tier="24 GB VRAM",
        size_label="~17–18 GB (Q4)",
        summary="Top dense all-rounder for 24 GB GPUs — excels at catching subtle errors and reconciling two ASR outputs.",
        notes="Leaves several GB of VRAM headroom for KV cache when running 5–8 minute chunks.",
    ),
    "qwen3.6:35b-a3b": LLMModelSpec(
        model_id="qwen3.6:35b-a3b",
        display_name="Qwen 3.6 35B-A3B (MoE)",
        developer="Alibaba (Qwen)",
        vram_tier="24+ GB VRAM",
        size_label="~20 GB (Q4)",
        summary="Fast Mixture-of-Experts model with high accuracy and quick token generation for long transcripts.",
        notes="Tighter KV-cache headroom on 24 GB cards; prefer 4–5 minute chunks to stay fully in VRAM.",
    ),
}

LLM_MODEL_CHOICES: list[str] = list(LLM_MODEL_SPECS.keys())

DEFAULT_SYSTEM_PROMPT = (
    "You are a careful, conservative transcript proofreader. "
    "Given a primary speech-to-text transcript (and optionally a secondary transcript from a different ASR model "
    "covering the same time span), produce ONLY the cleaned transcript text for that section.\n"
    "Rules:\n"
    "- Preserve the speaker's authentic wording, filler jokes, idioms, and meaning. Do NOT paraphrase, condense, or summarize.\n"
    "- Fix clear ASR mishearings, spelling/compound errors, punctuation, and capitalization.\n"
    "- Cross-check the secondary transcript to resolve ambiguous words and proper nouns.\n"
    "- Add clean paragraph breaks and speaker dashes (–) only where a clear turn change occurs.\n"
    "- Mark genuinely uncertain words or names with [?] rather than guessing.\n"
    "- Output ONLY the proofread transcript text — no preamble, no commentary, no markdown fences."
)


def _norm_base_url(url: str) -> str:
    return url.strip().rstrip("/")


def _openai_endpoint(base_url: str, path: str) -> str:
    base = _norm_base_url(base_url)
    # Handle both 'http://localhost:8080/v1' and 'http://localhost:8080'.
    if base.endswith("/v1"):
        return f"{base}{path}"
    return f"{base}/v1{path}"


def _auth_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    key = (api_key or os.environ.get("OPENAI_API_KEY") or "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:400]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not connect to {url}: {exc.reason}") from exc


def list_models(
    backend: str,
    base_url: str,
    api_key: str | None = None,
    timeout: float = 5.0,
) -> list[str]:
    """Query an Ollama or OpenAI-compatible server for available model IDs."""
    if backend == "ollama":
        data = _http_json(f"{_norm_base_url(base_url)}/api/tags", timeout=timeout)
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        return sorted(models)
    if backend == "openai":
        data = _http_json(
            _openai_endpoint(base_url, "/models"),
            headers=_auth_headers(api_key),
            timeout=timeout,
        )
        models = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
        return sorted(models)
    raise ValueError(f"Unsupported LLM backend: {backend}")


def pull_ollama_model(
    base_url: str,
    model: str,
    log: Callable[[str], None] = print,
    timeout: float = 3600.0,
) -> None:
    """Pull an Ollama model on demand, streaming progress updates to log."""
    url = f"{_norm_base_url(base_url)}/api/pull"
    payload = json.dumps({"name": model, "stream": True}).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    log(f"Pulling Ollama model '{model}' from {url}...")
    last_status = ""
    last_pct = -1
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                msg = json.loads(line)
                if "error" in msg:
                    raise RuntimeError(f"Ollama pull error: {msg['error']}")
                status = msg.get("status", "")
                total = msg.get("total")
                done = msg.get("completed")
                if total and done is not None and total > 0:
                    pct = int(done * 100 / total)
                    if pct >= last_pct + 10 or status != last_status:
                        log(f"  {status}: {pct}% ({done / 1e9:.2f} / {total / 1e9:.2f} GB)")
                        last_pct = pct
                        last_status = status
                elif status and status != last_status:
                    log(f"  {status}")
                    last_status = status
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not connect to Ollama at {url}: {exc.reason}") from exc
    log(f"Model '{model}' is ready.")


def chat_complete(
    backend: str,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
    api_key: str | None = None,
    timeout: float = 600.0,
) -> str:
    """Send a non-streaming chat completion request to Ollama or an OpenAI-compatible server."""
    if backend == "ollama":
        url = f"{_norm_base_url(base_url)}/api/chat"
        payload = {
            "model": model,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = _http_json(url, method="POST", payload=payload, headers={"Content-Type": "application/json"}, timeout=timeout)
        content = data.get("message", {}).get("content", "")
    elif backend == "openai":
        url = _openai_endpoint(base_url, "/chat/completions")
        payload = {
            "model": model,
            "temperature": temperature,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = _http_json(url, method="POST", payload=payload, headers=_auth_headers(api_key), timeout=timeout)
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError(f"Empty response from {url}: {str(data)[:300]}")
        content = choices[0].get("message", {}).get("content", "")
    else:
        raise ValueError(f"Unsupported LLM backend: {backend}")

    return _strip_thinking_and_fences(content).strip()


def _strip_thinking_and_fences(text: str) -> str:
    """Remove optional <think>...</think> blocks (e.g. reasoning models) and outer markdown fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fence = re.fullmatch(r"```[a-zA-Z0-9_-]*\s*\n(.*?)\n```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    return cleaned


def _load_segments(json_path: Path | None) -> list[dict]:
    if not json_path or not json_path.is_file():
        return []
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return data.get("segments", [])


def build_chunks(
    primary_json: Path | None = None,
    primary_txt: Path | None = None,
    secondary_json: Path | None = None,
    secondary_txt: Path | None = None,
    chunk_minutes: float = 6.0,
) -> list[dict]:
    """Split primary (+ optional secondary) transcripts into manageable time-aligned chunks."""
    chunk_secs = max(60.0, chunk_minutes * 60.0)
    p_segs = _load_segments(primary_json)
    s_segs = _load_segments(secondary_json)

    if p_segs:
        end_total = max(float(p_segs[-1]["end"]), float(s_segs[-1]["end"]) if s_segs else 0.0)
        chunks: list[dict] = []
        t = 0.0
        while t < end_total:
            t_end = t + chunk_secs
            p_slice = [s["text"].strip() for s in p_segs if t <= float(s["start"]) < t_end and s["text"].strip()]
            s_slice = [s["text"].strip() for s in s_segs if t <= float(s["start"]) < t_end and s["text"].strip()]
            if p_slice or s_slice:
                chunks.append(
                    {
                        "start": t,
                        "end": min(t_end, end_total),
                        "primary": "\n".join(p_slice),
                        "secondary": "\n".join(s_slice),
                    }
                )
            t = t_end
        return chunks

    # Fallback when only plain .txt files are available.
    if not primary_txt or not primary_txt.is_file():
        raise FileNotFoundError("Provide either --primary-json or --primary-txt.")
    p_lines = [line.strip() for line in primary_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    s_lines = (
        [line.strip() for line in secondary_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
        if secondary_txt and secondary_txt.is_file()
        else []
    )
    approx_lines = max(25, int(chunk_minutes * 18))
    n_chunks = max(1, (len(p_lines) + approx_lines - 1) // approx_lines)
    chunks = []
    for idx in range(n_chunks):
        p_lo, p_hi = idx * approx_lines, (idx + 1) * approx_lines
        s_lo = int(len(s_lines) * idx / n_chunks)
        s_hi = int(len(s_lines) * (idx + 1) / n_chunks)
        chunks.append(
            {
                "start": None,
                "end": None,
                "primary": "\n".join(p_lines[p_lo:p_hi]),
                "secondary": "\n".join(s_lines[s_lo:s_hi]),
            }
        )
    return chunks


def _fmt_mmss(secs: float | None) -> str:
    if secs is None:
        return "?"
    total = int(secs)
    return f"{total // 60:02d}:{total % 60:02d}"


def proofread_transcript(
    out_dir: Path,
    backend: str,
    base_url: str,
    model: str,
    primary_json: Path | None = None,
    primary_txt: Path | None = None,
    secondary_json: Path | None = None,
    secondary_txt: Path | None = None,
    language: str = "auto",
    prompt_hint: str | None = None,
    chunk_minutes: float = 6.0,
    temperature: float = 0.1,
    api_key: str | None = None,
    auto_pull: bool = False,
    export_srt: bool = True,
    log: Callable[[str], None] = print,
    status: Callable[[str], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> dict:
    def set_status(msg: str) -> None:
        if status:
            status(msg)

    if not model.strip():
        raise ValueError("Please specify a model name for the proofreading LLM.")

    if backend == "ollama" and auto_pull:
        set_status(f"Checking/pulling Ollama model {model}...")
        installed = list_models("ollama", base_url, timeout=5.0)
        if model not in installed and f"{model}:latest" not in installed:
            pull_ollama_model(base_url, model, log=log)

    chunks = build_chunks(primary_json, primary_txt, secondary_json, secondary_txt, chunk_minutes=chunk_minutes)
    if not chunks:
        raise ValueError("No transcript text found to proofread.")

    log(f"\n=== LLM Proofread: {backend} | {base_url} | {model} ({len(chunks)} chunk(s)) ===")
    t0 = time.perf_counter()
    results: list[str] = []

    for idx, ch in enumerate(chunks, start=1):
        if stop_requested and stop_requested():
            return {"cancelled": True}
        span = f"{_fmt_mmss(ch['start'])}–{_fmt_mmss(ch['end'])}" if ch["start"] is not None else f"part {idx}"
        set_status(f"Proofreading chunk {idx}/{len(chunks)} ({span})...")
        log(f"  Chunk {idx}/{len(chunks)} ({span})...")

        user_parts = [f"Language: {language}"]
        if prompt_hint:
            user_parts.append(f"Vocabulary / context hint: {prompt_hint}")
        user_parts.extend(["", "=== PRIMARY TRANSCRIPT ===", ch["primary"]])
        if ch["secondary"]:
            user_parts.extend(["", "=== SECONDARY TRANSCRIPT (cross-check) ===", ch["secondary"]])
        user_parts.extend(["", "Return ONLY the proofread transcript text for this section."])

        cleaned = chat_complete(
            backend=backend,
            base_url=base_url,
            model=model,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            user_prompt="\n".join(user_parts),
            temperature=temperature,
            api_key=api_key,
        )
        results.append(cleaned)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_txt = out_dir / "final_proofread.txt"
    out_txt.write_text("\n\n".join(r for r in results if r) + "\n", encoding="utf-8")
    elapsed = time.perf_counter() - t0
    log(f"Saved proofread transcript: {out_txt} ({elapsed:.1f}s)")

    out_srt: Path | None = None
    if export_srt and primary_json and primary_json.is_file():
        set_status("Aligning proofread text to SRT...")
        out_srt = out_dir / "final_proofread.srt"
        stats = align_and_export(primary_json, out_txt, out_srt)
        log(
            f"Exported aligned SRT: {out_srt} "
            f"({stats['cues']} cues, {stats['words']} words, ratio {stats['match_ratio']:.3f})"
        )

    return {"cancelled": False, "out_txt": out_txt, "out_srt": out_srt, "chunks": len(chunks), "elapsed_s": elapsed}


def main() -> None:
    parser = argparse.ArgumentParser(description="Proofread transcripts with a local or OpenAI-compatible LLM.")
    parser.add_argument("--backend", default="ollama", choices=list(LLM_BACKENDS.keys()))
    parser.add_argument("--url", default=None, help="Server URL (e.g. http://localhost:11434 or http://localhost:8080/v1).")
    parser.add_argument("--model", required=True, help="Model tag/ID exposed by the server.")
    parser.add_argument("--api-key", default=None, help="Optional API key (or set OPENAI_API_KEY).")
    parser.add_argument("--primary-json", type=Path, default=None)
    parser.add_argument("--primary-txt", type=Path, default=None)
    parser.add_argument("--secondary-json", type=Path, default=None)
    parser.add_argument("--secondary-txt", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--lang", default="auto")
    parser.add_argument("--prompt", default=None, help="Optional domain/vocabulary hint.")
    parser.add_argument("--chunk-minutes", type=float, default=6.0)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--pull", action="store_true", help="For Ollama: pull the model if missing.")
    parser.add_argument("--no-srt", action="store_true", help="Skip automatic final_proofread.srt export.")
    args = parser.parse_args()

    url = args.url or LLM_BACKENDS[args.backend].default_url
    ref = args.primary_json or args.primary_txt
    out_dir = args.out_dir or (ref.resolve().parent if ref else Path.cwd())

    proofread_transcript(
        out_dir=out_dir,
        backend=args.backend,
        base_url=url,
        model=args.model,
        primary_json=args.primary_json,
        primary_txt=args.primary_txt,
        secondary_json=args.secondary_json,
        secondary_txt=args.secondary_txt,
        language=args.lang,
        prompt_hint=args.prompt,
        chunk_minutes=args.chunk_minutes,
        temperature=args.temperature,
        api_key=args.api_key,
        auto_pull=args.pull,
        export_srt=not args.no_srt,
    )


if __name__ == "__main__":
    main()
