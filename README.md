# dual-asr

Local GPU-accelerated **dual-architecture speech-to-text** pipeline for Windows (NVIDIA CUDA), with a lightweight `tkinter` desktop GUI and unified CLI.

It runs a **Whisper** model (`faster-whisper`) as the primary transcriber and an independent **FastConformer-TDT / ONNX** model (`onnx-asr` — **Klang Pianissimo** for Swedish, **NVIDIA Parakeet TDT** for English & major European languages) as a second witness, producing:

- Timestamped `.txt`, `.srt`, and `.json` transcripts from each model
- A Markdown comparison report (`comparison_report.md`) with speed, word counts, repetition checks, and agreement score
- A ready-to-paste `proofreading_prompt.md` bundling both transcripts for a conservative LLM proofreading pass
- An aligner (`export_proofread_srt.py`) that maps your proofread `.txt` back onto the primary model's timestamps to generate `final_proofread.srt`

Models are **downloaded on demand** into `.cache/hf` (keeping `C:` clear when stored on another drive).

## Why two virtual environments?

`ctranslate2` (`faster-whisper`) ships against **CUDA 12**, while `onnxruntime-gpu 1.32.0` on Windows requires **CUDA 13** (`cublasLt64_13.dll` under `nvidia\cu13\bin\x86_64`). Keeping `.venv` (CUDA 12) and `.venv-pianissimo` (CUDA 13) separate lets both engines run natively on your GPU without DLL conflicts.

## Default Language Routing

| Language | Primary (`.venv`, CUDA 12) | Second witness (`.venv-pianissimo`, CUDA 13) |
| --- | --- | --- |
| **Swedish (`sv`)** | `KBLab/kb-whisper-large` (~3.1 GB) | `KlangAI/pianissimo-sv-onnx` (~1.28 GB fp16 / ~660 MB int8) |
| **English (`en`)** | `mobiuslabsgmbh/faster-whisper-large-v3-turbo` (~1.6 GB) | `istupakov/parakeet-tdt-0.6b-v2-onnx` (~1.3 GB fp16 / ~660 MB int8) |
| **Danish, German, Spanish, Finnish, French, Italian, Dutch, Polish, Portuguese** | `Systran/faster-whisper-large-v3` (~3.1 GB) | `istupakov/parakeet-tdt-0.6b-v3-onnx` (~1.3 GB fp16 / ~660 MB int8) |
| **Auto-detect / Norwegian (`nb`, `nn`) / other** | `Systran/faster-whisper-large-v3` (~3.1 GB) | *(single-model mode until ONNX exports are available)* |

## Requirements

- Windows 10/11 + NVIDIA GPU
- [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` / `ffprobe` on `PATH` (for converting non-WAV audio/video inputs)
- Python 3.12 (with `tkinter`, included in the standard Windows installer)

## Setup

```powershell
.\setup.ps1
```

This creates `.venv` (~2.9 GB) and `.venv-pianissimo` (~1.9 GB) and caches downloads inside `.cache\`. No model weights are downloaded until you first run a language.

## Usage

### Desktop GUI (`tkinter`)

Double-click `start_gui.bat` or run:

```powershell
.\start_gui.ps1
```

The GUI displays whether each model is already cached or will be downloaded on first run, lets you pick any audio/video file, set an optional Whisper vocabulary prompt, run both engines with live logging, and export a proofread `.txt` back to `.srt`.

### CLI

```powershell
# Swedish (KB-Whisper-large + Pianissimo-sv)
.venv\Scripts\python.exe dual_asr.py "Input\my_talk\audio.m4a" --lang sv --prompt "Uppsala, IK Sirius, UNT"

# English (Whisper large-v3-turbo + Parakeet TDT v2)
.venv\Scripts\python.exe dual_asr.py "Input\meeting.mp4" --lang en

# Auto-detect language (Whisper only)
.venv\Scripts\python.exe dual_asr.py "Input\clip.mp3" --lang auto

# Align a proofread transcript back to timestamps
.venv\Scripts\python.exe export_proofread_srt.py `
  --primary-json "Input\my_talk\kb_whisper_large.json" `
  --proofread-txt "Input\my_talk\final_proofread.txt" `
  --out-srt "Input\my_talk\final_proofread.srt"

# Run optional chunked LLM proofreading via Ollama (pulling model if missing)
.venv\Scripts\python.exe proofread_llm.py `
  --backend ollama --url http://localhost:11434 --model qwen3.5:9b --pull `
  --primary-json "Input\my_talk\kb_whisper_large.json" `
  --secondary-json "Input\my_talk\pianissimo_sv_gpu.json"

# Or via any OpenAI-compatible server (llama.cpp llama-server, LM Studio, vLLM, etc.)
.venv\Scripts\python.exe proofread_llm.py `
  --backend openai --url http://localhost:8080/v1 --model my-local-model `
  --primary-json "Input\my_talk\kb_whisper_large.json"
```

## Optional LLM Proofreading (any backend, any VRAM tier)

`proofread_llm.py` uses Python stdlib only (no extra dependencies) and works in both the GUI and CLI:

- **Ollama (`ollama`):** Default URL `http://localhost:11434` — supports listing installed models and on-demand pulling.
- **OpenAI-compatible (`openai`):** Works with `llama.cpp` `llama-server` (`http://localhost:8080/v1`), LM Studio (`http://localhost:1234/v1`), vLLM, or hosted OpenAI-compatible APIs (optional API key field / `OPENAI_API_KEY`).

Transcripts are processed in **time-aligned chunks** (default 6 min) so smaller models stay faithful without overflowing context windows.

| VRAM / Hardware Tier | Example Model | Approx. Size (Q4) | General Trade-off |
| --- | --- | ---: | --- |
| **4 GB VRAM / CPU** | `llama3.2:3b` | ~2.0 GB | Smallest/fastest; basic punctuation & obvious fixes (use 3–4 min chunks) |
| **6–8 GB VRAM** | `qwen3.5:4b` | ~3.3 GB | Strongest compact multilingual editor for entry GPUs & laptops |
| **6–8 GB VRAM** | `gemma3:4b` | ~3.3 GB | Fast lightweight alternative with clean sentence flow |
| **8–10 GB VRAM** | `qwen3:8b` | ~5.2 GB | Balanced 8B model with reliable general grammar and low overhead |
| **10–12 GB VRAM** | `qwen3.5:9b` | ~6.6 GB | Sweet spot for 12 GB cards — noticeable jump in dual-transcript reconciliation |
| **12–16 GB VRAM** | `gemma4:12b` | ~8.0 GB | Strong mid-tier phrasing, instruction adherence, and generous context headroom |
| **20–24 GB VRAM** | `mistral-small` (24B) | ~14–16 GB | Polished editorial prose and natural European-language cadence |
| **24 GB VRAM** | `qwen3.8:27b` | ~17–18 GB | Top dense all-rounder for subtle grammar and resolving ASR disagreements |
| **24+ GB VRAM** | `qwen3.6:35b-a3b` | ~20 GB | Fast MoE model with high accuracy (prefer 4–5 min chunks on 24 GB cards) |

> **Tip:** On machines with limited space on `C:`, set `OLLAMA_MODELS` (or LM Studio's model directory) to a drive with free space before pulling larger models.

## Example Benchmark (35m 40s Swedish talk, RTX 3090)

| Engine | Runtime | Speed | Segments | Words | Repetition loop? |
| --- | ---: | ---: | ---: | ---: | --- |
| Phone (`ggml-medium.bin`, `GGML_NATIVE=OFF`) | ~110 min | 0.32× | 287 | 3,465 | Yes (13× loop at end) |
| `KBLab/kb-whisper-large` (`faster-whisper`, fp16 CUDA 12) | 4m 03s | 8.8× | 710 | 4,506 | No |
| `KlangAI/pianissimo-sv-onnx` (`onnx-asr`, fp16 CUDA 13) | 29.9 s | 71.5× | 428 | 4,011 | No |
| `KlangAI/pianissimo-sv-onnx` (`onnx-asr`, fp16 CPU fallback) | 5m 05s | 7.0× | 428 | 4,015 | No |

## Notes

- `Input/`, `.venv/`, `.venv-pianissimo/`, `.cache/`, and media files are gitignored so personal recordings and large weights are never committed.
- Whisper runs with **Silero VAD** and **`condition_on_previous_text=False`** by default to prevent repetition/hallucination loops over applause, silence, or noisy endings.
