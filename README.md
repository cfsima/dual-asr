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
```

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
