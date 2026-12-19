"""Lightweight tkinter desktop GUI for dual-asr (Whisper + Pianissimo/Parakeet)."""

from __future__ import annotations

import os
import queue
import subprocess
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Callable

from dual_asr import run_pipeline
from dual_asr_config import (
    DEFAULT_HF_HOME,
    LANGUAGE_ROUTES,
    ONNX_QUANT_INFO,
    ONNX_VENV_PYTHON,
    WHISPER_MODEL_CHOICES,
    WHISPER_VENV_PYTHON,
    approx_size,
    get_model_spec,
    get_route,
    is_onnx_cached,
    is_whisper_cached,
    model_hf_url,
    resolve_whisper_repo,
)
from export_proofread_srt import align_and_export
from proofread_llm import (
    LLM_BACKENDS,
    LLM_MODEL_CHOICES,
    LLM_MODEL_SPECS,
    list_models as llm_list_models,
    proofread_transcript,
    pull_ollama_model,
)


class ToolTip:
    """Simple hover tooltip for tkinter/ttk widgets (zero external deps)."""

    def __init__(self, widget: tk.Widget, text_fn: Callable[[], str], delay_ms: int = 350) -> None:
        self.widget = widget
        self.text_fn = text_fn
        self.delay_ms = delay_ms
        self._after_id: str | None = None
        self._tip_win: tk.Toplevel | None = None

        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")
        widget.bind("<Destroy>", self._hide, add="+")

    def _schedule(self, _event=None) -> None:
        self._cancel()
        self._after_id = self.widget.after(self.delay_ms, self._show)

    def _cancel(self) -> None:
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def _show(self) -> None:
        text = self.text_fn().strip()
        if not text:
            return
        self._hide()
        x = self.widget.winfo_rootx() + 18
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        win = tk.Toplevel(self.widget)
        win.wm_overrideredirect(True)
        win.wm_geometry(f"+{x}+{y}")
        label = tk.Label(
            win,
            text=text,
            justify=tk.LEFT,
            background="#ffffe8",
            foreground="#1f1f1f",
            relief=tk.SOLID,
            borderwidth=1,
            padx=8,
            pady=5,
            wraplength=480,
            font=("Segoe UI", 9),
        )
        label.pack()
        self._tip_win = win

    def _hide(self, _event=None) -> None:
        self._cancel()
        if self._tip_win is not None:
            try:
                self._tip_win.destroy()
            except tk.TclError:
                pass
            self._tip_win = None


class DualAsrApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("dual-asr — Local Speech-to-Text")
        self.root.geometry("980x810")
        self.root.minsize(860, 680)

        self.log_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self.worker_thread: threading.Thread | None = None
        self.active_proc: subprocess.Popen | None = None
        self.cancel_flag = False

        self._build_vars()
        self._build_ui()
        self._on_language_change()
        self._check_envs()
        self.root.after(100, self._poll_queue)

    def _build_vars(self) -> None:
        self.audio_var = tk.StringVar()
        self.out_dir_var = tk.StringVar()
        self.hf_home_var = tk.StringVar(value=str(DEFAULT_HF_HOME))
        self.lang_choices = [f"{r.code} — {r.label}" for r in LANGUAGE_ROUTES.values()]
        self.lang_var = tk.StringVar(value=next(c for c in self.lang_choices if c.startswith("sv ")))

        self.use_whisper_var = tk.BooleanVar(value=True)
        self.whisper_model_var = tk.StringVar()
        self.whisper_device_var = tk.StringVar(value="cuda")

        self.use_secondary_var = tk.BooleanVar(value=True)
        self.secondary_quant_var = tk.StringVar(value="fp16")
        self.secondary_device_var = tk.StringVar(value="cuda")

        self.prompt_var = tk.StringVar()
        self.vad_var = tk.BooleanVar(value=True)
        self.anti_loop_var = tk.BooleanVar(value=True)
        self.compare_var = tk.BooleanVar(value=True)
        self.bundle_var = tk.BooleanVar(value=True)

        self.run_llm_var = tk.BooleanVar(value=False)
        self.llm_backend_choices = [f"{b.key} — {b.label}" for b in LLM_BACKENDS.values()]
        self.llm_backend_var = tk.StringVar(value=self.llm_backend_choices[0])
        self.llm_url_var = tk.StringVar(value=LLM_BACKENDS["ollama"].default_url)
        self.llm_model_var = tk.StringVar(value="qwen3.5:9b")
        self.llm_api_key_var = tk.StringVar()
        self.llm_chunk_var = tk.StringVar(value="6")
        self.llm_srt_var = tk.BooleanVar(value=True)
        self.llm_status_var = tk.StringVar(value="Not checked")

        self.whisper_status_var = tk.StringVar()
        self.secondary_status_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Idle")

        self.whisper_model_var.trace_add("write", lambda *_: self._refresh_cache_labels())
        self.secondary_quant_var.trace_add("write", lambda *_: self._refresh_cache_labels())
        self.hf_home_var.trace_add("write", lambda *_: self._refresh_cache_labels())

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill=tk.BOTH, expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(5, weight=1)

        # --- Files ---
        files_lf = ttk.LabelFrame(outer, text="Input & Output", padding=10)
        files_lf.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        files_lf.columnconfigure(1, weight=1)

        ttk.Label(files_lf, text="Audio / Video:").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(files_lf, textvariable=self.audio_var).grid(row=0, column=1, sticky="ew", pady=3)
        ttk.Button(files_lf, text="Browse...", command=self._browse_audio).grid(row=0, column=2, padx=(6, 0), pady=3)

        ttk.Label(files_lf, text="Output Folder:").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(files_lf, textvariable=self.out_dir_var).grid(row=1, column=1, sticky="ew", pady=3)
        ttk.Button(files_lf, text="Browse...", command=self._browse_out_dir).grid(row=1, column=2, padx=(6, 0), pady=3)

        ttk.Label(files_lf, text="Model Cache:").grid(row=2, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(files_lf, textvariable=self.hf_home_var).grid(row=2, column=1, sticky="ew", pady=3)
        ttk.Button(files_lf, text="Browse...", command=self._browse_hf_home).grid(row=2, column=2, padx=(6, 0), pady=3)

        # --- Language & Models ---
        models_lf = ttk.LabelFrame(outer, text="Language & Models (hover or click ? for model info)", padding=10)
        models_lf.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        models_lf.columnconfigure(3, weight=1)

        ttk.Label(models_lf, text="Language:").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=4)
        lang_cb = ttk.Combobox(models_lf, textvariable=self.lang_var, values=self.lang_choices, state="readonly", width=32)
        lang_cb.grid(row=0, column=1, columnspan=3, sticky="w", pady=4)
        lang_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_language_change())

        # Primary Whisper row
        ttk.Checkbutton(models_lf, text="Primary (Whisper)", variable=self.use_whisper_var).grid(
            row=1, column=0, sticky="w", pady=4, padx=(0, 8)
        )
        self.whisper_cb = ttk.Combobox(
            models_lf, textvariable=self.whisper_model_var, values=WHISPER_MODEL_CHOICES, width=42
        )
        self.whisper_cb.grid(row=1, column=1, sticky="w", padx=(0, 4), pady=4)
        self.whisper_info_btn = ttk.Button(
            models_lf, text="?", width=3, command=lambda: self._show_model_modal(self.whisper_model_var.get().strip(), "whisper")
        )
        self.whisper_info_btn.grid(row=1, column=2, padx=(0, 8), pady=4)
        self.whisper_status_lbl = ttk.Label(models_lf, textvariable=self.whisper_status_var, foreground="#2a6b2a")
        self.whisper_status_lbl.grid(row=1, column=3, sticky="w", pady=4)
        self.whisper_dev_cb = ttk.Combobox(
            models_lf, textvariable=self.whisper_device_var, values=["cuda", "cpu"], state="readonly", width=6
        )
        self.whisper_dev_cb.grid(row=1, column=4, sticky="e", padx=(8, 0), pady=4)

        ToolTip(self.whisper_cb, lambda: self._tooltip_text(self.whisper_model_var.get().strip(), "whisper"))
        ToolTip(self.whisper_info_btn, lambda: self._tooltip_text(self.whisper_model_var.get().strip(), "whisper"))
        ToolTip(
            self.whisper_dev_cb,
            lambda: "Device for Whisper (faster-whisper):\ncuda = NVIDIA GPU (much faster)\ncpu = system processor (slower fallback, uses int8 automatically).",
        )

        # Secondary ONNX row
        self.sec_check = ttk.Checkbutton(models_lf, text="Second witness (ONNX)", variable=self.use_secondary_var)
        self.sec_check.grid(row=2, column=0, sticky="w", pady=4, padx=(0, 8))
        self.sec_quant_cb = ttk.Combobox(
            models_lf,
            textvariable=self.secondary_quant_var,
            values=["fp16", "int8", "int4", "fp32"],
            state="readonly",
            width=7,
        )
        self.sec_quant_cb.grid(row=2, column=1, sticky="w", padx=(0, 4), pady=4)
        self.sec_info_btn = ttk.Button(
            models_lf,
            text="?",
            width=3,
            command=lambda: self._show_model_modal(get_route(self._lang_code()).secondary_model or "", "onnx"),
        )
        self.sec_info_btn.grid(row=2, column=2, padx=(0, 8), pady=4)
        self.sec_status_lbl = ttk.Label(models_lf, textvariable=self.secondary_status_var, foreground="#2a6b2a")
        self.sec_status_lbl.grid(row=2, column=3, sticky="w", pady=4)
        self.sec_dev_cb = ttk.Combobox(
            models_lf, textvariable=self.secondary_device_var, values=["cuda", "cpu"], state="readonly", width=6
        )
        self.sec_dev_cb.grid(row=2, column=4, sticky="e", padx=(8, 0), pady=4)

        ToolTip(self.sec_quant_cb, self._onnx_quant_tooltip_text)
        ToolTip(self.sec_status_lbl, lambda: self._tooltip_text(get_route(self._lang_code()).secondary_model or "", "onnx"))
        ToolTip(self.sec_info_btn, lambda: self._tooltip_text(get_route(self._lang_code()).secondary_model or "", "onnx"))
        ToolTip(
            self.sec_dev_cb,
            lambda: "Device for ONNX second witness (onnx-asr):\ncuda = NVIDIA GPU (CUDA 13, fastest — pair with fp16)\ncpu = system processor (pair with int8 for ~2× faster CPU speed).",
        )

        # --- Options ---
        opts_lf = ttk.LabelFrame(outer, text="Options (hover any option for details)", padding=10)
        opts_lf.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        opts_lf.columnconfigure(1, weight=1)

        prompt_lbl = ttk.Label(opts_lf, text="Whisper prompt / names:")
        prompt_lbl.grid(row=0, column=0, sticky="w", padx=(0, 8), pady=3)
        prompt_entry = ttk.Entry(opts_lf, textvariable=self.prompt_var)
        prompt_entry.grid(row=0, column=1, columnspan=3, sticky="ew", pady=3)
        prompt_tip = (
            "Optional initial_prompt passed to Whisper only (ignored by ONNX models).\n"
            "List key names, acronyms, clubs, or domain jargon to bias spelling from the start.\n"
            "Keep it short and natural, e.g.: Uppsala, IK Sirius, UNT, Bengt Ågerup."
        )
        ToolTip(prompt_lbl, lambda: prompt_tip)
        ToolTip(prompt_entry, lambda: prompt_tip)

        flags_row = ttk.Frame(opts_lf)
        flags_row.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))
        vad_cb = ttk.Checkbutton(flags_row, text="Silero VAD filter", variable=self.vad_var)
        vad_cb.pack(side=tk.LEFT, padx=(0, 14))
        ToolTip(
            vad_cb,
            lambda: "Silero Voice Activity Detection (Whisper).\n"
            "Filters out silence, applause, and non-speech before transcription.\n"
            "Recommended ON — helps prevent hallucinations over quiet or noisy endings.",
        )

        anti_loop_cb = ttk.Checkbutton(flags_row, text="Anti-loop (no prev-text carry)", variable=self.anti_loop_var)
        anti_loop_cb.pack(side=tk.LEFT, padx=(0, 14))
        ToolTip(
            anti_loop_cb,
            lambda: "Sets condition_on_previous_text=False in faster-whisper.\n"
            "Stops Whisper from latching onto a previous sentence and repeating it in a loop.\n"
            "Recommended ON (slight trade-off: less cross-segment style/punctuation continuity).",
        )

        compare_cb = ttk.Checkbutton(flags_row, text="Comparison report", variable=self.compare_var)
        compare_cb.pack(side=tk.LEFT, padx=(0, 14))
        ToolTip(
            compare_cb,
            lambda: "Writes comparison_report.md in the output folder.\n"
            "Summarizes runtime, speed (RTFx), segment/word counts, most-repeated line check,\n"
            "and word-level agreement (SequenceMatcher) across all transcript outputs.",
        )

        bundle_cb = ttk.Checkbutton(flags_row, text="Proofreading prompt bundle", variable=self.bundle_var)
        bundle_cb.pack(side=tk.LEFT)
        ToolTip(
            bundle_cb,
            lambda: "Writes proofreading_prompt.md bundling primary (+ secondary) transcripts\n"
            "with conservative proofreading instructions so you can paste it into any external/cloud LLM.",
        )

        # --- Proofreading LLM (optional) ---
        llm_lf = ttk.LabelFrame(outer, text="Proofreading LLM (optional — local Ollama or OpenAI-compatible server)", padding=10)
        llm_lf.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        llm_lf.columnconfigure(1, weight=1)

        top_llm = ttk.Frame(llm_lf)
        top_llm.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 4))
        run_llm_cb = ttk.Checkbutton(top_llm, text="Run LLM proofreading after transcription", variable=self.run_llm_var)
        run_llm_cb.pack(side=tk.LEFT, padx=(0, 14))
        ToolTip(
            run_llm_cb,
            lambda: "Automatically runs chunked LLM proofreading once ASR completes,\n"
            "writing final_proofread.txt (requires a reachable Ollama or OpenAI-compatible server).",
        )
        llm_srt_cb = ttk.Checkbutton(top_llm, text="Auto-export final_proofread.srt", variable=self.llm_srt_var)
        llm_srt_cb.pack(side=tk.LEFT, padx=(0, 14))
        ToolTip(
            llm_srt_cb,
            lambda: "Aligns final_proofread.txt back onto the primary .json segment timestamps\n"
            "to produce a proofread subtitle file (final_proofread.srt).",
        )
        chunk_lbl = ttk.Label(top_llm, text="Chunk (min):")
        chunk_lbl.pack(side=tk.LEFT, padx=(0, 4))
        chunk_spin = ttk.Spinbox(top_llm, from_=2, to=20, textvariable=self.llm_chunk_var, width=4)
        chunk_spin.pack(side=tk.LEFT)
        chunk_tip = (
            "Audio duration sent to the LLM per request (default: 6 min).\n"
            "Use shorter chunks (3–4 min) for smaller 3B–4B models to avoid dropped lines or context overflow."
        )
        ToolTip(chunk_lbl, lambda: chunk_tip)
        ToolTip(chunk_spin, lambda: chunk_tip)

        ttk.Label(llm_lf, text="Backend:").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=3)
        backend_cb = ttk.Combobox(
            llm_lf, textvariable=self.llm_backend_var, values=self.llm_backend_choices, state="readonly", width=44
        )
        backend_cb.grid(row=1, column=1, sticky="w", pady=3)
        backend_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_llm_backend_change())
        ttk.Label(llm_lf, textvariable=self.llm_status_var, foreground="#555555").grid(
            row=1, column=2, columnspan=2, sticky="w", padx=(8, 0), pady=3
        )

        ttk.Label(llm_lf, text="Server URL:").grid(row=2, column=0, sticky="w", padx=(0, 8), pady=3)
        self.llm_url_entry = ttk.Entry(llm_lf, textvariable=self.llm_url_var)
        self.llm_url_entry.grid(row=2, column=1, sticky="ew", pady=3)
        ToolTip(
            self.llm_url_entry,
            lambda: "Ollama default: http://localhost:11434\nllama.cpp server: http://localhost:8080/v1\nLM Studio: http://localhost:1234/v1",
        )
        ttk.Button(llm_lf, text="Check Server", command=self._check_llm_server).grid(
            row=2, column=2, padx=(6, 4), pady=3
        )
        self.llm_pull_btn = ttk.Button(llm_lf, text="Pull (Ollama)", command=self._pull_llm_model)
        self.llm_pull_btn.grid(row=2, column=3, pady=3)

        ttk.Label(llm_lf, text="Model:").grid(row=3, column=0, sticky="w", padx=(0, 8), pady=3)
        model_row = ttk.Frame(llm_lf)
        model_row.grid(row=3, column=1, sticky="ew", pady=3)
        model_row.columnconfigure(0, weight=1)
        self.llm_model_cb = ttk.Combobox(model_row, textvariable=self.llm_model_var, values=LLM_MODEL_CHOICES)
        self.llm_model_cb.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.llm_info_btn = ttk.Button(model_row, text="?", width=3, command=self._show_llm_model_modal)
        self.llm_info_btn.grid(row=0, column=1)
        ToolTip(self.llm_model_cb, lambda: self._llm_tooltip_text(self.llm_model_var.get().strip()))
        ToolTip(self.llm_info_btn, lambda: self._llm_tooltip_text(self.llm_model_var.get().strip()))

        key_frame = ttk.Frame(llm_lf)
        key_frame.grid(row=3, column=2, columnspan=2, sticky="e", padx=(6, 0), pady=3)
        ttk.Label(key_frame, text="API key:").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Entry(key_frame, textvariable=self.llm_api_key_var, show="*", width=16).pack(side=tk.LEFT)

        # --- Buttons ---
        btn_row = ttk.Frame(outer)
        btn_row.grid(row=4, column=0, sticky="ew", pady=(0, 8))
        self.start_btn = ttk.Button(btn_row, text="Start Transcription", command=self._start)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.stop_btn = ttk.Button(btn_row, text="Stop", command=self._stop, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 14))
        ttk.Button(btn_row, text="Proofread Existing...", command=self._proofread_existing).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_row, text="Export Proofread SRT...", command=self._export_srt).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_row, text="Open Output Folder", command=self._open_out_dir).pack(side=tk.LEFT)

        # --- Log pane ---
        log_lf = ttk.LabelFrame(outer, text="Log", padding=6)
        log_lf.grid(row=5, column=0, sticky="nsew")
        log_lf.columnconfigure(0, weight=1)
        log_lf.rowconfigure(0, weight=1)

        self.log_text = scrolledtext.ScrolledText(
            log_lf, wrap=tk.WORD, font=("Consolas", 9), state=tk.DISABLED, height=13
        )
        self.log_text.grid(row=0, column=0, sticky="nsew")

        # --- Status bar ---
        status_bar = ttk.Label(outer, textvariable=self.status_var, relief=tk.SUNKEN, anchor="w", padding=(6, 2))
        status_bar.grid(row=6, column=0, sticky="ew", pady=(6, 0))

    def _lang_code(self) -> str:
        return self.lang_var.get().split(" — ", 1)[0].strip()

    def _onnx_quant_tooltip_text(self) -> str:
        selected = self.secondary_quant_var.get()
        lines = [f"ONNX precision / quantization (selected: {selected}):"]
        for key in ("fp16", "int8", "int4", "fp32"):
            label, desc = ONNX_QUANT_INFO[key]
            marker = "▸ " if key == selected else "  "
            lines.append(f"{marker}{key} — {label}: {desc}")
        return "\n".join(lines)

    def _llm_backend_key(self) -> str:
        return self.llm_backend_var.get().split(" — ", 1)[0].strip()

    def _on_llm_backend_change(self) -> None:
        key = self._llm_backend_key()
        defaults = {b.default_url for b in LLM_BACKENDS.values()}
        cur_url = self.llm_url_var.get().strip().rstrip("/")
        if not cur_url or cur_url in defaults:
            self.llm_url_var.set(LLM_BACKENDS[key].default_url)
        self.llm_pull_btn.configure(state=tk.NORMAL if key == "ollama" else tk.DISABLED)
        self.llm_status_var.set("Not checked")

    def _llm_tooltip_text(self, model_id: str) -> str:
        spec = LLM_MODEL_SPECS.get(model_id)
        if not spec:
            return (
                f"Custom LLM model: {model_id or '(empty)'}\n"
                "Click Check Server to populate available models, or click ? for VRAM tier guidance."
            )
        return (
            f"{spec.display_name} ({spec.vram_tier})\n"
            f"Size: {spec.size_label} | Developer: {spec.developer}\n"
            f"{spec.summary}\n"
            "(Click ? for full comparison & notes)"
        )

    def _show_llm_model_modal(self) -> None:
        model_id = self.llm_model_var.get().strip()
        spec = LLM_MODEL_SPECS.get(model_id)

        win = tk.Toplevel(self.root)
        win.title(f"Proofreading LLM Info — {spec.display_name if spec else model_id or 'VRAM Guide'}")
        win.transient(self.root)
        win.grab_set()
        win.resizable(False, False)

        frame = ttk.Frame(win, padding=14)
        frame.pack(fill=tk.BOTH, expand=True)

        if spec:
            info_rows = [
                ("Selected Model", spec.display_name),
                ("Model ID / Tag", spec.model_id),
                ("Developer", spec.developer),
                ("Recommended VRAM", spec.vram_tier),
                ("Approx. Size", spec.size_label),
                ("Summary", spec.summary),
                ("Notes", spec.notes),
            ]
            for r_idx, (label, val) in enumerate(info_rows):
                ttk.Label(frame, text=f"{label}:", font=("Segoe UI", 9, "bold")).grid(
                    row=r_idx, column=0, sticky="nw", padx=(0, 10), pady=2
                )
                ttk.Label(frame, text=val, wraplength=440, justify=tk.LEFT).grid(row=r_idx, column=1, sticky="w", pady=2)
            next_row = len(info_rows)
        else:
            ttk.Label(
                frame,
                text=f"Custom model '{model_id or '(none)'}'.\nEnter any Ollama tag or OpenAI-compatible model ID exposed by your server.",
                wraplength=540,
                justify=tk.LEFT,
            ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
            next_row = 1

        ttk.Separator(frame, orient=tk.HORIZONTAL).grid(row=next_row, column=0, columnspan=2, sticky="ew", pady=10)
        ttk.Label(frame, text="Suggested local models by VRAM tier (general, any language):", font=("Segoe UI", 9, "bold")).grid(
            row=next_row + 1, column=0, columnspan=2, sticky="w", pady=(0, 4)
        )
        tier_lines = [
            f"• {m.vram_tier:<15} {m.model_id:<17} ({m.size_label}) — {m.summary}"
            for m in LLM_MODEL_SPECS.values()
        ]
        ttk.Label(frame, text="\n".join(tier_lines), wraplength=600, justify=tk.LEFT, font=("Segoe UI", 8)).grid(
            row=next_row + 2, column=0, columnspan=2, sticky="w", pady=(0, 8)
        )

        ttk.Button(frame, text="Close", command=win.destroy).grid(row=next_row + 3, column=1, sticky="e")

        win.update_idletasks()
        px = self.root.winfo_rootx() + (self.root.winfo_width() - win.winfo_width()) // 2
        py = self.root.winfo_rooty() + (self.root.winfo_height() - win.winfo_height()) // 2
        win.geometry(f"+{max(0, px)}+{max(0, py)}")

    def _check_llm_server(self) -> None:
        backend = self._llm_backend_key()
        url = self.llm_url_var.get().strip()
        api_key = self.llm_api_key_var.get().strip() or None
        self.llm_status_var.set("Checking...")

        def worker() -> None:
            try:
                found = llm_list_models(backend, url, api_key=api_key, timeout=5.0)
                combined = list(dict.fromkeys(found + LLM_MODEL_CHOICES))
                self.root.after(0, lambda: self.llm_model_cb.configure(values=combined))
                if found:
                    msg = f"Connected ({len(found)} model(s))"
                    self.log_queue.put(("log", f"LLM server ({backend} @ {url}) models: {', '.join(found)}"))
                    if not self.llm_model_var.get().strip() or (
                        backend == "openai" and self.llm_model_var.get().strip() not in found
                    ):
                        self.root.after(0, lambda: self.llm_model_var.set(found[0]))
                else:
                    msg = "Connected (0 models listed)"
                    self.log_queue.put(("log", f"LLM server ({backend} @ {url}) reachable, no models listed."))
                self.root.after(0, lambda: self.llm_status_var.set(msg))
            except Exception as exc:
                self.root.after(0, lambda: self.llm_status_var.set("Unreachable"))
                self.log_queue.put(("log", f"LLM server check failed: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def _pull_llm_model(self) -> None:
        if self._llm_backend_key() != "ollama":
            messagebox.showinfo("Pull Model", "On-demand pulling is only supported for the Ollama backend.")
            return
        model = self.llm_model_var.get().strip()
        url = self.llm_url_var.get().strip()
        if not model:
            messagebox.showwarning("Pull Model", "Enter an Ollama model tag first (e.g. qwen3.5:9b).")
            return
        self.llm_pull_btn.configure(state=tk.DISABLED)
        self.status_var.set(f"Pulling Ollama model {model}...")

        def worker() -> None:
            try:
                pull_ollama_model(url, model, log=lambda msg: self.log_queue.put(("log", msg)))
                self.log_queue.put(("status", f"Pulled {model}"))
            except Exception as exc:
                self.log_queue.put(("log", f"ERROR pulling {model}: {exc}"))
                self.log_queue.put(("status", "Pull failed"))
            finally:
                self.root.after(0, lambda: self.llm_pull_btn.configure(state=tk.NORMAL))

        threading.Thread(target=worker, daemon=True).start()

    def _proofread_existing(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            return
        init_dir = self.out_dir_var.get().strip() or str(Path.cwd())
        primary = filedialog.askopenfilename(
            title="Select primary transcript (.json recommended, or .txt)",
            initialdir=init_dir,
            filetypes=[("JSON or TXT", "*.json *.txt"), ("All files", "*.*")],
        )
        if not primary:
            return
        secondary = filedialog.askopenfilename(
            title="Select optional secondary transcript (.json or .txt — Cancel to skip)",
            initialdir=str(Path(primary).parent),
            filetypes=[("JSON or TXT", "*.json *.txt"), ("All files", "*.*")],
        )
        p_path = Path(primary)
        s_path = Path(secondary) if secondary else None
        p_json = p_path if p_path.suffix.lower() == ".json" else (p_path.with_suffix(".json") if p_path.with_suffix(".json").is_file() else None)
        p_txt = p_path if p_path.suffix.lower() == ".txt" else (p_path.with_suffix(".txt") if p_path.with_suffix(".txt").is_file() else None)
        s_json = (s_path if s_path.suffix.lower() == ".json" else (s_path.with_suffix(".json") if s_path.with_suffix(".json").is_file() else None)) if s_path else None
        s_txt = (s_path if s_path.suffix.lower() == ".txt" else (s_path.with_suffix(".txt") if s_path.with_suffix(".txt").is_file() else None)) if s_path else None

        try:
            chunk_mins = float(self.llm_chunk_var.get().strip() or "6")
        except ValueError:
            chunk_mins = 6.0

        self.cancel_flag = False
        self.start_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)

        kwargs = {
            "out_dir": p_path.parent,
            "backend": self._llm_backend_key(),
            "base_url": self.llm_url_var.get().strip(),
            "model": self.llm_model_var.get().strip(),
            "primary_json": p_json,
            "primary_txt": p_txt,
            "secondary_json": s_json,
            "secondary_txt": s_txt,
            "language": self._lang_code(),
            "prompt_hint": self.prompt_var.get().strip() or None,
            "chunk_minutes": chunk_mins,
            "api_key": self.llm_api_key_var.get().strip() or None,
            "export_srt": self.llm_srt_var.get(),
            "log": lambda msg: self.log_queue.put(("log", msg)),
            "status": lambda msg: self.log_queue.put(("status", msg)),
            "stop_requested": lambda: self.cancel_flag,
        }

        def runner() -> None:
            try:
                res = proofread_transcript(**kwargs)
                self.log_queue.put(("done", "cancelled" if res.get("cancelled") else "ok"))
            except Exception as exc:
                self.log_queue.put(("log", f"ERROR: {exc}"))
                self.log_queue.put(("status", f"Error: {exc}"))
                self.log_queue.put(("done", "error"))

        self.worker_thread = threading.Thread(target=runner, daemon=True)
        self.worker_thread.start()

    def _tooltip_text(self, model_id: str, kind: str) -> str:
        if not model_id:
            return "No default ONNX second-witness model is configured for this language."
        spec = get_model_spec(model_id)
        if not spec:
            return f"Custom model: {model_id}\nClick ? for details."
        return (
            f"{spec.display_name}\n"
            f"Repo: {spec.repo_id}\n"
            f"Size: {spec.size_label}\n"
            f"{spec.summary}\n"
            f"(Click ? for full info)"
        )

    def _show_model_modal(self, model_id: str, kind: str) -> None:
        if not model_id:
            messagebox.showinfo(
                "Model Info",
                "No default ONNX second-witness model is configured for the selected language.\n\n"
                "You can still run the primary Whisper model (with VAD and anti-loop enabled).",
            )
            return
        hf_home = Path(self.hf_home_var.get().strip() or str(DEFAULT_HF_HOME))
        spec = get_model_spec(model_id)
        if kind == "whisper":
            cached = is_whisper_cached(model_id, hf_home)
            subcache = hf_home / "faster-whisper"
        else:
            quant = self.secondary_quant_var.get()
            cached = is_onnx_cached(model_id, quant, hf_home)
            subcache = hf_home / "hub"

        win = tk.Toplevel(self.root)
        win.title(f"Model Info — {spec.display_name if spec else model_id}")
        win.transient(self.root)
        win.grab_set()
        win.resizable(False, False)

        frame = ttk.Frame(win, padding=14)
        frame.pack(fill=tk.BOTH, expand=True)

        rows = (
            [
                ("Name", spec.display_name),
                ("Hugging Face Repo", spec.repo_id),
                ("Engine", spec.engine),
                ("Developer", spec.developer),
                ("Architecture", spec.architecture),
                ("Languages", spec.languages),
                ("Download Size", spec.size_label),
                ("Cache Status", f"{'Cached locally' if cached else 'Not downloaded yet (will download on demand)'}"),
                ("Cache Folder", str(subcache)),
                ("Summary", spec.summary),
                ("Notes", spec.notes),
            ]
            if spec
            else [
                ("Model ID", model_id),
                ("Engine", "faster-whisper" if kind == "whisper" else "onnx-asr"),
                ("Cache Status", f"{'Cached locally' if cached else 'Not downloaded yet'}"),
                ("Cache Folder", str(subcache)),
                ("Summary", "Custom Hugging Face model ID."),
            ]
        )

        for r_idx, (label, value) in enumerate(rows):
            ttk.Label(frame, text=f"{label}:", font=("Segoe UI", 9, "bold")).grid(
                row=r_idx, column=0, sticky="nw", padx=(0, 10), pady=3
            )
            ttk.Label(frame, text=value, wraplength=420, justify=tk.LEFT).grid(
                row=r_idx, column=1, sticky="w", pady=3
            )

        btns = ttk.Frame(frame)
        btns.grid(row=len(rows), column=0, columnspan=2, sticky="e", pady=(12, 0))
        url = model_hf_url(model_id)
        ttk.Button(btns, text="Open on Hugging Face", command=lambda: webbrowser.open(url)).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btns, text="Close", command=win.destroy).pack(side=tk.LEFT)

        win.update_idletasks()
        px = self.root.winfo_rootx() + (self.root.winfo_width() - win.winfo_width()) // 2
        py = self.root.winfo_rooty() + (self.root.winfo_height() - win.winfo_height()) // 2
        win.geometry(f"+{max(0, px)}+{max(0, py)}")

    def _on_language_change(self) -> None:
        route = get_route(self._lang_code())
        self.whisper_model_var.set(route.whisper_model)
        if route.secondary_model:
            self.sec_check.configure(state=tk.NORMAL)
            self.sec_quant_cb.configure(state="readonly")
            self.sec_dev_cb.configure(state="readonly")
            self.sec_info_btn.configure(state=tk.NORMAL)
            self.use_secondary_var.set(True)
        else:
            self.use_secondary_var.set(False)
            self.sec_check.configure(state=tk.DISABLED)
            self.sec_quant_cb.configure(state=tk.DISABLED)
            self.sec_dev_cb.configure(state=tk.DISABLED)
            self.sec_info_btn.configure(state=tk.NORMAL)
        self._refresh_cache_labels()

    def _refresh_cache_labels(self) -> None:
        hf_home = Path(self.hf_home_var.get().strip() or str(DEFAULT_HF_HOME))
        w_model = self.whisper_model_var.get().strip()
        if w_model:
            resolved = resolve_whisper_repo(w_model)
            if is_whisper_cached(resolved, hf_home):
                self.whisper_status_var.set("Cached")
            else:
                self.whisper_status_var.set(f"Will download — {approx_size(resolved)}")
        else:
            self.whisper_status_var.set("")

        route = get_route(self._lang_code())
        if route.secondary_model:
            quant = self.secondary_quant_var.get()
            if is_onnx_cached(route.secondary_model, quant, hf_home):
                self.secondary_status_var.set(f"{route.secondary_model} — Cached")
            else:
                self.secondary_status_var.set(
                    f"{route.secondary_model} — Will download — {approx_size(route.secondary_model)}"
                )
        else:
            self.secondary_status_var.set(route.secondary_label)

    def _check_envs(self) -> None:
        missing = []
        if not WHISPER_VENV_PYTHON.is_file():
            missing.append(".venv (CUDA 12 / Whisper)")
        if not ONNX_VENV_PYTHON.is_file():
            missing.append(".venv-pianissimo (CUDA 13 / ONNX)")
        if missing:
            self._append_log(
                f"Note: missing environment(s): {', '.join(missing)}. Run setup.ps1 to create them.\n"
            )
        else:
            self._append_log("Ready: both CUDA 12 (.venv) and CUDA 13 (.venv-pianissimo) environments found.\n")

    def _browse_audio(self) -> None:
        path = filedialog.askopenfilename(
            title="Select audio or video file",
            filetypes=[
                ("Audio/Video", "*.m4a *.wav *.mp3 *.flac *.ogg *.aac *.opus *.mp4 *.mkv *.mov *.webm"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.audio_var.set(path)
            if not self.out_dir_var.get().strip():
                self.out_dir_var.set(str(Path(path).parent))

    def _browse_out_dir(self) -> None:
        path = filedialog.askdirectory(title="Select output folder")
        if path:
            self.out_dir_var.set(path)

    def _browse_hf_home(self) -> None:
        path = filedialog.askdirectory(title="Select Hugging Face cache folder")
        if path:
            self.hf_home_var.set(path)

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, text)
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _poll_queue(self) -> None:
        while True:
            try:
                kind, payload = self.log_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self._append_log(payload + "\n")
            elif kind == "status":
                self.status_var.set(payload)
            elif kind == "done":
                self.start_btn.configure(state=tk.NORMAL)
                self.stop_btn.configure(state=tk.DISABLED)
                self._refresh_cache_labels()
                if payload == "error":
                    messagebox.showerror("dual-asr", "Transcription failed. Check the log for details.")
                elif payload == "ok":
                    self.status_var.set("Finished successfully")
                elif payload == "cancelled":
                    self.status_var.set("Cancelled")
        self.root.after(100, self._poll_queue)

    def _start(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            return
        audio_s = self.audio_var.get().strip()
        if not audio_s:
            messagebox.showwarning("dual-asr", "Please choose an audio or video file first.")
            return
        audio_path = Path(audio_s)
        if not audio_path.is_file():
            messagebox.showwarning("dual-asr", f"File not found:\n{audio_path}")
            return
        out_dir = Path(self.out_dir_var.get().strip() or str(audio_path.parent))
        if not self.use_whisper_var.get() and not self.use_secondary_var.get():
            messagebox.showwarning("dual-asr", "Enable at least one model (Whisper or Second witness).")
            return

        self.cancel_flag = False
        self.start_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)
        self.status_var.set("Starting...")
        self._append_log(f"\n--- Starting job: {audio_path.name} ({self._lang_code()}) ---\n")

        try:
            chunk_mins = float(self.llm_chunk_var.get().strip() or "6")
        except ValueError:
            chunk_mins = 6.0

        kwargs = {
            "audio": audio_path,
            "out_dir": out_dir,
            "language": self._lang_code(),
            "use_whisper": self.use_whisper_var.get(),
            "use_secondary": self.use_secondary_var.get(),
            "whisper_model": self.whisper_model_var.get().strip() or None,
            "whisper_device": self.whisper_device_var.get(),
            "secondary_device": self.secondary_device_var.get(),
            "secondary_quant": self.secondary_quant_var.get(),
            "prompt": self.prompt_var.get().strip() or None,
            "vad": self.vad_var.get(),
            "anti_loop": self.anti_loop_var.get(),
            "make_comparison": self.compare_var.get(),
            "make_proofread_prompt": self.bundle_var.get(),
            "run_llm_proofread": self.run_llm_var.get(),
            "llm_backend": self._llm_backend_key(),
            "llm_url": self.llm_url_var.get().strip() or None,
            "llm_model": self.llm_model_var.get().strip() or None,
            "llm_api_key": self.llm_api_key_var.get().strip() or None,
            "llm_chunk_minutes": chunk_mins,
            "llm_export_srt": self.llm_srt_var.get(),
            "hf_home": Path(self.hf_home_var.get().strip() or str(DEFAULT_HF_HOME)),
            "log": lambda msg: self.log_queue.put(("log", msg)),
            "status": lambda msg: self.log_queue.put(("status", msg)),
            "register_proc": self._set_active_proc,
            "stop_requested": lambda: self.cancel_flag,
        }

        def runner() -> None:
            try:
                res = run_pipeline(**kwargs)
                self.log_queue.put(("done", "cancelled" if res.get("cancelled") else "ok"))
            except Exception as exc:
                self.log_queue.put(("log", f"ERROR: {exc}"))
                self.log_queue.put(("status", f"Error: {exc}"))
                self.log_queue.put(("done", "error"))

        self.worker_thread = threading.Thread(target=runner, daemon=True)
        self.worker_thread.start()

    def _set_active_proc(self, proc: subprocess.Popen | None) -> None:
        self.active_proc = proc

    def _stop(self) -> None:
        self.cancel_flag = True
        self.status_var.set("Cancelling...")
        proc = self.active_proc
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    def _export_srt(self) -> None:
        init_dir = self.out_dir_var.get().strip() or str(Path.cwd())
        proofread = filedialog.askopenfilename(
            title="Select proofread .txt transcript",
            initialdir=init_dir,
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if not proofread:
            return
        primary = filedialog.askopenfilename(
            title="Select primary timestamped .json transcript",
            initialdir=str(Path(proofread).parent),
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not primary:
            return
        out_srt = Path(proofread).with_suffix(".srt")
        try:
            stats = align_and_export(Path(primary), Path(proofread), out_srt)
            msg = (
                f"Exported {stats['cues']} cues ({stats['words']} words, "
                f"ratio {stats['match_ratio']:.3f}) -> {out_srt}"
            )
            self._append_log(msg + "\n")
            self.status_var.set(f"Exported {out_srt.name}")
            messagebox.showinfo("Export Proofread SRT", msg)
        except Exception as exc:
            self._append_log(f"SRT export error: {exc}\n")
            messagebox.showerror("Export Proofread SRT", str(exc))

    def _open_out_dir(self) -> None:
        target = self.out_dir_var.get().strip()
        if not target and self.audio_var.get().strip():
            target = str(Path(self.audio_var.get().strip()).parent)
        if target and Path(target).is_dir():
            os.startfile(target)  # type: ignore[attr-defined]
        else:
            messagebox.showinfo("dual-asr", "No output folder exists yet.")


def main() -> None:
    root = tk.Tk()
    DualAsrApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
