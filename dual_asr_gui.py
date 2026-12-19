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
            wraplength=420,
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
        self.root.geometry("960x700")
        self.root.minsize(840, 580)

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
        outer.rowconfigure(4, weight=1)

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
        ttk.Combobox(
            models_lf, textvariable=self.whisper_device_var, values=["cuda", "cpu"], state="readonly", width=6
        ).grid(row=1, column=4, sticky="e", padx=(8, 0), pady=4)

        ToolTip(self.whisper_cb, lambda: self._tooltip_text(self.whisper_model_var.get().strip(), "whisper"))
        ToolTip(self.whisper_info_btn, lambda: self._tooltip_text(self.whisper_model_var.get().strip(), "whisper"))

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

        ToolTip(self.sec_status_lbl, lambda: self._tooltip_text(get_route(self._lang_code()).secondary_model or "", "onnx"))
        ToolTip(self.sec_info_btn, lambda: self._tooltip_text(get_route(self._lang_code()).secondary_model or "", "onnx"))

        # --- Options ---
        opts_lf = ttk.LabelFrame(outer, text="Options", padding=10)
        opts_lf.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        opts_lf.columnconfigure(1, weight=1)

        ttk.Label(opts_lf, text="Whisper prompt / names:").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(opts_lf, textvariable=self.prompt_var).grid(row=0, column=1, columnspan=3, sticky="ew", pady=3)

        flags_row = ttk.Frame(opts_lf)
        flags_row.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))
        ttk.Checkbutton(flags_row, text="Silero VAD filter", variable=self.vad_var).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Checkbutton(flags_row, text="Anti-loop (no prev-text carry)", variable=self.anti_loop_var).pack(
            side=tk.LEFT, padx=(0, 14)
        )
        ttk.Checkbutton(flags_row, text="Comparison report", variable=self.compare_var).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Checkbutton(flags_row, text="Proofreading prompt bundle", variable=self.bundle_var).pack(side=tk.LEFT)

        # --- Buttons ---
        btn_row = ttk.Frame(outer)
        btn_row.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        self.start_btn = ttk.Button(btn_row, text="Start Transcription", command=self._start)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.stop_btn = ttk.Button(btn_row, text="Stop", command=self._stop, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 16))
        ttk.Button(btn_row, text="Export Proofread SRT...", command=self._export_srt).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_row, text="Open Output Folder", command=self._open_out_dir).pack(side=tk.LEFT)

        # --- Log pane ---
        log_lf = ttk.LabelFrame(outer, text="Log", padding=6)
        log_lf.grid(row=4, column=0, sticky="nsew")
        log_lf.columnconfigure(0, weight=1)
        log_lf.rowconfigure(0, weight=1)

        self.log_text = scrolledtext.ScrolledText(
            log_lf, wrap=tk.WORD, font=("Consolas", 9), state=tk.DISABLED, height=16
        )
        self.log_text.grid(row=0, column=0, sticky="nsew")

        # --- Status bar ---
        status_bar = ttk.Label(outer, textvariable=self.status_var, relief=tk.SUNKEN, anchor="w", padding=(6, 2))
        status_bar.grid(row=5, column=0, sticky="ew", pady=(6, 0))

    def _lang_code(self) -> str:
        return self.lang_var.get().split(" — ", 1)[0].strip()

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
