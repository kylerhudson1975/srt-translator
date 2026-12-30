"""Tkinter user interface."""
import os
import time
from typing import Optional
import queue
import threading
import tkinter as tk
import webbrowser
from tkinter import filedialog, messagebox, scrolledtext, ttk

from . import APP_NAME, __version__
from .appicon import apply_window_icon
from .cli import make_options, make_provider
from .config import MODEL_PRESETS, OLLAMA_PRESETS, config_path, load_config, save_config
from .engine import Cancelled, notes_from_path, translate_file
from .names import load_names_for, save_names_for
from .jobstatus import build_status_text
from .outpath import (
    default_output_path,
    default_whisper_output,
    keep_both_path,
    language_from_filename,
    source_language_sidecar,
)
from .prompts import LANG_NAMES, TRANSLATE_LANGS
from .providers import FatalError, MockProvider, ProviderError
from .srtfile import SrtError
from .whisper import (
    DEFAULT_MODEL_ID,
    AUDIO_TRACK_HELP,
    CHOOSE_VIDEO_FIRST,
    ENGINE_HELP,
    LANGUAGE_HELP,
    MODEL_HELP,
    READING_TRACKS,
    TRACKS_UNREADABLE,
    WHISPER_ENGINE_LABELS,
    WHISPER_LANGS,
    WHISPER_MODELS,
    WhisperError,
    audio_tracks_for_path,
    format_track_label,
    lang_code_from_name,
    lang_name,
    list_audio_tracks,
    model_by_id,
    model_label,
    pick_default_audio,
    transcribe_file,
)

LANG_ORDER = ["fr", "it", "de", "zh", "yue", "ja"]
ENGINE_LABELS = {"ollama": "Offline (Ollama, free)", "online": "Online (xAI / OpenAI-compatible)"}


class SettingsDialog(tk.Toplevel):
    def __init__(self, parent, cfg):
        super().__init__(parent)
        self.title("Settings")
        self.transient(parent)
        self.resizable(False, False)
        self.cfg = cfg
        self.saved = False
        f = ttk.Frame(self, padding=12)
        f.grid(sticky="nsew")
        self.key = tk.StringVar(value=cfg["api_key"])
        self.url = tk.StringVar(value=cfg["base_url"])
        self.model = tk.StringVar(value=cfg["model"])
        self.batch = tk.StringVar(value=str(cfg["batch_size"]))
        self.o_model = tk.StringVar(value=cfg["ollama_model"])
        self.o_url = tk.StringVar(value=cfg["ollama_url"])
        self.o_batch = tk.StringVar(value=str(cfg["ollama_batch_size"]))
        self.show = tk.BooleanVar(value=False)
        self.refine = tk.BooleanVar(value=bool(cfg.get("refine", True)))
        r = 0
        ttk.Label(f, text="Quality", font=("Segoe UI", 10, "bold")).grid(row=r, column=0, columnspan=3, sticky="w"); r += 1
        ttk.Checkbutton(f, text="Second cleanup pass (recommended)", variable=self.refine).grid(
            row=r, column=0, columnspan=3, sticky="w", pady=(2, 0)); r += 1
        ttk.Label(f, foreground="#555", wraplength=460, justify="left",
                  text="Re-reads each batch of English against the French and neighbouring lines to fix "
                       "meaning, typos, consistency and junk. On by default; a film takes about 1.5–2 times as long.").grid(
            row=r, column=0, columnspan=3, sticky="w", pady=(0, 10)); r += 1
        ttk.Label(f, text="Offline engine (Ollama, free)", font=("Segoe UI", 10, "bold")).grid(row=r, column=0, columnspan=3, sticky="w"); r += 1
        ttk.Label(f, text="Model").grid(row=r, column=0, sticky="w", pady=3)
        ttk.Combobox(f, textvariable=self.o_model, values=OLLAMA_PRESETS, width=49).grid(row=r, column=1, columnspan=2, sticky="we", pady=3); r += 1
        ttk.Label(f, text="Ollama address").grid(row=r, column=0, sticky="w", pady=3)
        ttk.Entry(f, textvariable=self.o_url, width=52).grid(row=r, column=1, columnspan=2, sticky="we", pady=3); r += 1
        ttk.Label(f, text="Cues per request").grid(row=r, column=0, sticky="w", pady=3)
        ttk.Entry(f, textvariable=self.o_batch, width=6).grid(row=r, column=1, sticky="w", pady=3); r += 1
        ttk.Label(f, foreground="#555", wraplength=460, justify="left",
                  text="Runs on this PC: no key, no internet, no cost. A missing model is downloaded automatically "
                       "the first time.").grid(row=r, column=0, columnspan=3, sticky="w", pady=(2, 10)); r += 1
        ttk.Label(f, text="Online engine (xAI / OpenAI-compatible, paid)", font=("Segoe UI", 10, "bold")).grid(row=r, column=0, columnspan=3, sticky="w"); r += 1
        ttk.Label(f, text="API key").grid(row=r, column=0, sticky="w", pady=3)
        self.key_entry = ttk.Entry(f, textvariable=self.key, width=52, show="*")
        self.key_entry.grid(row=r, column=1, columnspan=2, sticky="we", pady=3); r += 1
        ttk.Checkbutton(f, text="Show key", variable=self.show, command=self._toggle).grid(row=r, column=1, sticky="w"); r += 1
        ttk.Label(f, text="Base URL").grid(row=r, column=0, sticky="w", pady=3)
        ttk.Entry(f, textvariable=self.url, width=52).grid(row=r, column=1, columnspan=2, sticky="we", pady=3); r += 1
        ttk.Label(f, text="Model").grid(row=r, column=0, sticky="w", pady=3)
        ttk.Combobox(f, textvariable=self.model, values=MODEL_PRESETS, width=49).grid(row=r, column=1, columnspan=2, sticky="we", pady=3); r += 1
        ttk.Label(f, text="Cues per request").grid(row=r, column=0, sticky="w", pady=3)
        ttk.Entry(f, textvariable=self.batch, width=6).grid(row=r, column=1, sticky="w", pady=3); r += 1
        ttk.Label(f, foreground="#555", wraplength=460, justify="left",
                  text="Only used when the Engine on the main window is set to Online. The key is stored only on "
                       "this PC, in " + config_path()).grid(row=r, column=0, columnspan=3, sticky="w", pady=(6, 8)); r += 1
        b = ttk.Frame(f)
        b.grid(row=r, column=0, columnspan=3, sticky="e")
        ttk.Button(b, text="Get an xAI key...", command=lambda: webbrowser.open("https://console.x.ai")).pack(side="left", padx=4)
        ttk.Button(b, text="Save", command=self._save).pack(side="left", padx=4)
        ttk.Button(b, text="Cancel", command=self.destroy).pack(side="left", padx=4)
        self.grab_set()

    def _toggle(self):
        self.key_entry.configure(show="" if self.show.get() else "*")

    def _save(self):
        try:
            n = int(self.batch.get())
            on = int(self.o_batch.get())
            if not (1 <= n <= 200 and 1 <= on <= 200):
                raise ValueError
        except ValueError:
            messagebox.showerror(APP_NAME, "Cues per request must be a number from 1 to 200.", parent=self)
            return
        self.cfg.update(api_key=self.key.get().strip(), base_url=self.url.get().strip(),
                        model=self.model.get().strip(), batch_size=n, ollama_model=self.o_model.get().strip(),
                        ollama_url=self.o_url.get().strip(), ollama_batch_size=on,
                        refine=bool(self.refine.get()))
        try:
            save_config(self.cfg)
        except OSError as e:
            messagebox.showerror(APP_NAME, f"Could not save settings: {e}", parent=self)
            return
        self.saved = True
        self.destroy()



class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title(f"{APP_NAME} {__version__}")
        apply_window_icon(root)
        root.minsize(740, 640)
        self.cfg = load_config()
        self.q: "queue.Queue" = queue.Queue()
        self.worker = None
        self.cancel_ev = threading.Event()
        self.out_user_edited = False
        self.w_out_user_edited = False
        self._auto_notes = ""
        self._auto_names = ""
        self._names_user_edited = False
        self.use_mock = bool(os.environ.get("SRT_TRANSLATOR_MOCK"))
        self.on_finished = None
        self.busy_mode = None
        self.last_output = ""

        self.src = tk.StringVar()
        self.out = tk.StringVar()
        self.lang = tk.StringVar(value=LANG_NAMES.get(self.cfg.get("last_language"), "French"))
        self.notes = tk.StringVar()
        self.char_names = tk.StringVar()
        self.engine = tk.StringVar(value=ENGINE_LABELS.get(self.cfg.get("engine"), ENGINE_LABELS["ollama"]))

        self.w_src = tk.StringVar()
        self.w_out = tk.StringVar()
        self.w_engine = tk.StringVar(
            value=WHISPER_ENGINE_LABELS.get(self.cfg.get("whisper_engine"), WHISPER_ENGINE_LABELS["gpu"])
        )
        try:
            w_model_id = self.cfg.get("whisper_model") or DEFAULT_MODEL_ID
            w_model_lbl = model_label(w_model_id)
        except WhisperError:
            w_model_id = DEFAULT_MODEL_ID
            w_model_lbl = model_label(w_model_id)
        self.w_model = tk.StringVar(value=w_model_lbl)
        self.w_lang = tk.StringVar(value=lang_name(self.cfg.get("whisper_language") or "auto"))
        self.w_then = tk.BooleanVar(value=False)
        self.w_minutes = tk.StringVar(value="")
        self.w_track = tk.StringVar(value=CHOOSE_VIDEO_FIRST)
        self.w_tracks = []
        self.w_track_user_edited = False

        shell = ttk.Frame(root, padding=12)
        shell.pack(fill="both", expand=True)
        shell.columnconfigure(0, weight=1)
        shell.rowconfigure(1, weight=1)

        nb = ttk.Notebook(shell)
        nb.grid(row=0, column=0, sticky="nsew")
        self.nb = nb

        t_tab = ttk.Frame(nb, padding=8)
        w_tab = ttk.Frame(nb, padding=8)
        nb.add(t_tab, text="Translate an SRT")
        nb.add(w_tab, text="Make subtitles from audio")
        self._build_translate_tab(t_tab)
        self._build_whisper_tab(w_tab)

        bottom = ttk.Frame(shell)
        bottom.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        bottom.columnconfigure(0, weight=1)
        bottom.rowconfigure(1, weight=1)

        bar = ttk.Frame(bottom)
        bar.grid(row=0, column=0, sticky="we")
        self.cancel_btn = ttk.Button(bar, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_btn.pack(side="left")
        ttk.Button(bar, text="Settings...", command=self.settings).pack(side="right")
        self.open_btn = ttk.Button(bar, text="Open output folder", command=self.open_folder, state="disabled")
        self.open_btn.pack(side="right", padx=6)

        self.log = scrolledtext.ScrolledText(bottom, height=12, state="disabled", wrap="word", font=("Consolas", 9))
        self.log.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        self.prog = ttk.Progressbar(bottom, mode="determinate", maximum=100)
        self.prog.grid(row=2, column=0, sticky="we", pady=(8, 2))
        self.status = tk.StringVar(value="Ready.")
        ttk.Label(bottom, textvariable=self.status, justify="left", wraplength=760).grid(
            row=3, column=0, sticky="w", pady=(0, 2))

        self.say("Choose a source SRT to translate, or open Make subtitles from audio to build a new SRT from a film.")
        if not self.use_mock:
            self.say("Default translation engine: Offline (Ollama, free): runs on this PC, no key needed.")
        root.after(100, self.pump)

    def _build_translate_tab(self, f):
        f.columnconfigure(1, weight=1)

        ttk.Label(f, text="Source SRT").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Entry(f, textvariable=self.src).grid(row=0, column=1, sticky="we", padx=6)
        ttk.Button(f, text="Browse...", command=self.pick_src).grid(row=0, column=2)

        ttk.Label(f, text="Source language").grid(row=1, column=0, sticky="w", pady=4)
        lang_box = ttk.Combobox(f, textvariable=self.lang, state="readonly", width=14,
                     values=[LANG_NAMES[k] for k in LANG_ORDER]).grid(row=1, column=1, sticky="w", padx=6)
        self.lang_note = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.lang_note, foreground="#333", wraplength=560, justify="left").grid(
            row=2, column=1, columnspan=2, sticky="w", padx=6)
        self.lang.trace_add("write", lambda *_: self._refresh_lang_note())
        self._refresh_lang_note()
        eng = ttk.Frame(f)
        eng.grid(row=1, column=1, columnspan=2, sticky="e")
        ttk.Label(eng, text="Engine").pack(side="left", padx=6)
        ttk.Combobox(eng, textvariable=self.engine, state="readonly", width=32,
                     values=list(ENGINE_LABELS.values())).pack(side="left")

        ttk.Label(f, text="Output SRT").grid(row=3, column=0, sticky="w", pady=4)
        e = ttk.Entry(f, textvariable=self.out)
        e.grid(row=3, column=1, sticky="we", padx=6)
        e.bind("<Key>", lambda ev: setattr(self, "out_user_edited", True))
        ttk.Button(f, text="Save to...", command=self.pick_out).grid(row=3, column=2)

        ttk.Label(f, text="Film notes", font=("Segoe UI", 10, "bold")).grid(row=4, column=0, sticky="nw", pady=4)
        self.notes_box = tk.Text(f, height=3, wrap="word", font=("Segoe UI", 10))
        self.notes_box.grid(row=4, column=1, columnspan=2, sticky="we", padx=6, pady=4)
        if self.notes.get():
            self.notes_box.insert("1.0", self.notes.get())
        ttk.Label(f, foreground="#333", wraplength=560, justify="left",
                  text="Title, year and setting (auto-filled from the folder name).").grid(
            row=5, column=1, columnspan=2, sticky="w", padx=6)

        ttk.Label(f, text="Character names").grid(row=6, column=0, sticky="w", pady=4)
        names_entry = ttk.Entry(f, textvariable=self.char_names)
        names_entry.grid(row=6, column=1, columnspan=2, sticky="we", padx=6, pady=4)
        names_entry.bind("<Key>", lambda ev: setattr(self, "_names_user_edited", True))
        self._hover_tip(
            names_entry,
            "Optional. Type character names separated by commas, for example: "
            "Doriana, Siro, Dr. Orloff. The translator will keep those spellings "
            "and correct close mishearings (such as Rihanna for Doriana). "
            "Names are remembered for this film the next time you open it.",
        )
        ttk.Label(f, foreground="#333", wraplength=560, justify="left",
                  text="Optional. Comma-separated names to keep exactly, e.g. Doriana, Siro, Dr. Orloff. "
                       "Also corrects close mishearings (like Rihanna → Doriana). "
                       "Remembered for this film.").grid(
            row=7, column=1, columnspan=2, sticky="w", padx=6)

        bar = ttk.Frame(f)
        bar.grid(row=8, column=0, columnspan=3, sticky="we", pady=8)
        self.run_btn = ttk.Button(bar, text="Translate", command=self.start)
        self.run_btn.pack(side="left")

    def _help_label(self, parent, text, **grid):
        lbl = ttk.Label(parent, foreground="#333", wraplength=620, justify="left", text=text)
        lbl.grid(**grid)
        return lbl

    def _hover_tip(self, widget, text: str):
        """Simple tooltip shown while the pointer is over widget."""
        tip = {"win": None}

        def show(_event=None):
            if tip["win"] is not None or not text:
                return
            x = widget.winfo_rootx() + 12
            y = widget.winfo_rooty() + widget.winfo_height() + 4
            win = tk.Toplevel(widget)
            win.wm_overrideredirect(True)
            win.wm_geometry(f"+{x}+{y}")
            lbl = tk.Label(
                win, text=text, justify="left", relief="solid", borderwidth=1,
                background="#ffffe8", foreground="#222", wraplength=380,
                font=("Segoe UI", 9), padx=7, pady=5,
            )
            lbl.pack()
            tip["win"] = win

        def hide(_event=None):
            win = tip["win"]
            if win is not None:
                win.destroy()
                tip["win"] = None

        widget.bind("<Enter>", show, add="+")
        widget.bind("<Leave>", hide, add="+")

    def _build_whisper_tab(self, f):
        f.columnconfigure(1, weight=1)

        ttk.Label(f, text="Video or audio").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Entry(f, textvariable=self.w_src).grid(row=0, column=1, sticky="we", padx=6)
        ttk.Button(f, text="Browse...", command=self.pick_w_src).grid(row=0, column=2)

        ttk.Label(f, text="Output SRT").grid(row=1, column=0, sticky="w", pady=4)
        e = ttk.Entry(f, textvariable=self.w_out)
        e.grid(row=1, column=1, sticky="we", padx=6)
        e.bind("<Key>", lambda ev: setattr(self, "w_out_user_edited", True))
        ttk.Button(f, text="Save to...", command=self.pick_w_out).grid(row=1, column=2)

        ttk.Label(f, text="Engine").grid(row=2, column=0, sticky="w", pady=(10, 0))
        ttk.Combobox(f, textvariable=self.w_engine, state="readonly", width=44,
                     values=list(WHISPER_ENGINE_LABELS.values())).grid(
            row=2, column=1, columnspan=2, sticky="w", padx=6, pady=(10, 0))
        self._help_label(f, ENGINE_HELP, row=3, column=1, columnspan=2, sticky="w", padx=6, pady=(2, 8))

        ttk.Label(f, text="Model").grid(row=4, column=0, sticky="nw", pady=(4, 0))
        ttk.Combobox(f, textvariable=self.w_model, state="readonly", width=70,
                     values=[m["label"] for m in WHISPER_MODELS]).grid(
            row=4, column=1, columnspan=2, sticky="w", padx=6, pady=(4, 0))
        self.w_model_help = self._help_label(
            f, MODEL_HELP, row=5, column=1, columnspan=2, sticky="w", padx=6, pady=(2, 2))
        self.w_model_detail = self._help_label(
            f, model_by_id(self._w_model_id())["help"], row=6, column=1, columnspan=2, sticky="w", padx=6, pady=(0, 8))
        self.w_model.trace_add("write", lambda *_: self._refresh_model_help())

        ttk.Label(f, text="Language").grid(row=7, column=0, sticky="w", pady=(4, 0))
        ttk.Combobox(f, textvariable=self.w_lang, state="readonly", width=24,
                     values=[n for _, n in WHISPER_LANGS]).grid(
            row=7, column=1, columnspan=2, sticky="w", padx=6, pady=(4, 0))
        self._help_label(f, LANGUAGE_HELP, row=8, column=1, columnspan=2, sticky="w", padx=6, pady=(2, 8))
        self.w_lang_box = None
        # Language changes can re-suggest an audio track if the user hasn't picked one.
        self.w_lang.trace_add("write", lambda *_: self._on_w_lang_change())

        ttk.Label(f, text="Audio track").grid(row=9, column=0, sticky="w", pady=(4, 0))
        self.w_track_box = ttk.Combobox(f, textvariable=self.w_track, state="readonly", width=70, values=())
        self.w_track_box.grid(row=9, column=1, columnspan=2, sticky="we", padx=6, pady=(4, 0))
        self.w_track_box.bind("<<ComboboxSelected>>", lambda ev: setattr(self, "w_track_user_edited", True))
        self._help_label(f, AUDIO_TRACK_HELP, row=10, column=1, columnspan=2, sticky="w", padx=6, pady=(2, 8))

        ttk.Label(f, text="Test clip").grid(row=11, column=0, sticky="w", pady=4)
        mins = ttk.Frame(f)
        mins.grid(row=11, column=1, sticky="w", padx=6)
        ttk.Entry(mins, textvariable=self.w_minutes, width=6).pack(side="left")
        ttk.Label(mins, text="minutes only (leave blank for the whole film)").pack(side="left", padx=6)
        self._help_label(
            f, "Useful for a quick test. Leave this empty to subtitle the whole file.",
            row=12, column=1, columnspan=2, sticky="w", padx=6, pady=(0, 8))

        ttk.Checkbutton(
            f, text="Then translate the new subtitles to English (French, Italian, German, Chinese or Cantonese films; uses the Translate tab settings)",
            variable=self.w_then,
        ).grid(row=13, column=0, columnspan=3, sticky="w", pady=(4, 4))

        bar = ttk.Frame(f)
        bar.grid(row=14, column=0, columnspan=3, sticky="we", pady=8)
        self.w_run_btn = ttk.Button(bar, text="Make subtitles", command=self.start_whisper)
        self.w_run_btn.pack(side="left")

        # Probe tracks whenever the path changes (Browse, paste, or type), not only on Browse.
        self.w_src.trace_add("write", lambda *_: self._on_w_src_change())

    def _refresh_model_help(self):
        try:
            self.w_model_detail.configure(text=model_by_id(self._w_model_id())["help"])
        except (WhisperError, tk.TclError):
            pass

    def _w_engine_code(self):
        for k, v in WHISPER_ENGINE_LABELS.items():
            if v == self.w_engine.get():
                return k
        return "gpu"

    def _w_model_id(self):
        label = self.w_model.get()
        for m in WHISPER_MODELS:
            if m["label"] == label or m["id"] == label:
                return m["id"]
        return DEFAULT_MODEL_ID

    def _w_lang_code(self):
        return lang_code_from_name(self.w_lang.get())

    def _on_w_lang_change(self):
        path = (self.w_src.get() or "").strip()
        if path and not getattr(self, "w_out_user_edited", False):
            self.w_out.set(default_whisper_output(path, self._w_lang_code()))
        if getattr(self, "w_tracks", None) and not self.w_track_user_edited:
            self._select_default_track()

    def _on_w_src_change(self, *_):
        path = (self.w_src.get() or "").strip()
        if path and os.path.isfile(path) and not getattr(self, "w_out_user_edited", False):
            self.w_out.set(default_whisper_output(path, self._w_lang_code()))
        prev = getattr(self, "_track_after", None)
        if prev:
            try:
                self.root.after_cancel(prev)
            except Exception:
                pass
        # Browse sets the full path at once; typing is debounced.
        delay = 0 if path and os.path.isfile(path) else 350
        self._track_after = self.root.after(delay, lambda: self._refresh_audio_tracks(self.w_src.get().strip()))

    def _refresh_audio_tracks(self, path: str):
        """Probe the file and fill the Audio track dropdown."""
        path = (path or "").strip()
        self.w_tracks = []
        self.w_track_user_edited = False
        if not path or not os.path.isfile(path):
            self.w_track_box.configure(values=())
            self.w_track.set(CHOOSE_VIDEO_FIRST)
            self._track_token = getattr(self, "_track_token", 0) + 1
            return
        token = getattr(self, "_track_token", 0) + 1
        self._track_token = token
        self.w_track_box.configure(values=())
        self.w_track.set(READING_TRACKS)

        def work():
            tracks, err = audio_tracks_for_path(path)

            def apply():
                if getattr(self, "_track_token", 0) != token:
                    return
                if (self.w_src.get() or "").strip() != path:
                    return
                self._apply_audio_tracks(tracks, err)

            try:
                self.root.after(0, apply)
            except Exception:
                apply()

        threading.Thread(target=work, daemon=True).start()

    def _apply_audio_tracks(self, tracks, err):
        if err or not tracks:
            self.w_tracks = []
            self.w_track_box.configure(values=())
            self.w_track.set(err or TRACKS_UNREADABLE)
            if err and err != CHOOSE_VIDEO_FIRST:
                self.say(err)
            return
        self.w_tracks = tracks
        labels = [format_track_label(tr) for tr in tracks]
        self.w_track_box.configure(values=labels)
        self._select_default_track()
        if len(tracks) == 1:
            self.say("This file has one soundtrack: " + labels[0])
        else:
            self.say(f"This file has {len(tracks)} soundtracks. Suggested: " + self.w_track.get())

    def _select_default_track(self):
        if not self.w_tracks:
            return
        idx = pick_default_audio(self.w_tracks, self._w_lang_code())
        idx = max(0, min(idx, len(self.w_tracks) - 1))
        self.w_track.set(format_track_label(self.w_tracks[idx]))

    def _w_audio_index(self):
        """0-based audio stream index, or None to let the engine choose."""
        if not self.w_tracks:
            return None
        label = self.w_track.get()
        for tr in self.w_tracks:
            if format_track_label(tr) == label:
                return tr.audio_index
        return pick_default_audio(self.w_tracks, self._w_lang_code())

    def _w_duration_s(self):
        raw = self.w_minutes.get().strip()
        if not raw:
            return None
        try:
            n = float(raw)
        except ValueError:
            raise ValueError("minutes")
        if n <= 0:
            return None
        return n * 60.0

    # ---- helpers
    def say(self, msg):
        self.log.configure(state="normal")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def engine_code(self):
        for k, v in ENGINE_LABELS.items():
            if v == self.engine.get():
                return k
        return "ollama"

    SOURCE_LANG_NOTES = {
        "Chinese": (
            "Chinese: Mandarin or written Chinese, in Simplified or Traditional characters. "
            "Files saved as GB18030 or Big5 are read correctly too. A transcript made from the "
            "audio is saved as CHINESE.srt."
        ),
        "Cantonese": (
            "Cantonese: spoken Cantonese or Cantonese subtitles, in Simplified or Traditional "
            "characters. A transcript made from the audio is saved as CANTONESE.srt. "
            "For Cantonese audio, use the Large Turbo or Large v3 Whisper model."
        ),
    }

    def _refresh_lang_note(self):
        if hasattr(self, "lang_note"):
            self.lang_note.set(self.SOURCE_LANG_NOTES.get(self.lang.get(), ""))

    def lang_code(self):
        for k, v in LANG_NAMES.items():
            if v == self.lang.get():
                return k
        return "fr"

    def _notes_text(self) -> str:
        if hasattr(self, "notes_box"):
            return self.notes_box.get("1.0", "end").strip()
        return self.notes.get().strip()

    def _set_notes(self, text: str):
        self.notes.set(text)
        if hasattr(self, "notes_box"):
            self.notes_box.delete("1.0", "end")
            if text:
                self.notes_box.insert("1.0", text)

    def _names_text(self) -> str:
        return (self.char_names.get() if hasattr(self, "char_names") else "").strip()

    def _load_names_for_src(self, path: str):
        saved = load_names_for(path) if path else ""
        current = self._names_text()
        if saved and (not current or current == self._auto_names or not self._names_user_edited):
            self.char_names.set(saved)
            self._auto_names = saved
            self._names_user_edited = False
        elif not saved and current == self._auto_names:
            self.char_names.set("")
            self._auto_names = ""
            self._names_user_edited = False

    def _remember_names(self, path: str):
        if not path:
            return
        try:
            save_names_for(path, self._names_text())
        except OSError:
            pass

    def pick_src(self):
        p = filedialog.askopenfilename(title="Select source SRT",
                                       filetypes=[("SubRip subtitles", "*.srt"), ("All files", "*.*")])
        if p:
            self.src.set(p)
            if not self.out_user_edited or not self.out.get():
                self.out.set(default_output_path(p))
                self.out_user_edited = False
            guessed = notes_from_path(p)
            current = self._notes_text()
            if guessed and (not current or current == self._auto_notes):
                self._set_notes(guessed)
                self._auto_notes = guessed
            self._load_names_for_src(p)
            guessed_lang = language_from_filename(p)
            if guessed_lang:
                self.lang.set(guessed_lang)

    def pick_out(self):
        init = self.out.get() or "translation.en.srt"
        p = filedialog.asksaveasfilename(title="Save English SRT as", defaultextension=".srt",
                                         initialfile=os.path.basename(init),
                                         initialdir=os.path.dirname(init) or None,
                                         filetypes=[("SubRip subtitles", "*.srt")])
        if p:
            self.out.set(p)
            self.out_user_edited = True

    def pick_w_src(self):
        p = filedialog.askopenfilename(
            title="Select a video or audio file",
            filetypes=[
                ("Video or audio", "*.mp4 *.mkv *.avi *.mov *.webm *.m4v *.wmv *.mpg *.mpeg *.ts *.wav *.mp3 *.flac *.m4a *.aac *.ogg"),
                ("Video", "*.mp4 *.mkv *.avi *.mov *.webm *.m4v *.wmv"),
                ("Audio", "*.wav *.mp3 *.flac *.m4a *.aac *.ogg"),
                ("All files", "*.*"),
            ],
        )
        if p:
            # Setting the path fills the default FRENCH.srt (etc.) and probes tracks
            # via the w_src trace — do not call default_whisper_output only here,
            # or a typo in that name would leave the dropdown stuck.
            if not getattr(self, "w_out_user_edited", False):
                self.w_out_user_edited = False
            self.w_src.set(p)
            self._refresh_audio_tracks(p)

    def pick_w_out(self):
        init = self.w_out.get() or "subtitles.srt"
        p = filedialog.asksaveasfilename(
            title="Save source-language SRT as", defaultextension=".srt",
            initialfile=os.path.basename(init),
            initialdir=os.path.dirname(init) or None,
            filetypes=[("SubRip subtitles", "*.srt")],
        )
        if p:
            self.w_out.set(p)
            self.w_out_user_edited = True

    def settings(self):
        d = SettingsDialog(self.root, self.cfg)
        self.root.wait_window(d)
        if d.saved:
            self.say("Settings saved.")

    def open_folder(self):
        p = self.last_output or self.out.get() or self.w_out.get()
        folder = os.path.dirname(os.path.abspath(p)) if p else ""
        if os.path.isdir(folder):
            try:
                os.startfile(folder)  # Windows only
            except AttributeError:
                pass

    def _confirm_output(self, path: str, src: str = "", kind: str = "file") -> Optional[str]:
        """If path exists, ask Overwrite / Keep both / Cancel. Returns the path to use, or None."""
        path = (path or "").strip()
        if not path:
            return path
        same = bool(src) and os.path.abspath(path) == os.path.abspath(src)
        if not os.path.exists(path) and not same:
            return path
        # A previous translate run left a progress file: resume without prompting.
        if (not same) and os.path.exists(path + ".progress.json"):
            return path
        other = keep_both_path(path)
        msg = f"{path}\n\nalready exists."
        if same:
            msg = f"{path}\n\nis the same as the source file, so it cannot be overwritten."
        d = tk.Toplevel(self.root)
        d.title(APP_NAME)
        d.transient(self.root)
        d.resizable(False, False)
        ttk.Label(d, text=msg, justify="left", wraplength=520).grid(
            row=0, column=0, columnspan=3, padx=16, pady=(16, 8), sticky="w")
        result = {"value": None}

        def choose(val):
            result["value"] = val
            d.destroy()

        btn = ttk.Frame(d)
        btn.grid(row=1, column=0, columnspan=3, padx=16, pady=(4, 16), sticky="e")
        if not same:
            ttk.Button(btn, text="Overwrite", command=lambda: choose("overwrite")).pack(side="left", padx=4)
        ttk.Button(btn, text="Keep both", command=lambda: choose("keep")).pack(side="left", padx=4)
        ttk.Button(btn, text="Cancel", command=lambda: choose(None)).pack(side="left", padx=4)
        ttk.Label(d, foreground="#333", text=f'Keep both saves as:\n{other}',
                  justify="left", wraplength=520).grid(
            row=2, column=0, columnspan=3, padx=16, pady=(0, 12), sticky="w")
        d.grab_set()
        self.root.wait_window(d)
        if result["value"] == "overwrite":
            return path
        if result["value"] == "keep":
            return other
        return None

    # ---- running
    def start(self):
        src, out = self.src.get().strip(), self.out.get().strip()
        if not src or not os.path.isfile(src):
            messagebox.showerror(APP_NAME, "Please choose an existing source SRT file.")
            return
        if not out:
            out = default_output_path(src)
            self.out.set(out)
        self.cfg["engine"] = self.engine_code()
        if self.cfg["engine"] == "online" and not self.cfg["api_key"] and not self.use_mock:
            messagebox.showinfo(APP_NAME, "Please enter your API key in Settings first.")
            self.settings()
            if not self.cfg["api_key"]:
                return
            self.cfg["engine"] = self.engine_code()
        chosen = self._confirm_output(out, src)
        if chosen is None:
            return
        out = chosen
        self.out.set(out)
        self.cfg["last_language"] = self.lang_code()
        try:
            save_config(self.cfg)
        except OSError:
            pass
        self._set_busy("translate")
        self.say("-" * 60)
        self._remember_names(src)
        opts = make_options(self.cfg, self._notes_text(), self._names_text())
        lang = self.lang_code()
        cfg = dict(self.cfg)
        mock = self.use_mock

        def work():
            q = self.q
            try:
                prov = make_provider(cfg, mock, lambda m: q.put(("log", m)), self.cancel_ev)
                self._active_provider = prov
                res = translate_file(src, lang, out, prov, opts, log=lambda m: q.put(("log", m)),
                                     progress=lambda d, t: q.put(("progress", (d, t))),
                                     status=lambda info: q.put(("tstatus", info)),
                                     cancel=self.cancel_ev)
                q.put(("done", res))
            except Cancelled:
                q.put(("cancelled", None))
            except (SrtError, FatalError, ProviderError) as e:
                q.put(("error", str(e)))
            except Exception as e:  # unexpected: never crash silently
                q.put(("error", f"Unexpected error: {type(e).__name__}: {e}"))
            finally:
                if getattr(self, "_active_provider", None) is not None:
                    self._active_provider = None

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def start_whisper(self):
        src, out = self.w_src.get().strip(), self.w_out.get().strip()
        if not src or not os.path.isfile(src):
            messagebox.showerror(APP_NAME, "Please choose an existing video or audio file.")
            return
        lang = self._w_lang_code()
        if not out:
            out = default_whisper_output(src, lang)
            self.w_out.set(out)
        try:
            duration_s = self._w_duration_s()
        except ValueError:
            messagebox.showerror(APP_NAME, "“Only first … minutes” must be a number, or left blank.")
            return
        if self.w_then.get() and lang != "auto" and lang not in TRANSLATE_LANGS:
            if not messagebox.askyesno(
                APP_NAME,
                "Then translate to English only works for French, Italian, German, Chinese or Cantonese. "
                "Make the source-language subtitles without translating?",
            ):
                return
        then = bool(self.w_then.get())
        en_out = None
        if then:
            # English is the file VLC should auto-load (video name + .srt).
            # The transcript stays FRENCH.srt (etc.) so the two do not collide.
            en_out = default_output_path(src)
            if os.path.abspath(out) == os.path.abspath(en_out):
                out = default_whisper_output(src, lang) if lang and lang != "auto" else source_language_sidecar(src)
                if os.path.abspath(out) == os.path.abspath(en_out):
                    out = source_language_sidecar(src)
        chosen = self._confirm_output(out, src)
        if chosen is None:
            return
        out = chosen
        self.w_out.set(en_out or out)
        if en_out:
            en_chosen = self._confirm_output(en_out, out)
            if en_chosen is None:
                return
            en_out = en_chosen
        self.cfg["whisper_engine"] = self._w_engine_code()
        self.cfg["whisper_model"] = self._w_model_id()
        self.cfg["whisper_language"] = lang
        try:
            save_config(self.cfg)
        except OSError:
            pass
        audio_index = self._w_audio_index()
        self._set_busy("whisper")
        self.say("-" * 60)
        self.say("Making subtitles from audio (runs on this PC, no internet after the first download).")
        cfg = dict(self.cfg)
        notes = self._notes_text()
        names = self._names_text()
        self._remember_names(src)
        mock = self.use_mock

        def work():
            q = self.q
            try:
                res = transcribe_file(
                    src, out,
                    engine=cfg.get("whisper_engine") or "gpu",
                    model_id=cfg.get("whisper_model") or DEFAULT_MODEL_ID,
                    language=lang,
                    duration_s=duration_s,
                    audio_index=audio_index,
                    log=lambda m: q.put(("log", m)),
                    progress=lambda f, m: q.put(("wprogress", (f, m))),
                    cancel=self.cancel_ev,
                )
                if then:
                    tlang = res.language if res.language in TRANSLATE_LANGS else None
                    if not tlang:
                        q.put(("log", "Skipping English translation: the soundtrack was not French, Italian, German, Chinese or Cantonese."))
                        q.put(("wdone", res))
                        return
                    dest = en_out or default_output_path(src)
                    q.put(("log", f"Translating the new subtitles to English ({tlang})..."))
                    opts = make_options(cfg, notes, names)
                    prov = make_provider(cfg, mock, lambda m: q.put(("log", m)), self.cancel_ev)
                    self._active_provider = prov
                    tres = translate_file(
                        res.output, tlang, dest, prov, opts,
                        log=lambda m: q.put(("log", m)),
                        progress=lambda d, t: q.put(("progress", (d, t))),
                        status=lambda info: q.put(("tstatus", info)),
                        cancel=self.cancel_ev,
                    )
                    q.put(("done", tres))
                else:
                    q.put(("wdone", res))
            except Cancelled:
                q.put(("cancelled", "whisper"))
            except (WhisperError, SrtError, FatalError, ProviderError) as e:
                q.put(("error", str(e)))
            except Exception as e:
                q.put(("error", f"Unexpected error: {type(e).__name__}: {e}"))
            finally:
                if getattr(self, "_active_provider", None) is not None:
                    self._active_provider = None

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def cancel(self):
        self.cancel_ev.set()
        self.cancel_btn.configure(state="disabled")
        prov = getattr(self, "_active_provider", None)
        if prov is not None and hasattr(prov, "abort"):
            try:
                prov.abort()
            except Exception:
                pass
        self.status.set("Cancelling… stopping now.")

    def _set_busy(self, mode):
        self.busy_mode = mode
        self._active_provider = None
        self.cancel_ev = threading.Event()
        self.run_btn.configure(state="disabled")
        self.w_run_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.open_btn.configure(state="disabled")
        self._job = {
            "phase": "loading" if mode == "translate" else "whisper",
            "message": "Loading translation model…" if mode == "translate" else "Working…",
            "start": time.time(),
            "tick": 0,
            "done": 0,
            "total": 0,
            "cues_done": 0,
            "cues_total": 0,
            "batch_seconds": None,
            "eta_seconds": None,
            "words_so_far": 0,
        }
        self._pulse_on()
        self._refresh_job_status()
        after = getattr(self, "_job_after", None)
        if after:
            try:
                self.root.after_cancel(after)
            except Exception:
                pass
        self._job_after = self.root.after(500, self._tick_job)

    def _idle(self):
        self._active_provider = None
        self.busy_mode = None
        self.run_btn.configure(state="normal")
        self.w_run_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")
        after = getattr(self, "_job_after", None)
        if after:
            try:
                self.root.after_cancel(after)
            except Exception:
                pass
        self._job_after = None
        self._pulse_off()
        self._job = None

    def _pulse_on(self):
        try:
            self.prog.stop()
        except Exception:
            pass
        self.prog.configure(mode="indeterminate", maximum=100)
        self.prog.start(12)

    def _pulse_off(self):
        try:
            self.prog.stop()
        except Exception:
            pass
        self.prog.configure(mode="determinate", maximum=100)

    def _tick_job(self):
        if not self.busy_mode or not getattr(self, "_job", None):
            return
        self._job["tick"] = self._job.get("tick", 0) + 1
        self._refresh_job_status()
        self._job_after = self.root.after(500, self._tick_job)

    def _refresh_job_status(self):
        job = getattr(self, "_job", None)
        if not job:
            return
        elapsed = time.time() - job.get("start", time.time())
        self.status.set(build_status_text(job, elapsed, job.get("tick", 0)))

    def _apply_job_info(self, info: dict):
        job = getattr(self, "_job", None)
        if not job or not info:
            return
        # A stream tick may send message=None; keep the current stage text.
        if info.get("message"):
            job["message"] = info["message"]
        for key in ("phase", "done", "total", "cues_done", "cues_total",
                    "batch_seconds", "eta_seconds", "words_so_far"):
            if key in info and info[key] is not None:
                job[key] = info[key]
        done, total = job.get("done") or 0, job.get("total") or 0
        if total and done:
            # Keep the bouncing bar until the first batch reports back, so the
            # window never looks frozen at "0 of N".
            if str(self.prog.cget("mode")) != "determinate":
                self._pulse_off()
            self.prog["value"] = max(0, min(100, 100.0 * float(done) / float(total)))
        self._refresh_job_status()

    def pump(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self.say(val)
                elif kind == "tstatus":
                    self._apply_job_info(val or {})
                elif kind == "progress":
                    d, t = val
                    self._apply_job_info({"done": d, "total": t})
                elif kind == "wprogress":
                    frac, msg = val
                    self._pulse_off()
                    self.prog["value"] = max(0, min(100, 100.0 * float(frac)))
                    if getattr(self, "_job", None):
                        self._job["message"] = msg
                        self._job["phase"] = "whisper"
                        self._refresh_job_status()
                    else:
                        self.status.set(msg)
                elif kind == "wdone":
                    self.prog["value"] = 100
                    self.status.set("Finished.")
                    self.last_output = val.output
                    self.say(f"Finished: {val.cues} subtitle cues written in {val.seconds:.1f}s.")
                    self.say("Saved: " + val.output)
                    self._idle()
                    self.open_btn.configure(state="normal")
                    if self.on_finished:
                        self.on_finished(True)
                elif kind == "done":
                    self.prog["value"] = 100
                    self.status.set("Finished.")
                    self.last_output = val["output"]
                    msg = (f"Finished: {val['translated']} of {val['cues']} cues translated"
                           + (f", {val['failed']} left in the original language" if val["failed"] else "")
                           + f". {val['requests']} requests, {val['tokens_in']:,} tokens in / {val['tokens_out']:,} out.")
                    self.say(msg)
                    self.say("Saved: " + val["output"])
                    self._idle()
                    self.open_btn.configure(state="normal")
                    if self.on_finished:
                        self.on_finished(True)
                elif kind == "cancelled":
                    if val == "whisper" or self.busy_mode == "whisper":
                        self.status.set("Cancelled.")
                        self.say("Cancelled.")
                    else:
                        self.status.set("Cancelled. Run again to resume where it stopped.")
                        self.say("Cancelled. Progress was saved; press Translate again to resume.")
                    self._idle()
                    if self.on_finished:
                        self.on_finished(False)
                elif kind == "error":
                    self.status.set("Stopped with an error.")
                    self.say("ERROR: " + val)
                    if self.busy_mode != "whisper":
                        self.say("Progress was saved; fix the problem and press Translate to resume.")
                    self._idle()
                    messagebox.showerror(APP_NAME, val)
                    if self.on_finished:
                        self.on_finished(False)
        except queue.Empty:
            pass
        self.root.after(100, self.pump)


def main():
    root = tk.Tk()
    app = App(root)
    from .windowstate import WindowMemory
    WindowMemory(root, app)
    root.mainloop()
    return 0


def selftest(argv):
    """Drive the real GUI with the mock provider, then exit. Used to verify the packaged EXE."""
    os.environ["SRT_TRANSLATOR_MOCK"] = "1"
    src, out = argv[0], argv[1]
    root = tk.Tk()
    app = App(root)
    result = {}
    app.src.set(src)
    app.out.set(out)
    app.out_user_edited = True

    def fin(ok):
        result["ok"] = ok
        root.after(200, root.destroy)
    app.on_finished = fin
    # avoid modal dialogs in the self-test
    messagebox.askyesno = lambda *a, **k: True
    root.after(300, app.start)
    root.after(60000, root.destroy)
    root.mainloop()
    print("GUI selftest:", "OK" if result.get("ok") else "FAILED")
    return 0 if result.get("ok") else 1
