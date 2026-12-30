import json
import os
import sys

from . import APP_NAME

OLLAMA_MODEL = "huihui_ai/gemma-4-abliterated:26b-q4_K"

DEFAULTS = {
    "engine": "ollama",            # "ollama" (free, offline) or "online" (xAI / OpenAI-compatible)
    "ollama_model": OLLAMA_MODEL,
    "ollama_url": "http://localhost:11434",
    "ollama_batch_size": 12,
    "api_key": "",
    "base_url": "https://api.x.ai/v1",
    "model": "grok-4.7",
    "batch_size": 40,
    "context_cues": 12,
    "lookahead_cues": 6,
    "refine": True,
    "temperature": 0.6,
    "last_language": "fr",
    "whisper_engine": "gpu",
    "whisper_model": "large-v3-turbo-q5_0",
    "whisper_language": "auto",
    "window": None,                # main window: width, height, x, y, maximized
}

OLLAMA_PRESETS = [
    OLLAMA_MODEL,
    "huihui_ai/gemma-4-abliterated:12b-q4_K",
    "mistral-nemo",
]

MODEL_PRESETS = [
    "grok-4.7",
    "grok-4.6",
    "grok-4.5",
    "grok-4.3",
    "grok-4.20-0309-non-reasoning",
]


def config_dir() -> str:
    base = os.environ.get("APPDATA") if sys.platform.startswith("win") else None
    if not base:
        base = os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, APP_NAME)


def config_path() -> str:
    return os.path.join(config_dir(), "config.json")


def load_config() -> dict:
    cfg = dict(DEFAULTS)
    try:
        with open(config_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            cfg.update({k: v for k, v in data.items() if k in DEFAULTS})
            cfg["refine"] = bool(cfg.get("refine", True))
            cfg["context_cues"] = int(cfg.get("context_cues") or 12)
            cfg["lookahead_cues"] = int(cfg.get("lookahead_cues") or 6)
    except (OSError, ValueError):
        pass
    if not cfg["api_key"]:
        cfg["api_key"] = os.environ.get("XAI_API_KEY", "")
    return cfg


def save_window(window: dict) -> None:
    """Update only the window setting, leaving every other saved setting as it is on disk."""
    data = {}
    try:
        with open(config_path(), "r", encoding="utf-8") as f:
            existing = json.load(f)
        if isinstance(existing, dict):
            data = existing
    except FileNotFoundError:
        pass
    out = {k: data.get(k, DEFAULTS[k]) for k in DEFAULTS}
    out["window"] = window
    os.makedirs(config_dir(), exist_ok=True)
    tmp = config_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, config_path())


def save_config(cfg: dict) -> None:
    os.makedirs(config_dir(), exist_ok=True)
    tmp = config_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({k: cfg.get(k, DEFAULTS[k]) for k in DEFAULTS}, f, indent=2)
    os.replace(tmp, config_path())
