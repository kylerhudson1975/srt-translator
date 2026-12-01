# SRT Translator

A desktop app that translates existing subtitles into natural spoken English, and can also build a timed `.srt` from a film’s soundtrack. It is made for 1970s–80s European cinema (including erotic and exploitation films): adult dialogue is translated faithfully, not sanitized.

The default translation engine is **offline** (Ollama, free). Cue numbers and timestamps are never sent to the model — they are copied from your original file, and only the dialogue is replaced.

![SRT Translator](assets/social-preview.png)

## What it does

- **Translate an SRT** from French, Italian, or German into natural, idiomatic English (dynamic equivalence), in batches with neighbouring-cue context and an optional cleanup pass.
- **Make subtitles from audio** with [whisper.cpp](https://github.com/ggerganov/whisper.cpp) (GPU or CPU). It pulls the soundtrack with FFmpeg, then transcribes it on this PC.
- **VLC-friendly naming.** The English file defaults to the video’s exact name, for example `The Night Watch (1976).srt`, with no language code, so players auto-load it. Whisper output defaults to `FRENCH.srt` / `ITALIAN.srt` / `GERMAN.srt` (or `SUBTITLES.srt` for auto-detect). Existing files are never overwritten without asking (Overwrite / Keep both / Cancel).
- **Character names.** An optional comma-separated box (for example `Anna, Louis, Dr. Lang`) tells the translator to keep those spellings and to correct close mishearings. Names are remembered per film folder.
- A live status line shows model load, cue progress, a timer, and an ETA. Cancel stops the in-flight request immediately.

A longer end-user guide, including Settings and the command-line options, is in [README.txt](README.txt).

## Requirements

- **Python 3.10+** with Tk (to run from source or to build the Windows EXE).
- **[Ollama](https://ollama.com/download)** for the default offline engine. The app can start Ollama itself and will download the default model on first use (`huihui_ai/gemma-4-abliterated:26b-q4_K`, about 17 GB).
- **[FFmpeg](https://ffmpeg.org/)** to extract audio when making subtitles from a video.
- An optional **online** engine (xAI or any OpenAI-compatible API). The API key, if you use one, is stored only on your PC in `%APPDATA%\SRT Translator\config.json` (or `~/.config/SRT Translator/` on other systems). It is never committed here.

There are no Python package dependencies to install for running from source. Whisper models and the whisper.cpp engine are downloaded by the app on first use into the same config directory.

## Run from source

```bash
python3 -m srt_translator
# or
python3 run_app.py
```

Translate an existing SRT:

```bash
python3 -m srt_translator --cli path/to/source.srt --lang fr --out path/to/movie.srt
```

Make subtitles from a video, then translate:

```bash
python3 -m srt_translator --whisper path/to/movie.mkv --lang fr --then-translate
```

Add `--names "Anna, Louis, Dr. Lang"` to keep character names consistent. See `python3 -m srt_translator --help` and README.txt for the full flag list.

## Tests

```bash
python3 -m unittest discover -s tests
```

## Build the Windows EXE (PyInstaller)

From a Windows machine with Python 3.10+ and Tk, in this folder:

```powershell
.\build.ps1
```

Or by hand:

```powershell
python -m venv .buildvenv
.\.buildvenv\Scripts\python -m pip install --upgrade pyinstaller
.\.buildvenv\Scripts\python -m unittest discover -s tests
.\.buildvenv\Scripts\python -m PyInstaller --noconfirm --onefile --windowed --name "SRT Translator" --icon "srt_translator\assets\srt_translator.ico" --add-data "srt_translator\assets;srt_translator/assets" run_app.py
```

The EXE is written to `dist\SRT Translator.exe`. App icons live in `srt_translator/assets/` (`.ico` and `.png`); larger previews are in `assets/`.

Windows SmartScreen may say “unknown publisher” the first time you open an unsigned build: More info → Run anyway.

## License

This project is released under the [MIT License](LICENSE). Copyright (c) 2026 Kyle R. Hudson.
