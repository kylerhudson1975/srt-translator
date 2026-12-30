SRT TRANSLATOR
Dynamic-equivalent subtitle translation (free, offline by default): French / Italian / German / Chinese / Cantonese / Japanese  ->  natural spoken English.
Made for 1970s-80s European erotic and exploitation films. Adult dialogue is translated faithfully,
not sanitized. Timestamps are NEVER sent to the AI: they are copied from your original file.
If a long cue is split, the new parts divide that cue's original time span and the cues are renumbered.


FIRST-TIME SETUP
Default engine: OFFLINE (Ollama, free). It runs an uncensored AI model on this PC's graphics card
and processor: no account, no API key, no internet while translating, no cost, nothing sent anywhere.

1. Ollama must be installed: https://ollama.com/download
   (run the installer; nothing else to configure).
2. Double-click "SRT Translator.exe".
   (Windows SmartScreen may say "unknown publisher" the first time because the app is not
   code-signed: click More info > Run anyway.)
3. Press Translate. The app starts Ollama by itself if it isn't running, and downloads the model if
   it is missing (one time, about 17 GB).
   Model: huihui_ai/gemma-4-abliterated:26b-q4_K  (Gemma 4 26B, uncensored "abliterated" build).

OPTIONAL: ONLINE ENGINE (paid by xAI, not needed)
Set "Engine" on the main window to "Online (xAI / OpenAI-compatible)", click Settings, and paste an
API key from https://console.x.ai (Billing > add credit; API Keys > Create). SuperGrok / X Premium do
NOT include API access. Any OpenAI-compatible service works: change Base URL and Model.
The key is stored only on this PC, in  %APPDATA%\SRT Translator\config.json


USING IT — TRANSLATE AN EXISTING SRT
There are two tabs. This one is "Translate an SRT".
1. "Source SRT": Browse to the French/Italian/German/Chinese/Cantonese/Japanese .srt file.
   If the file is named CHINESE.srt or CANTONESE.srt (or ends in .zh.srt / .yue.srt),
   the Source language is picked for you.
2. "Source language": pick French, Italian, German, Chinese or Cantonese.
   Chinese means Mandarin or written Chinese, in Simplified or Traditional characters.
   Cantonese is for spoken Cantonese or Cantonese subtitles.
   Japanese: everyday honorifics (-san, -kun, -chan) are dropped; meaningful titles are rendered in English.
3. "Output SRT": filled in automatically as the same name as the video (for example
   The Night Watch (1976).srt) in that video's folder, so VLC and other players load it
   by themselves. A language code like .en.srt would stop VLC from auto-loading it.
   If the source is an SRT named FRENCH.srt (or Title.fr.srt), the app still uses the
   video's filename when it can find the film in the same folder. Click "Save to..."
   if you want a different folder or name. If that file already exists, the app asks
   Overwrite, Keep both (saves as "Name (2).srt"), or Cancel — it never overwrites quietly.
4. "Film notes": auto-filled from the folder name (title and year). Add character names and
   setting if you know them, e.g. "The Night Watch (1976), French drama; Anna, Louis
   the notary, Marie; a country house for sale." This noticeably improves accuracy.
5. "Character names": optional. Type the names in the film, separated by commas,
   for example "Anna, Louis, Dr. Lang". The translator keeps those spellings exactly
   and corrects close mishearings (like a similar-sounding name for one of them).
   Names are remembered for that film folder the next time you open it.
6. Click "Translate". A progress bar and a live status line show what is happening: when the
   model is loading, which cues are being translated, a running timer, and (after the first
   batch) how long that batch took and about how much time is left. "Cancel" stops immediately
   and tells the model to stop generating.
The original file is never modified. When it finishes, "Open output folder" jumps to the result.


USING IT — MAKE SUBTITLES FROM AUDIO (new in 1.2.0, audio-track picker in 1.2.1)
If a film has no subtitle file, this tab builds a timed .srt from the soundtrack, on this PC,
with no internet after the first download. It uses FFmpeg to pull out the sound, then whisper.cpp
to turn speech into cues. The new source-language .srt can then go through the Translate tab
(or tick "Then translate..." to do that automatically for French, Italian or German).

1. "Video or audio": Browse to the film (or a sound file).
2. "Output SRT": filled in automatically as the language name in capital letters in the
   film's folder, for example FRENCH.srt, ITALIAN.srt, GERMAN.srt, CHINESE.srt, CANTONESE.srt or JAPANESE.srt (or SUBTITLES.srt
   if you leave Language on Auto-detect). "Save to..." lets you pick another place.
   If the file already exists, you get Overwrite / Keep both / Cancel.
3. Engine: GPU (graphics card, fast) or CPU (processor, slower, always works).
   GPU uses your graphics card and is much faster — a one-hour film might take around 5 to 15 minutes. The first time you use GPU, the app downloads the GPU software once (about
   700 MB) and keeps it on this PC. CPU uses only the processor, so it is slower (a film can
   take a few hours), but it always works, even if the graphics card is busy or the GPU
   software is not installed yet.
4. Model: how carefully it listens. A bigger model hears speech more accurately, but it is
   slower and takes more space on your computer. The first time you pick a model, the app
   downloads it once and keeps it on this PC. Recommended default: Large Turbo — nearly the
   accuracy of the biggest model, much faster, and it fits a 4 GB graphics card.
     Tiny — fastest, rough accuracy (~75 MB)
     Base — fast, fair accuracy (~150 MB)
     Small — good balance (~500 MB)
     Medium — slower, more accurate (~1.5 GB)
     Large Turbo (recommended) — nearly the best, fits a 4 GB graphics card (~550 MB)
     Large v3 — most accurate, slowest (~3 GB); may be tight on a 4 GB graphics card
5. Language: Pick the language spoken in the film if you know it — that is more accurate
   than Auto-detect. Auto-detect tries to guess the language for you, which usually works,
   but it can get the language wrong and it takes a little longer.
6. Audio track: Some films have more than one soundtrack: the original language, a dubbed
   version, or a commentary. Pick the one in the language you want subtitles for. The app
   suggests a match from the Language setting above, but you can change it. Labels look
   like:  Track 2: French, AC3 5.1, "Original"
7. Optional: "Only first … minutes" for a quick test. Leave it blank for the whole film.
8. Optional: tick "Then translate the new subtitles to English" (French / Italian / German / Chinese / Cantonese / Japanese).
   The English file is saved as the exact name of the video (Title (1976).srt) in the
   film's folder, so VLC loads it automatically. The French (or Italian, etc.) transcript
   stays FRENCH.srt. If either file already exists, you get Overwrite / Keep both / Cancel.
9. Click "Make subtitles". A progress bar shows download, audio extraction, and transcription.
   "Cancel" stops immediately (the engine is shut down right away).
   The app then drops credit/boilerplate lines (for example "Sous-titrage Société Radio-Canada"),
   collapses repeated or looping lines (a common Whisper glitch over music or silence), and
   merges tiny fragments into readable cues. Whisper is also run so it does not keep the last
   line as context — that is what usually causes those loops — and so non-speech sounds are
   suppressed.

FFmpeg must be installed to pull the sound out of the video. Whisper models and the
GPU/CPU engine live in:
  %APPDATA%\SRT Translator\whisper\


WHAT IT DOES
* Sends the dialogue in small batches (12 cues offline, 40 online), with about 12 previous cues
  (source + English so far) and 6 upcoming source cues as context, so names, tone, gender and
  running jokes stay consistent.
* Then a second cleanup pass re-reads each batch against the French and its neighbours to fix
  meaning, typo repairs, consistency, dropped details, puns, hedges and junk tokens. (Turn this
  off in Settings if you want a faster first draft.)
* Corrects obvious transcription / OCR errors from context. Replies that contain leftover
  non-Latin characters (e.g. a stray Korean letter) are retried, then stripped if they persist.
* Re-flows lines to at most 2 lines of ~42 characters for playback.
* After "Make subtitles from audio", repeated/looping Whisper lines and credit boilerplate
  are removed, and tiny fragments are merged, before the file is saved.
* Cues that are only music symbols or blank are copied as they are.
* Output keeps the original line-ending style (CRLF/LF) and is saved as UTF-8.

NEW SINCE 1.2.10 (version 1.2.22)
* Chinese, Cantonese, and Japanese sources; extra limits on the length of these batches.
* Retries when Ollama stops because the model repeats itself.
* Long cues are shortened, or split into sequential cues of at most two lines of about 42 characters.
  Use --no-split-long-cues to keep the original cue count and timestamps.
* More checks for leftover source-language text, garbled words, filler, and leaked model commentary.
* The window position, size, and maximized state are remembered between launches.
* With local models, translation quality and wording vary from run to run.

PROBLEMS AND SAFETY NETS
* Odd encodings are detected automatically (UTF-8, UTF-8 with BOM, UTF-16, Windows-1252, Latin-1, Chinese GB18030/GBK and Big5, and Japanese CP932/Shift-JIS and EUC-JP).
* Malformed SRTs: missing cue numbers are numbered; timestamps like 00:00:01.5 or 0:0:5,000 are
  repaired; unreadable timestamp lines are skipped. Every repair is listed as a Warning in the log.
  A file with no valid timestamps at all is refused with a clear message.
* If the AI skips cues or returns something unusable, those cues are retried, then retried in
  smaller batches. A cue that still fails keeps its ORIGINAL text (so the SRT stays complete)
  and the log says WARNING.
* Rate limits / network errors are retried automatically with waiting. If it has to give up (bad
  key, no credit, internet down), your progress is saved next to the output file as
  <name>.en.srt.progress.json plus <name>.en.partial.srt (translated cues so far). Press
  Translate again with the same file and language and it RESUMES instead of starting over.
  (These two helper files are deleted automatically once the translation completes.)

SETTINGS
* "Second cleanup pass (recommended)" is on by default. It improves quality and makes a film
  take about 1.5–2 times as long. Uncheck it for a faster first draft.
* Engine (main window): Offline (Ollama, free) = default, or Online (xAI / OpenAI-compatible).
* Offline: model name (drop-down; you can type any Ollama model), Ollama address (default
  http://localhost:11434), cues per request (default 12; smaller = steadier, larger = faster).
  Other models in the list: huihui_ai/gemma-4-abliterated:12b-q4_K (smaller, but slower and less
  accurate on this PC in my test) and mistral-nemo.
* Online: API key, Base URL (default https://api.x.ai/v1), model (default grok-4.7), cues per request.

SPEED (offline, on a laptop with a 4 GB graphics card)
About 1.5-2 seconds per cue for the first pass, then a similar amount for the cleanup pass, once
the model is loaded (the first request after starting Ollama also spends about a minute loading
the model). With the cleanup pass on, a typical film of 1,000-1,500 cues takes roughly
60-90 minutes. Keep other heavy programs (games, video encoding) closed while it runs.
A smaller 12B model is available, but may be slower and less accurate than the default 26B.
"Cancel" stops immediately: the app closes the request so the model stops generating,
instead of waiting for the current batch to finish. Each batch also has a length cap and
a time limit. If a batch runs away or hangs, it is stopped, retried as a smaller batch,
and if that still fails the original text for those cues is kept.

COST
Offline: free. Online: billed by xAI per token (grok-4.7: $2 / $6 per million input / output tokens
when this was built); a film is typically well under a dollar.

NOTES / LIMITS
* The offline model is a little less sharp on subtle idioms and puns than the best online models.
  Always skim the result, especially names, slang and jokes.
* Very long cues (more than ~84 visible characters) may end up with 3 lines.
* Online engine needs internet; offline needs only the first model download.
* Command line (optional):  "SRT Translator.exe" --cli film.srt --lang fr [--out film.srt]
  [--engine ollama|online] [--model NAME] [--notes "..."] [--refine|--no-refine] [--log run.log]
  Make subtitles from audio:
    "SRT Translator.exe" --whisper film.mp4 --lang fr [--out film.srt]
    [--whisper-engine gpu|cpu] [--whisper-model large-v3-turbo-q5_0] [--audio-track N] [--duration 300]
    [--then-translate] [--log run.log]
  (the EXE has no console window, so results go to files; --log writes the log.)

LICENSE
This software is released under the MIT License. Copyright (c) 2026 Kyle R. Hudson.
See the LICENSE file for the full text.
