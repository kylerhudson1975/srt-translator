# Build "SRT Translator.exe" (run from this folder; needs Python 3.10+ with Tk).
$ErrorActionPreference = "Stop"
python -m venv .buildvenv
.\.buildvenv\Scripts\python -m pip install --quiet --upgrade pyinstaller
.\.buildvenv\Scripts\python -m unittest discover -s tests
.\.buildvenv\Scripts\python -m PyInstaller --noconfirm --onefile --windowed --name "SRT Translator" --icon "srt_translator\assets\srt_translator.ico" --add-data "srt_translator\assets;srt_translator/assets" run_app.py
Write-Host "Built: dist\SRT Translator.exe"
