# One-time setup on Windows (the counterpart of scripts/mac/setup.sh). From the repository folder:
#   powershell -ExecutionPolicy Bypass -File scripts\windows\setup.ps1
# Creates .venv, installs the libraries (pedalboard and mido are for tools/), tinysoundfont (without its audio-output dependency) and komorebi
# into it, and downloads the GeneralUser GS SoundFont (~32 MB) to %USERPROFILE%\.komorebi\soundfonts.
# tinysoundfont has ready-made Windows builds for Python 3.9-3.12 only; newer versions would need a C++ compiler.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

function Invoke-Checked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $Exe $Arguments" }
}

$venvPython = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
        throw "The Python launcher (py) was not found. Install 64-bit Python 3.12 from https://www.python.org/downloads/"
    }
    $made = $false
    foreach ($version in "3.12", "3.11", "3.10", "3.9") {
        # A version can be listed by the launcher and still not start, so try each one.
        $ErrorActionPreference = "Continue"
        & py "-$version" -c "import sys; sys.exit(sys.maxsize < 2**32)" 2>$null
        $works = $LASTEXITCODE -eq 0
        $ErrorActionPreference = "Stop"
        if ($works) {
            Write-Host "creating .venv with Python $version"
            Invoke-Checked "py" @("-$version", "-m", "venv", ".venv")
            $made = $true
            break
        }
    }
    if (-not $made) { throw "64-bit Python 3.9-3.12 is needed. Install 3.12 from https://www.python.org/downloads/" }
}

Invoke-Checked $venvPython @("-m", "pip", "install", "--quiet", "--upgrade", "pip")
Invoke-Checked $venvPython @("-m", "pip", "install", "numpy", "scipy", "soundfile", "pedalboard", "mido")
Invoke-Checked $venvPython @("-m", "pip", "install", "--no-deps", "--only-binary", ":all:", "tinysoundfont")
Invoke-Checked $venvPython @("-m", "pip", "install", "-e", ".")
if (Test-Path .git) { Invoke-Checked "git" @("config", "core.hooksPath", ".githooks") }  # stops songs from being committed
Invoke-Checked $venvPython @("-c", "import komorebi.engine as e; print('soundfont:', e.fetch_soundfont())")

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "note: ffmpeg was not found; only 'komorebi chiptune' needs it (AAC files for iOS)"
}
Write-Host "ready: .venv\Scripts\python -m komorebi render nukumori -o morning.wav"
