#!/bin/sh
# One-time setup in the current Python environment: the libraries, tinysoundfont's C extension
# (installed without its audio-output dependency, which isn't needed and often fails to build),
# komorebi itself, and the GeneralUser GS SoundFont (~32 MB, downloaded from its author's repository).
set -e
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python3}"
"$PY" -m pip install --upgrade pip >/dev/null
"$PY" -m pip install numpy scipy soundfile
"$PY" -m pip install --no-deps tinysoundfont
"$PY" -m pip install -e .
[ -d .git ] && git config core.hooksPath .githooks   # stops songs from being committed
"$PY" -c "import komorebi.engine as e; print('soundfont:', e.fetch_soundfont())"
echo "ready: $PY -m komorebi render nukumori -o morning.wav"
