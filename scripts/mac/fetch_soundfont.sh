#!/bin/sh
# Downloads the GeneralUser GS SoundFont (S. Christian Collins, ~32 MB) and its licence to ~/.komorebi/soundfonts.
# Its licence allows any music creation, private or commercial, with no credit required; read LICENSE.txt.
# Set KOMOREBI_SOUNDFONT to use another General MIDI SoundFont instead.
set -e
dir="$HOME/.komorebi/soundfonts"
mkdir -p "$dir"
base=https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main
curl -fL -o "$dir/GeneralUser-GS.sf2" "$base/GeneralUser-GS.sf2"
curl -fL -o "$dir/GeneralUser-GS-LICENSE.txt" "$base/documentation/LICENSE.txt"
echo "saved to $dir"
