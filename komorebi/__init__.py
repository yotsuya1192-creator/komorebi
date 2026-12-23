"""komorebi: original short background music, composed from a seed and played on recorded instruments.

    import numpy as np, komorebi
    rng = np.random.default_rng(42)
    music = komorebi.song(15, "nukumori", rng)             # (n, 2) float, about -18 dBFS RMS
    ambience = komorebi.AMBIENCES["birds"](15, rng)        # mono, quiet
    komorebi.render("out.wav", music, ambience)            # fades, limits to -1 dBFS, writes 16-bit WAV

song() loops one progression to any length. komorebi.arrange.song() writes a form with an ending, as the command line does.
"""
from . import arrange
from .engine import (AMBIENCES, ALARM_TONES, PROGRESSIONS, SONGS, SOUNDFONT, alarm_loop, alarm_tones, compose, render,
                     song, write_pcm)

__all__ = ["AMBIENCES", "ALARM_TONES", "PROGRESSIONS", "SONGS", "SOUNDFONT", "alarm_loop", "alarm_tones", "compose", "render",
           "song", "write_pcm"]
__version__ = "0.3.0"
