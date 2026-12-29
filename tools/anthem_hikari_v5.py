"""「光の方へ」v5: the 128 BPM dance-pop anthem, rearranged with recorded piano and strings.

D major, the last chorus a half step up. Intro -> verse -> build -> chorus -> verse 2 -> build -> short chorus
-> bridge (piano, solo violin) -> rise -> last chorus -> piano outro. The tunes are those of tools/anthem_hikari.py (v3).

Against v3: wide parts are really played twice (left and right), verse 2, the bridge and the last chorus have parts of
their own, everything stops before each drop but the two pickup notes, and the low end is big (sub, a longer kick, and a
driven wide bass, all pumping with the kick). It needs no plugins: numpy synths, GeneralUser GS drums, and the recorded piano (Salamander,
CC BY 3.0: credit it) and strings from `python -m komorebi fetch`.

Usage: python tools/anthem_hikari_v5.py out.wav
It writes -16 LUFS; the released song was then turned up with tools/louder.py (-10 LUFS).
Set KOMOREBI_CACHE to a folder to keep the rendered layers there, so that a change to the mix takes seconds.
"""
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
import pedalboard as pb
import soundfile as sf
from komorebi import engine as E, samples as S, space as P, synth as Y

BPM = 128
SPB = 60 / BPM
SR = E.SR
TARGET = -16.0       # LUFS, like the other songs
NOTE = {"C": 0, "C#": 1, "Db": 1, "D": 2, "Eb": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11}


def bars(text):
    """'D5:.5 E5:1 r:.5 | ...' -> bars, each [(beat, length, midi)]."""
    out = []
    for bar in text.strip().split("|"):
        t, notes = 0.0, []
        for tok in bar.split():
            name, d = tok.split(":")
            if name != "r":
                notes.append((t, float(d), NOTE[name[:-1]] + 12 * (int(name[-1]) + 1)))
            t += float(d)
        assert abs(t - 4) < 1e-6, (bar, t)
        out.append(notes)
    return out


# ---- the song: chords as root -> (triad, colour tone) ----------------------------------------------

CHORDS = {"G": (7, (0, 4, 7), 2), "A": (9, (0, 4, 7), 2), "F#m": (6, (0, 3, 7), 10), "Bm": (11, (0, 3, 7), 10), "Em": (4, (0, 3, 7), 10),
          "D": (2, (0, 4, 7), 2), "Bb": (10, (0, 4, 7), 2), "Bb7": (10, (0, 4, 7), 10)}

CHORUS_CH = "G A F#m Bm G A D D G A F#m Bm Em A D D".split()
VERSE_CH = "Bm G D A Bm G D A".split()
BUILD_CH = "G A F#m Bm Em F#m G A".split()

HOOK = bars("""
D5:.5 E5:.5 F#5:1 G5:.5 F#5:1.5 | E5:1 D5:.5 E5:.5 A5:2 | A5:.5 B5:.5 A5:.5 F#5:1 E5:.5 F#5:1 | D5:1 B4:1.5 r:.5 A4:.5 C#5:.5 |
D5:.5 E5:.5 F#5:1 G5:.5 F#5:1.5 | E5:1 F#5:.5 G5:.5 A5:1 B5:1 | A5:2.5 F#5:.5 E5:.5 D5:.5 | D5:2 r:1 A4:.5 C#5:.5 |
D5:.5 E5:.5 F#5:1 G5:.5 F#5:1.5 | E5:1 D5:.5 E5:.5 A5:2 | A5:.5 B5:.5 A5:.5 F#5:1 E5:.5 F#5:1 | D5:1 B4:1.5 r:.5 A4:.5 C#5:.5 |
G5:.5 F#5:.5 E5:1 G5:.5 B5:1.5 | A5:1 G5:.5 F#5:.5 E5:1 C#5:1 | D5:.5 E5:.5 F#5:.5 A5:.5 D6:2 | r:4
""")
VERSE = bars("""
r:.5 F#4:.5 B4:.5 B4:.5 C#5:.5 D5:1 r:.5 | D5:.5 C#5:.5 B4:.5 A4:.5 B4:2 | r:.5 F#4:.5 A4:.5 A4:.5 B4:.5 D5:1 E5:.5 | E5:1.5 C#5:.5 A4:2 |
r:.5 F#4:.5 B4:.5 B4:.5 C#5:.5 D5:1 r:.5 | D5:.5 C#5:.5 B4:.5 D5:.5 G5:2 | F#5:1 E5:.5 D5:.5 D5:.5 E5:.5 F#5:1 | E5:3 r:1
""")
VERSE2 = bars("""
r:.5 F#4:.5 B4:.5 B4:.5 C#5:.5 D5:.5 F#5:1 | E5:.5 D5:.5 C#5:.5 A4:.5 B4:2 | r:.5 F#4:.5 A4:.5 A4:.5 B4:.5 D5:.5 F#5:1 | E5:1.5 C#5:.5 E5:2 |
r:.5 F#4:.5 B4:.5 B4:.5 C#5:.5 D5:.5 F#5:1 | G5:.5 F#5:.5 D5:.5 B4:.5 D5:2 | F#5:1 E5:.5 D5:.5 D5:.5 E5:.5 F#5:1 | E5:3 r:1
""")
BUILD = bars("""
B4:.5 D5:.5 B4:.5 D5:.5 E5:2 | C#5:.5 E5:.5 C#5:.5 E5:.5 F#5:2 | C#5:.5 F#5:.5 C#5:.5 F#5:.5 A5:2 | F#5:1 E5:1 D5:2 |
E5:.5 E5:.5 E5:.5 F#5:.5 G5:2 | F#5:.5 F#5:.5 F#5:.5 G5:.5 A5:2 | B5:4 | r:3 A4:.5 C#5:.5
""")
BRIDGE = bars("""
D5:1 E5:1 F#5:2 | E5:3 D5:.5 E5:.5 | A5:2 F#5:1 E5:1 | D5:1 B4:3 | G5:1 F#5:1 E5:2 | A5:2 F#5:2 | B5:2 A5:1 D6:1 | C#6:3 r:1
""")
RISE = bars("""
D5:.5 E5:.5 F#5:.5 G5:.5 A5:2 | E5:.5 F#5:.5 G5:.5 A5:.5 C#6:2 | F5:.5 G5:.5 Ab5:.5 Bb5:.5 D6:2 | F6:2 r:1 Bb4:.5 D5:.5
""")
OUTRO = bars("""
D5:.5 E5:.5 F#5:1 G5:.5 F#5:1.5 | E5:1 F#5:.5 G5:.5 A5:2 | D6:4 | r:4 | D5:.5 E5:.5 F#5:1 G5:.5 F#5:1.5 | E5:1 F#5:.5 G5:.5 A5:2 | A5:1 F#5:1 D5:2 | r:4
""")
# long string lines that answer the hook
COUNTER = bars("""
B4:2 D5:2 | C#5:2 E5:2 | F#5:3 E5:1 | D5:4 | B4:2 D5:2 | E5:2 C#5:2 | D5:4 | F#5:2 A5:2 |
B4:2 D5:2 | C#5:2 E5:2 | F#5:3 E5:1 | D5:4 | G5:2 E5:2 | E5:2 C#5:2 | F#5:4 | A5:1 B5:1 D6:2
""")

# name, chords, tune, transposition, loudness at its start and end (LUFS, before the final level)
SECTIONS = [
    ("intro", CHORUS_CH[:8], None, 0, (-25.0, -21.5)),
    ("verse", VERSE_CH, VERSE, 0, (-21.0, -20.5)),
    ("build", BUILD_CH, BUILD, 0, (-21.0, -15.8)),
    ("chorus", CHORUS_CH, HOOK, 0, (-13.6, -13.6)),
    ("verse2", VERSE_CH, VERSE2, 0, (-20.5, -20.0)),
    ("build2", BUILD_CH, BUILD, 0, (-20.5, -15.6)),
    ("chorus2", CHORUS_CH[8:], HOOK[8:], 0, (-13.4, -13.4)),
    ("bridge", BUILD_CH, BRIDGE, 0, (-25.0, -21.5)),
    ("rise", "G A Bb Bb7".split(), RISE, 0, (-20.5, -15.6)),
    ("chorus3", CHORUS_CH, HOOK, 1, (-13.0, -13.0)),
    ("outro", "G A D D G A D D".split(), OUTRO, 1, (-14.0, -23.0)),
]
HUSH = [("build", 7), ("build2", 7), ("rise", 3)]        # bars that stop dead on beat 3: silence, then the pickup alone
STARTS, _bar = {}, 0
for _s in SECTIONS:
    STARTS[_s[0]] = _bar
    _bar += len(_s[1])
BARS = _bar
TOTAL = BARS * 4 * SPB + 3.5
N = int(TOTAL * SR)


def tones(sym, lo, tr=0, colour=False):
    """The chord's notes in the octave above lo."""
    root, triad, extra = CHORDS[sym]
    return sorted(lo + (root + tr + i - lo) % 12 for i in triad + ((extra,) if colour else ()))


def below(key, sym, tr):
    """A harmony note under the melody: the nearest chord tone at least a third down."""
    root, triad, _ = CHORDS[sym]
    pcs = {(root + tr + i) % 12 for i in triad}
    return next(k for k in range(key - 3, key - 12, -1) if k % 12 in pcs)


# ---- arrangement ----------------------------------------------------------------------------------

def compose():
    """-> (layers {name: [(start s, length s, midi, velocity)]}, kicks, risers, drops)."""
    rng = np.random.default_rng(128)
    L, kicks, risers, drops = {}, [], [], []

    def add(layer, beat, length, key, vel, human=0.0):
        vel = float(np.clip(vel + rng.normal(0, 0.025), 0.05, 1))
        at = max(0.0, beat * SPB + (rng.normal(0, human) if human else 0))
        L.setdefault(layer, []).append((at, length * SPB, int(key), vel))

    def drum(name, beat, vel):
        add(name, beat, 0.3 if name != "crash" else 4, DRUMS[name][1], vel)

    def kick(beat, vel=1.0, pump=0.5):
        kicks.append((beat, vel, pump))

    for name, chords, melody, tr, _ in SECTIONS:
        nb, start = len(chords), STARTS[name]
        chorus, build, verse = name.startswith("chorus"), name.startswith("build"), name.startswith("verse")
        final = name == "chorus3"
        for i, sym in enumerate(chords):
            b = (start + i) * 4
            root = 28 + (CHORDS[sym][0] + tr - 28) % 12               # E1..D#2: low, but a small speaker still hears it
            mid, full, high = tones(sym, 57, tr), tones(sym, 57, tr, True), tones(sym, 69, tr)
            last = i == nb - 1
            big = chorus or (name == "outro" and i < 2)

            # ---- the tune
            for mb, ml, key in (melody[i] if melody else []):
                key += tr
                at = b + mb
                if big or (name == "outro" and i == 2):
                    add("lead", at, ml * 0.96, key, 0.95)
                    add("lead_oct", at, ml * 0.6, key + 12, 0.7)
                    add("lead_strings", at, ml, key, 0.85)
                    if final or name == "chorus2" or i >= 8:
                        add("lead_low", at, ml * 0.95, below(key, sym, tr), 0.85)
                    if final:
                        add("lead_piano", at, ml, key + 12, 0.8)
                elif build or name == "rise":
                    add("build_lead", at, ml * 0.92, key, 0.72 + 0.03 * i)
                    add("lead_piano", at, ml, key, 0.6 + 0.03 * i)
                elif verse:
                    add("verse_lead", at, ml * 0.92, key, 0.85)
                    add("lead_piano", at, ml, key, 0.62, human=0.004)
                    if name == "verse2" and i >= 4:
                        add("verse_low", at, ml * 0.92, below(key, sym, tr), 0.8)
                elif name == "bridge":
                    add("solo_violin", at, ml, key, 0.75) if i >= 4 else None
                    add("piano", at, ml, key, 0.72 if i < 4 else 0.55, human=0.006)
                elif name == "outro":
                    add("piano", at, ml, key, 0.62 - 0.03 * (i - 4), human=0.008)
            if name == "intro":
                for mb, ml, key in HOOK[i] if i < 7 else []:
                    add("piano", b + mb, ml, key, 0.66, human=0.006)
                    if i >= 4:
                        add("glock", b + mb, ml, key + 24, 0.55)

            # ---- piano
            if name in ("intro", "bridge") or (name == "outro" and i >= 4):
                soft = 0.42 if name != "outro" else 0.40 - 0.02 * (i - 4)
                if name == "outro" and last:
                    for j, k in enumerate([root + 12, root + 19] + tones(sym, 60, tr, True) + [tones(sym, 72, tr)[-1]]):
                        add("piano", b + 0.09 * j, 7, k, 0.42)
                else:
                    add("piano", b, 3.9, root + 12, soft + 0.08)
                    order = [root + 19] + tones(sym, 55, tr, True)
                    for s in range(1, 8):
                        add("piano", b + s * 0.5, 3.9 - s * 0.5, order[(0, 1, 2, 3, 4, 3, 2, 1)[s]], soft - (0.05 if s % 2 else 0), human=0.006)
            elif verse:
                for off, ln in ((0, 1.4), (1.5, 0.9), (2.5, 1.4)):
                    for k in full:
                        add("piano_comp", b + off, ln, k, 0.5, human=0.004)
            elif big:
                for off, ln in ((0, .7), (.75, .7), (1.5, .9), (2.5, .7), (3.25, .7)):
                    for k in mid + [high[0], root + 24]:
                        add("piano_comp", b + off, ln, k, 0.78 if off in (0, 1.5) else 0.68)

            # ---- synth harmony
            if name == "intro" and i >= 4 or verse or name == "bridge" and i >= 4:
                for k in full:
                    add("pad", b, 4, k, 0.6)
            if name == "intro" and i >= 4 or verse:
                for off in (0.5, 1.5, 2.5, 3.5) if name != "verse2" else (0.5, 1.25, 2.5, 3.25, 3.75):
                    for k in mid:
                        add("stab", b + off, 0.2, k, 0.6)
            if (build or name == "rise") and not last:
                for k in full + [high[-1]]:
                    add("swell", b, 4, k, 0.55 + 0.05 * i)
                fast = i >= nb - 2
                for s in range(16 if fast else 8):
                    for k in mid:
                        add("stab", b + s * (0.25 if fast else 0.5), 0.18, k, 0.5 + 0.05 * i)
            if big or (name == "outro" and i == 2):
                long = 3.9 if big else 7.5
                tune = {key + tr for _, _, key in melody[i]}
                for k in [root + 24, root + 31] + mid + [k for k in high if not {k - 1, k + 1} & tune]:      # no rub against the tune
                    add("chords", b, long, k, 0.85)
                if big:
                    for off in (0, 0.75, 1.5, 2.5, 3.25):
                        for k in high + [high[0] + 12]:
                            add("stab", b + off, 0.3, k, 0.9 if off in (0, 1.5) else 0.75)
            if (chorus or build or name in ("verse2", "rise")) and not ((build or name == "rise") and last):
                arp = tones(sym, 74, tr) + [tones(sym, 74, tr)[0] + 12]
                for s in range(16):
                    add("arp", b + s * 0.25, 0.15, arp[(0, 1, 2, 3, 2, 1, 2, 3)[s % 8]], 0.62 if s % 4 == 0 else 0.42)

            # ---- strings
            if chorus and (final or name == "chorus2" or i >= 8):
                j = i + 8 if name == "chorus2" else i
                for mb, ml, key in COUNTER[j]:
                    add("counter", b + mb, ml, key + tr, 0.8)
            if big or build and i >= 4 or name in ("bridge", "rise") and not (name == "rise" and last) or name == "verse2" and i >= 4 or name == "outro" and i == 2:
                if not (build and last):
                    ln = 4 if not (name == "outro" and i == 2) else 7
                    add("cellos", b, ln, root + 12 if root + 12 >= 40 else root + 24, 0.8)
                    for k in tones(sym, 55, tr)[1:]:
                        add("violas", b, ln, k, 0.75)
                    if name == "bridge" and i >= 4:
                        add("violins", b, ln, tones(sym, 69, tr)[1], 0.6)

            # ---- bass
            if name == "intro" and i >= 4 or name == "bridge" and i >= 4:
                add("sub", b, 3.9, root, 0.38)
            elif verse:
                for off, ln in ((0, 1.5), (1.75, .6), (2.5, 1.4)) if name == "verse" else ((0, 1.4), (1.5, .4), (2.5, .9), (3.5, .4)):
                    k = root + 12 if name == "verse2" and off == 3.5 else root
                    add("sub", b + off, ln, k, 0.5)           # the verses hold the low end back for the drop
                    add("bass", b + off, ln, k + 12, 0.8)
            elif (build or name == "rise") and not last:
                m = 16 if i >= nb - 2 else 8
                for s in range(m):
                    add("sub", b + s * 4 / m, 3.4 / m, root, 0.45)
                    add("bass", b + s * 4 / m, 3.2 / m, root + 12, 0.75)
            elif big:
                for s in range(8):                                    # off-beat octaves keep it moving under the four-on-the-floor
                    add("bass", b + s * 0.5, 0.44, root + (24 if s % 4 == 3 else 12), 0.95 if s % 2 else 0.8)
                for q in range(4):
                    add("sub", b + q, 0.95, root, 1.0)
                for k in (root + 12, root + 24):
                    add("wall", b, 3.95, k, 0.9 if k < root + 24 else 0.6)
            elif name == "outro" and i == 2:
                add("sub", b, 6, root, 0.9)
                add("bass", b, 6, root + 12, 0.8)

            # ---- drums
            if name == "intro" and i >= 4:
                for q in range(4):
                    kick(b + q, 0.7, 0.25)
                    drum("open", b + q + 0.5, 0.3)
                if i == 6:
                    risers.append((b, b + 8))
            elif verse:
                for q in (0, 1.75, 2.5) if name == "verse" else (0, 1, 2, 2.5, 3):
                    kick(b + q, 0.85, 0.3)
                for q in (1, 3):
                    drum("clap", b + q, 0.8)
                    drum("snare", b + q, 0.55)
                for s in range(16):
                    if name == "verse2" or s % 2 == 0:
                        drum("hat", b + s * 0.25, (0.62 if s % 4 == 2 else 0.45) if s % 2 == 0 else 0.3)
                    if name == "verse2":
                        drum("shaker", b + s * 0.25, 0.55 if s % 4 == 2 else 0.35)
                if last:
                    for s in (3, 3.25, 3.5, 3.75):
                        drum("snare", b + s, 0.45 + (s - 3) * 0.5)
                if i == 0:
                    drum("crash", b, 0.6)
            elif build or name == "rise":
                if i == 0:
                    drum("crash", b, 0.65)
                    risers.append((b, b + nb * 4 - 2))
                if not last:
                    for q in range(4):
                        kick(b + q, 0.8, 0.4)
                left = nb - i                                         # bars to go: 4, 4, 8, 8, 16 and 16 hits a bar
                hits = 16 if left <= 2 else 8 if left <= 4 else 4
                for s in range(hits // 2 if last else hits):
                    prog = (i + s / hits) / nb
                    drum("snare", b + s * 4 / hits, 0.3 + 0.55 * prog)
                    if left <= 4:
                        drum("clap", b + s * 4 / hits, 0.25 + 0.5 * prog)
            elif big:
                for q in range(4):
                    kick(b + q, 1.0, 0.78)
                    drum("open", b + q + 0.5, 0.75)
                for q in (1, 3):
                    drum("clap", b + q, 1.0)
                    drum("snare", b + q, 0.8)
                for s in range(16):
                    if s % 4 != 2:
                        drum("hat", b + s * 0.25, 0.35 if s % 2 else 0.5)
                    drum("shaker", b + s * 0.25, 0.6 if s % 4 == 2 else 0.4)
                if i % 4 == 0:
                    drum("crash", b, 1.0 if i == 0 else 0.7)
                if i == 0 and chorus:
                    drops.append(b)
                if (last or i == 7) and chorus:
                    for s, k in zip((2, 2.5, 3, 3.25, 3.5, 3.75), ("tom1", "tom1", "tom2", "tom2", "tom3", "tom3")):
                        drum(k, b + s, 0.85)
            elif name == "outro" and i == 2:
                kick(b, 1.0, 0.0)
                drum("crash", b, 0.9)
                drops.append(b)
            elif name == "bridge" and i == 0:
                drum("crash", b, 0.5)
    return L, kicks, risers, drops


# ---- voices ---------------------------------------------------------------------------------------

DRUMS = {"snare": (24, 38), "clap": (25, 39), "hat": (24, 42), "open": (25, 46), "shaker": (0, 70), "crash": (0, 49),
         "tom1": (24, 50), "tom2": (24, 47), "tom3": (24, 43)}                          # name: (GM kit, key)


def saws(**kw):
    return lambda x, seconds, rng: Y.supersaw(x, seconds, rng=rng, **kw)


def plucks(**kw):
    return lambda x, seconds, rng: Y.pluck(x, seconds, rng=rng, **kw)


def strings(name, dyn=0.8, **kw):
    return lambda x, seconds, rng: S.play(name, x, seconds, dyn=np.full(int(seconds * SR) + 1, dyn), rng=rng, **kw)


def piano(x, seconds, rng):
    return S.play("piano", x, seconds, vibe=0.2, rng=rng)


VOICES = {      # name: (sound, level dB, pan, reverb send, sidechain amount, takes: 2 = played twice, left and right)
    "lead":         (saws(voices=7, detune=0.15, adsr=(0.006, 0.4, 0.9, 0.14), cutoff=5200, cutoff_env=4500, env_decay=0.14, vibrato=0.004, drift=4), -19.0, 0, 0.22, 0.5, 1),
    "lead_oct":     (plucks(cutoff=1500, bright=8000, decay=0.14), -30, 0, 0.35, 0.5, 2),
    "lead_low":     (saws(voices=5, detune=0.14, adsr=(0.01, 0.4, 0.9, 0.14), cutoff=3800, drift=4), -26, 0, 0.3, 0.6, 2),
    "lead_strings": (strings("violins", 0.85, legato=True), -24, -0.25, 0.4, 0.3, 1),
    "lead_piano":   (piano, -25, 0.1, 0.3, 0.2, 1),
    "build_lead":   (saws(voices=5, detune=0.12, adsr=(0.006, 0.3, 0.85, 0.15), cutoff=4200, drift=4), -22, 0, 0.3, 0.4, 1),
    "verse_lead":   (plucks(voices=5, detune=0.08, cutoff=1500, bright=6500, decay=0.26, release=0.2, sustain=0.12, drift=4), -20.5, 0, 0.3, 0.3, 1),
    "verse_low":    (plucks(voices=5, detune=0.08, cutoff=1400, bright=5000, decay=0.26, release=0.2, sustain=0.12, drift=4), -26, 0, 0.35, 0.3, 2),
    "solo_violin":  (strings("solo_violin", 0.75, legato=True), -21, -0.1, 0.5, 0, 1),
    "piano":        (piano, -20.5, 0, 0.35, 0, 1),
    "piano_comp":   (piano, -25, -0.05, 0.2, 0.4, 1),
    "glock":        (lambda x, seconds, rng: S.play("glock", x, seconds, rng=rng), -34.5, 0.35, 0.5, 0, 1),
    "stab":         (plucks(voices=7, detune=0.18, cutoff=900, bright=6500, decay=0.1, release=0.1), -25.5, 0, 0.25, 0.6, 2),
    "arp":          (plucks(voices=3, detune=0.06, cutoff=1200, bright=8000, decay=0.08), -32, 0, 0.3, 0.6, 2),
    "pad":          (saws(voices=7, detune=0.2, adsr=(0.6, 1.0, 0.9, 0.8), cutoff=1800, cutoff_rise=1500, drift=8), -29, 0, 0.5, 0.5, 2),
    "swell":        (saws(voices=7, detune=0.22, adsr=(0.05, 1, 0.9, 0.2), cutoff=9000, drift=6), -24, 0, 0.35, 0.7, 2),
    "chords":       (saws(voices=9, detune=0.24, adsr=(0.012, 0.6, 0.88, 0.25), cutoff=8500, drift=6), -21, 0, 0.28, 0.9, 2),
    "counter":      (strings("violins", 0.8, legato=True), -25.5, -0.4, 0.45, 0.2, 1),
    "violins":      (strings("violins", 0.55), -29, -0.45, 0.5, 0, 1),
    "violas":       (strings("violas", 0.75), -27.5, 0.45, 0.45, 0.3, 1),
    "cellos":       (strings("cellos", 0.75), -26.5, 0.3, 0.35, 0.4, 1),
    "bass":         (saws(voices=3, detune=0.08, width=0.3, adsr=(0.004, 0.3, 0.8, 0.05), cutoff=700, cutoff_env=2200, env_decay=0.1), -21.5, 0, 0, 0.8, 1),
    "wall":         (saws(voices=7, detune=0.2, adsr=(0.006, 0.5, 0.9, 0.08), cutoff=1100, cutoff_env=2500, env_decay=0.2, cutoff_rise=900, drift=5), -20.5, 0, 0, 1.0, 2),
    "sub":          (lambda x, seconds, rng: Y.sub(x, seconds, drive=1.5), -16.5, 0, 0, 1.1, 1),
    "snare":        (None, -25, 0, 0.18, 0, 1), "clap": (None, -24, 0, 0.22, 0, 1), "hat": (None, -38, 0.25, 0.04, 0, 1),
    "open":         (None, -33.5, -0.2, 0.06, 0, 1), "shaker": (None, -40.5, -0.45, 0.05, 0, 1), "crash": (None, -33, 0.1, 0.2, 0, 1),
    "tom1":         (None, -23, 0.35, 0.2, 0, 1), "tom2": (None, -23, 0, 0.2, 0, 1), "tom3": (None, -23, -0.35, 0.2, 0, 1),
}
SYNTHS = {"stab", "pad", "swell", "arp", "chords", "build_lead"}                       # what the opening filter works on


def render(job):
    """Some notes of one take of a layer -> (first frame, (n, 2) float32). Runs in its own process, and only computes
    the stretch in which those notes sound."""
    layer, take, notes = job
    first = max(0, int((notes[0][0] - 0.3) * SR))
    seconds = min(TOTAL - first / SR, max(s + ln for s, ln, *_ in notes) + 5 - first / SR)
    folder, path = os.environ.get("KOMOREBI_CACHE"), None
    if folder:
        with open(__file__, encoding="utf8") as f:                                     # a changed voice line is a new sound
            voice = next((ln for ln in f if ln.strip().startswith(f'"{layer}": ')), "").split("), -")[0]
        path = os.path.join(folder, f"{layer}-{take}-{hashlib.sha1((repr(notes) + voice).encode()).hexdigest()[:12]}.npy")
        if os.path.exists(path):
            return first, np.load(path)
    near = [(s - first / SR, ln, k, v) for s, ln, k, v in notes]
    if layer in DRUMS:
        x = E.play(near, 0, int(seconds * SR), DRUMS[layer][0])
    else:
        x = VOICES[layer][0](near, seconds, np.random.default_rng([len(notes), take, int(notes[0][0] * 1000)]))
    x = x.astype(np.float32)
    if path:
        os.makedirs(folder, exist_ok=True)
        np.save(path, x)
    return first, x


# ---- mix ------------------------------------------------------------------------------------------

def level(x):
    """RMS in dB over the moments when the layer is playing."""
    m = (x ** 2).mean(1)
    m = m[: len(m) // 2205 * 2205].reshape(-1, 2205).mean(1)
    return 10 * np.log10(m[m > m.max() * 1e-3].mean() + 1e-12)


def db(v):
    return 10 ** (v / 20)


def fx(chain, x):
    return pb.Pedalboard(chain)(x.T.astype(np.float32), SR).T.astype(float)[:N]


def duck(kicks, release):
    """1 where nothing happens, down toward 0 on each kick: how far each layer follows is its sidechain amount."""
    d = np.zeros(N)
    for beat, _, depth in kicks:
        i = int(beat * SPB * SR)
        m = min(N - i, int(release * SR))
        d[i:i + m] = np.maximum(d[i:i + m], depth * (1 - np.arange(m) / SR / release) ** 1.6)
    return E.lp(d, 200)


def opening(x):
    """The low-pass that opens through the intro and the builds, as a crossfade over a few fixed filters."""
    fc = np.full(N, 20000.0)
    for name, lo, hi in (("intro", 700, 5000), ("build", 2500, 18000), ("build2", 2500, 18000), ("rise", 2000, 18000)):
        i, j = (int((STARTS[name] + k) * 4 * SPB * SR) for k in (0, len(next(s for s in SECTIONS if s[0] == name)[1])))
        fc[i:j] = np.geomspace(lo, hi, j - i)
    points = np.log([700, 1400, 2800, 5600, 11000, 20000])
    out = np.zeros_like(x)
    for k, p in enumerate(points):
        w = np.interp(np.log(fc), points, np.eye(len(points))[k])
        out += (x if k == len(points) - 1 else P.lp(x, float(np.exp(p)))) * w[:, None]
    return out


def ride(x):
    """Sets each section to its loudness, moving just before the downbeat."""
    at, val = [], []
    for name, chords, _, _, (a, b) in SECTIONS:
        i, j = (int((STARTS[name] + k) * 4 * SPB * SR) for k in (0, len(chords)))
        half = (i + j) // 2
        now = [P.lufs(x[i:half]), P.lufs(x[half:j])]
        if name.startswith("chorus"):
            now = [P.lufs(x[i:j])] * 2
        first, second = a + (b - a) * 0.25 - now[0], a + (b - a) * 0.75 - now[1]
        at += [i - int(0.04 * SR), (i + half) // 2, (half + j) // 2, j - int(0.12 * SR)]
        val += [first, first, second, second]
    return x * db(np.interp(np.arange(len(x)), at, val))[:, None]


def main(path):
    L, kicks, risers, drops = compose()
    print(f"{BARS} bars, {TOTAL:.1f} s, {sum(map(len, L.values()))} notes", file=sys.stderr)
    jobs = []
    for k, notes in L.items():                                                         # the numpy synths add up note by note, so they can be shared out
        notes = sorted(notes)
        size = 120 if VOICES[k][0] and VOICES[k][0].__qualname__.startswith(("saws", "plucks")) else len(notes)
        jobs += [(k, t, notes[i:i + size]) for t in range(VOICES[k][5]) for i in range(0, len(notes), size)]
    S.index()                                                                          # measured once, before the workers read it
    takes = {}
    with ProcessPoolExecutor(max(2, min(6, (os.cpu_count() or 4) // 2))) as pool:
        for (k, t, _), (first, x) in zip(jobs, pool.map(render, jobs)):
            whole = takes.setdefault((k, t), np.zeros((N, 2), dtype=np.float32))
            whole[first:first + len(x)] += x[: N - first]

    follow, follow_low = duck(kicks, SPB * 0.85), duck(kicks, 0.2)

    def seat(layer):
        """One layer at its level and place, ducked by the kick."""
        _, lvl, pan, _, side, many = VOICES[layer]
        if many == 2:                                                                  # each take leans to its own side
            x = sum(P.pan(takes[layer, t].astype(float), p, 0.5) for t, p in ((0, -0.75), (1, 0.75)))
        else:
            x = P.pan(takes[layer, 0].astype(float), pan, 0.5, centre=layer.startswith(("piano", "lead_piano")))
        if layer in ("lead", "lead_low", "stab", "arp", "pad", "swell", "chords", "lead_oct", "piano_comp"):
            x = P.hp(x, 180)                                                           # the bottom belongs to the bass
        if layer == "wall":                                                            # driven, and out of the sub's way
            x = P.hp(np.tanh(x / np.abs(x).max() * 5), 85)
        if layer in ("lead", "chords"):
            x = P.peak(x, 3000, -2.5, 0.8)                                             # where stacked saws get harsh
        x = x * db(lvl - level(x))
        if side:
            x = x * np.clip(1 - side * (follow_low if layer in ("sub", "bass") else follow), 0.05, 1)[:, None]
        return x

    dry, synth, send, echoes = (np.zeros((N, 2)) for _ in range(4))
    names = [k for k in VOICES if k in L]
    with ThreadPoolExecutor(4) as pool:
        for layer, x in zip(names, pool.map(seat, names)):
            if layer in SYNTHS:
                synth += x
            else:
                dry += x
            send += x * VOICES[layer][3]
            if layer in ("lead", "verse_lead", "build_lead", "solo_violin"):
                echoes += x
    mix = dry + opening(synth)
    kk = Y.kick([(b * SPB, v) for b, v, _ in kicks], TOTAL, tune=50, punch=190, decay=0.34, click=0.35)[:N]
    mix += kk / np.abs(kk).max() * 0.62

    rng = np.random.default_rng(9)
    riser = np.zeros((N, 2))
    for a, b in risers:                                                                # noise that climbs, and stops for a breath
        i, j = int(a * SPB * SR), int(b * SPB * SR)
        pos, noise = np.linspace(0, 1, j - i), rng.standard_normal((j - i, 2))
        for k, (lo, hi) in enumerate(((300, 1200), (800, 3000), (2000, 7000), (4000, 12000))):
            band = P.lp(P.hp(noise, lo), hi)
            riser[i:j] += band * (np.clip(1 - np.abs(pos * 3 - k), 0, 1) * pos ** 2)[:, None]
    mix += riser * db(-37 - level(riser))
    hits = Y.noise_hit([(d * SPB, 1) for d in drops], TOTAL, decay=0.6)[:N]
    mix += hits / np.abs(hits).max() * 0.12
    t = np.arange(int(1.6 * SR)) / SR
    boom = np.sin(2 * np.pi * np.cumsum(42 + 80 * np.exp(-t * 6)) / SR) * np.exp(-t * 2.2)
    for d in drops:
        i = int(d * SPB * SR)
        mix[i:i + len(boom)] += (boom * 0.34)[: N - i, None]

    mix += fx([pb.HighpassFilter(500), pb.LowpassFilter(6000), pb.Delay(SPB * 0.75, 0.3, 1.0)], echoes) * 0.13
    mix += P.convolve(P.hp(send, 250), P.hall(seconds=2.0, bright=0.9, predelay=0.025)) * 0.5
    mix = P.hp(mix, 28, 4)
    mix = P.peak(P.shelf(mix, 90, 1.5, high=False), 420, -2.0, 0.7)                     # weight below, room in the middle
    mix = P.shelf(mix, 6500, 3.5)
    mix = ride(ride(mix))
    for name, bar in HUSH:
        i, j = (int((STARTS[name] + bar + q / 4) * 4 * SPB * SR) for q in (2.05, 2.97))
        f = int(0.015 * SR)
        mix[i:i + f] *= np.linspace(1, 0, f)[:, None]
        mix[i + f:j] = 0
    mix = P.master(mix, TARGET, warm=0.0, air=0.0, squeeze=1.3)
    fade = int(3.0 * SR)
    mix[-fade:] *= np.linspace(1, 0, fade)[:, None] ** 1.5
    mix[:220] *= np.linspace(0, 1, 220)[:, None]
    mix = np.concatenate([np.zeros((SR // 20, 2)), mix])                               # a player that starts late misses nothing
    print(f"{P.lufs(mix):.1f} LUFS, true peak {P.true_peak(mix):.1f} dB", file=sys.stderr)
    sf.write(path, mix.astype(np.float32), SR, subtype="PCM_16")


if __name__ == "__main__":
    main(sys.argv[1])
