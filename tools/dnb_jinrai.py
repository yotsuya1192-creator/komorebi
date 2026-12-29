"""「迅雷」 (Jinrai, swift thunder): a heavy, fast drum & bass track. F minor, 174 BPM.

Intro (staccato strings, thunder drums) -> build -> drop 1 (growling bass, then the theme over it) -> break (strings
sing the theme) -> build -> drop 2 (eight bars at half speed, then full speed) -> outro.

The bass is two sounds: a clean sine sub (43-78 Hz), and a growl made of detuned saws driven into a bank of
band-pass filters whose peak moves with every note ("dn" closes, "up" opens, "yoi" does both, "wob6" six times).
The mix is deliberately V-shaped: lows and highs up, middle scooped. Strings and orchestral drums are the CC0
VSCO 2 recordings (`python -m komorebi fetch`), some drums are GeneralUser GS: nothing here needs a credit.

Usage: python tools/dnb_jinrai.py out.wav
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt
from komorebi import engine as E, samples as S, space as P, synth as Y

BPM = 174
SPB = 60 / BPM
BAR = 4 * SPB
SR = E.SR
TARGET = -16.0       # LUFS, like the other songs
NOTE = {"C": 0, "Db": 1, "D": 2, "Eb": 3, "E": 4, "F": 5, "Gb": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11}

# name, bars, loudness at its start and end (LUFS, before the final level)
SECTIONS = [("intro", 16, (-27.0, -21.0)), ("build", 8, (-21.5, -16.5)), ("drop1a", 16, (-13.8, -13.8)), ("drop1b", 16, (-13.6, -13.6)),
            ("break", 16, (-24.0, -20.0)), ("build2", 8, (-20.5, -16.0)), ("half", 8, (-13.8, -13.8)), ("drop2a", 8, (-13.6, -13.6)),
            ("drop2b", 16, (-13.2, -13.2)), ("outro", 8, (-16.5, -16.5))]
HUSH = [("build", 7, 2.55, 3.46), ("build2", 7, 2.55, 3.46), ("drop2b", 15, 2.55, 3.97)]      # silences: section, bar, from beat, to beat
AT, _b = {}, 0
for _name, _n, _ in SECTIONS:
    AT[_name] = _b
    _b += _n
BARS = _b
TOTAL = BARS * BAR + 4.0
N = int(TOTAL * SR)


def midi(name):
    return NOTE[name[:-1]] + 12 * (int(name[-1]) + 1)


def tune(text):
    """'C5:1.5 r:.5 | ...' -> [(beat from the start, length, midi)]."""
    out, t = [], 0.0
    for i, bar in enumerate(text.strip().split("|")):
        for tok in bar.split():
            name, d = tok.split(":")
            if name != "r":
                out.append((t, float(d), midi(name)))
            t += float(d)
        assert abs(t - 4 * (i + 1)) < 1e-6, bar
    return out


# ---- the music ------------------------------------------------------------------------------------

CHORDS = {"Fm": (53, 56, 60), "Db": (53, 56, 61), "Ab": (51, 56, 60), "Eb": (51, 55, 58), "Bbm": (53, 58, 61), "C": (52, 55, 60)}
PROG = "Fm Db Ab Eb Fm Db Bbm C".split()
ROOTS = {"Fm": 29, "Db": 37, "Ab": 32, "Eb": 39, "Bbm": 34, "C": 36}
THEME = tune("""C5:1.5 Ab4:.5 C5:1 Eb5:1 | F5:2.5 Eb5:.5 Db5:1 | C5:1.5 Eb5:.5 Ab5:2 | G5:1.5 F5:.5 Eb5:2 |
C5:1.5 Ab4:.5 C5:1 Eb5:1 | F5:1.5 Ab5:.5 C6:2 | Db6:1.5 C6:.5 Bb5:1 F5:1 | E5:3 G5:1""")
OSTINATO = [53, 53, 56, 53, 60, 53, 56, 55]                          # eighths, the strings' engine
HOOK = [(0, 77), (3, 77), (6, 80), (8, 79), (11, 75), (14, 72), (16, 73), (19, 73), (22, 77), (24, 75), (27, 72), (30, 70)]    # 16ths, two bars

# two-bar bass phrases: (beat, length, midi, movement)
RIFF = {
    "A": [(0, .5, 29, "dn"), (.75, .25, 29, "hit"), (1.5, 1, 29, "yoi"), (2.75, .25, 32, "hit"), (3.25, .75, 39, "up"),
          (4, .5, 29, "dn"), (4.75, .25, 41, "hit"), (5.5, .5, 36, "up"), (6, .5, 34, "dn"), (6.5, 1.5, 29, "wob6")],
    "B": [(0, .5, 29, "dn"), (.75, .25, 29, "hit"), (1.5, 1, 29, "yoi"), (2.75, .25, 32, "hit"), (3.25, .75, 39, "up"),
          (4, 1, 29, "wob4"), (5.25, .25, 29, "hit"), (5.5, .5, 32, "hit"), (6, .5, 34, "yoi"), (6.5, .25, 32, "hit"), (6.75, .25, 31, "hit"), (7, 1, 39, "dn")],
    "C": [(0, 1.5, 29, "wob3"), (1.5, .5, 41, "hit"), (2, 1, 32, "dn"), (3, .5, 31, "yoi"), (3.5, .5, 39, "yoi"),
          (4, .75, 29, "up"), (4.75, .75, 29, "up"), (5.5, .5, 29, "up"), (6, .25, 36, "hit"), (6.25, .25, 36, "hit"), (6.5, .5, 34, "dn"), (7, 1, 32, "wob4")],
}
HALF = {
    "A": [(0, 1.5, 29, "dn"), (1.5, .5, 29, "hit"), (2.5, 1.5, 29, "wob6"), (4, 1, 32, "yoi"), (5, .5, 31, "hit"), (5.5, .5, 39, "hit"), (6, 2, 29, "wob4")],
    "B": [(0, 1, 29, "yoi"), (1, 1, 29, "wob4"), (2.5, 1.5, 36, "dn"), (4, .75, 34, "up"), (4.75, .75, 32, "up"), (5.5, .5, 31, "up"), (6, 2, 29, "wob8")],
}
ROLL = [(0, .75, "dn"), (1.5, .5, "hit"), (2, .5, "up"), (2.75, .25, "hit"), (3.25, .75, "yoi")]          # one bar under the theme


def compose():
    """-> (bass phrases, layers of notes, drum hits). All times in beats."""
    rng = np.random.default_rng(174)
    bass, L, D = [], {}, {}

    def add(layer, beat, length, key, vel):
        L.setdefault(layer, []).append((beat * SPB, length * SPB, int(key), float(np.clip(vel + rng.normal(0, .02), .05, 1))))

    def hit(piece, beat, vel):
        D.setdefault(piece, []).append((beat, float(np.clip(vel + rng.normal(0, .02), .03, 1))))

    def beat_full(b, i, ride):
        """One bar of the break: kick on 1 and the and of 3, snare on 2 and 4, ghosts and sixteenths between."""
        for q in (0, 2.5) if i % 2 == 0 else (0, 1.5, 2.5) if i % 4 == 1 else (0, 2.5, 3.5):
            hit("kick", b + q, 1.0 if q in (0, 2.5) else 0.7)
        for q in (1, 3):
            hit("snare", b + q, 1.0)
        for q, v in ((1.75, .22), (2.25, .28)) if i % 2 == 0 else ((.75, .2), (2.25, .3), (3.75, .25)):
            hit("ghost", b + q, v)
        for s in range(16):
            hit("hat", b + s / 4 + (0.02 if s % 2 else 0), .85 if s % 4 == 2 else .5 if s % 2 == 0 else .32)
        for q in range(4):
            hit("open", b + q + .5, .7)
            if ride:
                hit("ride", b + q, .8)

    def fill(b):
        for s, (piece, v) in enumerate((("snare", .6), ("ghost", .4), ("tom1", .8), ("tom1", .7), ("snare", .8), ("tom2", .8), ("tom3", .9), ("tom3", .9))):
            hit(piece, b + 2 + s / 4, v)

    def chords(layer, b, sym, length, vel, up=0):
        for k in CHORDS[sym]:
            add(layer, b, length, k + up, vel)

    # ---- intro: strings enter alone, then a muffled beat
    for i in range(16):
        b = (AT["intro"] + i) * 4
        for s in range(8):
            key = OSTINATO[s] - (2 if i % 8 >= 6 and OSTINATO[s] == 53 else 0)                     # the pedal drops to E-flat, and comes back
            add("cellos", b + s / 2, .4, key, (.5 + .025 * i) + (.15 if s in (0, 3, 6) else 0))
            if i >= 4:
                add("violins", b + s / 2, .4, key + 12, (.4 + .025 * i) + (.15 if s in (0, 3, 6) else 0))
        if i % 4 == 0:
            hit("thunder", b, .9)
        if i % 4 == 3:
            hit("thunder", b + 2.5, .5)
            hit("thunder", b + 3.25, .65)
        if i >= 8:
            for s in range(16):
                hit("hat", b + s / 4, (.5 if s % 4 == 2 else .28) * (.5 + (i - 8) / 14))
            hit("kick", b, .7)
            hit("kick", b + 2.5, .55)
            hit("snare", b + 1, .4) if i >= 12 else None
            hit("snare", b + 3, .45) if i >= 12 else None
        if i % 2 == 0:
            for s, k in HOOK:
                if i >= 8:
                    add("hook", b + s / 4, .2, k, .5 + .02 * i)

    # ---- the two builds
    for name in ("build", "build2"):
        for i in range(8):
            b, sym = (AT[name] + i) * 4, PROG[i]
            last = i == 7
            for s in range(8 if not last else 5):
                add("cellos", b + s / 2, .4, CHORDS[sym][(0, 0, 1, 0, 2, 0, 1, 0)[s]], .75)
                add("violins", b + s / 2, .4, CHORDS[sym][(0, 0, 1, 0, 2, 0, 1, 0)[s]] + 12, .75)
            if not last:
                chords("saws", b, sym, 3.8, .6 + .05 * i, 12)
                hit("kick", b, .8)
                hit("kick", b + 2, .8)
            m = (4, 4, 4, 4, 8, 8, 16, 16)[i]
            for s in range(m if not last else 10):
                hit("roll", b + s * 4 / m, .3 + .6 * (i + s / m) / 8)
            if last:                                                       # after a beat of silence (see HUSH), only this
                hit("tom3", b + 3.5, 1.0)
                hit("tom3", b + 3.75, 1.0)
        hit("crash", AT[name] * 4, .6)

    # ---- drops, first halves: the growl has the stage
    for name, plan in (("drop1a", "AABAACAB"), ("drop2a", "ACAB")):
        for j, p in enumerate(plan):
            b = (AT[name] + 2 * j) * 4
            bass += [(b + t, ln, k, move) for t, ln, k, move in RIFF[p]]
            for i in (0, 1):
                if j % 4 == 3 and i == 1:                                  # the beat drops out and leaves the bass alone
                    hit("kick", b + 4, 1.0)
                    hit("clap", b + 4, .8)
                else:
                    beat_full(b + 4 * i, 2 * j + i, name == "drop2a")
            if j % 2 == 1 or name == "drop2a":
                for s, k in HOOK:
                    add("hook", b + s / 4, .2, k, .85)
            if j % 4 == 0:
                hit("crash", b, 1.0)
                hit("impact", b, 1.0)
                chords("stab", b, "Fm", .5, 1.0, 12)
            if j % 4 == 3:
                fill(b + 4)
            for s in range(16):
                add("cellos", b + s / 2, .4, OSTINATO[s % 8], .8)

    # ---- drops, second halves: the theme on top, the bass follows the chords
    for name in ("drop1b", "drop2b"):
        for i in range(16):
            b, sym = (AT[name] + i) * 4, PROG[i % 8]
            bass += [(b + t, ln, ROOTS[sym] + (12 if t == 2.75 and ROOTS[sym] < 34 else 0), move) for t, ln, move in ROLL]
            if name == "drop2b" and i == 15:                               # the last bar: hammered, then cut dead
                for s in range(10):
                    hit("kick" if s % 2 == 0 else "snare", b + s / 4, .75 + .025 * s)
            else:
                beat_full(b, i, True)
            chords("saws", b, sym, 3.9, .85, 12)
            chords("saws", b, sym, 3.9, .75)
            for s in range(8):
                add("violins", b + s / 2, .4, CHORDS[sym][(0, 0, 1, 0, 2, 0, 1, 0)[s]] + 12, .85)
            if i % 8 == 0:
                hit("crash", b, .9)
                hit("impact", b, .7)
                for t, ln, k in THEME:
                    add("lead", b + t, ln * .97, k, .9)
                    if name == "drop2b":
                        add("lead_high", b + t, ln * .97, k + 12, .8)
                        add("brass", b + t, ln, 68 if k == 84 else k - 12, .9)      # A-flat under the C: no rub against the D-flat chord
            if i == 7 or i == 15 and name == "drop1b":
                fill(b)

    # ---- half time: the floor falls away
    for j, p in enumerate("ABAB"):
        b = (AT["half"] + 2 * j) * 4
        bass += [(b + t, ln, k, move) for t, ln, k, move in HALF[p]]
        for i in (0, 1):
            c = b + 4 * i
            hit("kick", c, 1.0)
            hit("kick", c + .75, .7) if i else None
            hit("kick", c + 3.25, .8) if i else None
            hit("snare", c + 2, 1.0)
            hit("clap", c + 2, .9)
            for s in range(8):
                hit("hat", c + s / 2, .6 if s % 2 else .4)
            for s in range(6 if i else 0):                                 # a triplet roll out of every other bar
                hit("hat", c + 3 + s / 6, .3 + .08 * s)
        if j % 2 == 0:
            hit("crash", b, 1.0)
            hit("impact", b, 1.0)
            chords("stab", b, "Fm", 1.0, 1.0, 12)
        if j == 3:
            for s in range(8):
                hit("roll", b + 6 + s / 4, .4 + .07 * s)

    # ---- break: the theme, sung by the strings, then with a slow beat
    for i in range(16):
        b, sym = (AT["break"] + i) * 4, PROG[i % 8]
        chords("pad", b, sym, 4, .7)
        chords("pad", b, sym, 4, .55, 12)
        bass.append((b, 3.9, ROOTS[sym], "sub"))
        if i % 8 == 0:
            for t, ln, k in THEME:
                add("strings", b + t, ln, k, .85)
                if i >= 8:
                    add("hook", b + t, min(ln, .5), k + 12, .75)
        for s in range(8):
            add("pluck", b + s / 2, .3, (CHORDS[sym] + (CHORDS[sym][0] + 12,))[(0, 1, 2, 3, 2, 1, 2, 1)[s]] + 12, .55 if s % 2 else .7)
        if i >= 8:
            hit("kick", b, .8)
            hit("snare", b + 2, .7)
            for s in range(8):
                hit("hat", b + s / 2, .5 if s % 2 else .3)
        if i == 0:
            hit("crash", b, .8)
            hit("thunder", b, .9)

    # ---- outro: what the intro was, falling away
    for i in range(8):
        b = (AT["outro"] + i) * 4
        for s in range(8 if i < 7 else 1):
            add("cellos", b + s / 2, .4, OSTINATO[s], .8 - .06 * i)
            if i < 5:
                add("violins", b + s / 2, .4, OSTINATO[s] + 12, .75 - .07 * i)
        if i < 4:
            beat_full(b, i, False)
            bass += [(b + t, ln, 29, move) for t, ln, move in ROLL]
        if i in (0, 4, 7):
            hit("crash", b, .9 if i == 0 else .6)
            hit("thunder", b, .9)
        if i == 7:
            bass.append((b, 3, 29, "sub"))
    return sorted(bass), L, D


# ---- the bass ---------------------------------------------------------------------------------------

def growl(bass, take):
    """The moving part of the bass, one side of it: detuned saws -> drive -> a moving filter -> drive."""
    rng = np.random.default_rng(40 + take)
    n = int((max(b + ln for b, ln, *_ in bass) - bass[0][0] + 1) * SPB * SR)
    first = bass[0][0]
    key, move, gate = np.full(n, float(bass[0][2])), np.zeros(n), np.zeros(n)
    for b, ln, k, m in bass:
        i, j = int((b - first) * SPB * SR), int((b - first + ln) * SPB * SR)
        u = np.linspace(0, 1, j - i, endpoint=False)
        key[i:] = k
        if m == "sub":
            continue
        shape = (.5 - .5 * np.cos(2 * np.pi * int(m[3:]) * u) if m.startswith("wob") else
                 {"dn": 1 - u ** .6, "up": u ** 1.3, "yoi": np.sin(np.pi * u), "hit": .8 - .5 * u}[m])
        move[i:j] = .08 + .88 * shape
        t = np.arange(j - i) / SR
        gate[i:j] = np.minimum(1, t / .003) * np.minimum(1, (t[::-1] + 1e-4) / .014)
    key, move = Y._smooth(key, 60), Y._smooth(move, 45)
    f = Y.hz(key + 12)                                                      # an octave over the sub
    x = np.zeros(n)
    for cents in (-22, -9, 0, 11, 24):
        x += Y.saw(f * 2 ** ((cents + rng.normal(0, 2)) / 1200), n, rng.random())
    phase = 2 * np.pi * np.cumsum(f) / SR
    x = x / 3 + .8 * np.sin(phase + (1 + 5 * move) * np.sin(phase / 2))      # frequency modulation: the metal in it
    x = np.tanh(1.8 * x)
    centres = np.geomspace(170, 7000, 16)
    where = np.log(220) + move * np.log(4200 / 220)
    y = .5 * P.lp(P.hp(x, 90), 260)
    for c in centres:
        w = np.exp(-((np.log(c) - where) / .32) ** 2) + .55 * np.exp(-((np.log(c) - where - np.log(2.7)) / .28) ** 2)
        y += sosfilt(butter(1, [c / 1.22, min(c * 1.22, SR * .45)], "bandpass", fs=SR, output="sos"), x) * w
    y = np.tanh(3.2 * y * gate) * (gate > 0)
    out = np.zeros(N, dtype=np.float32)
    i = int(first * SPB * SR)
    out[i:i + n] = P.hp(y, 95, 4)[: N - i]
    return out


def sub(bass, _):
    """The sine under it: one note at a time, the pitch sliding fast between them."""
    out = np.zeros(N)
    key, gate = np.full(N, float(bass[0][2])), np.zeros(N)
    for b, ln, k, m in bass:
        i, j = int(b * SPB * SR), min(N, int((b + ln) * SPB * SR))
        key[i:] = k
        t = np.arange(j - i) / SR
        g = np.minimum(1, t / .004) * np.minimum(1, (t[::-1] + 1e-4) / .025)
        if m.startswith("wob"):
            g = g * (.72 + .28 * (.5 - .5 * np.cos(2 * np.pi * int(m[3:]) * np.linspace(0, 1, j - i))))
        gate[i:j] = g
    x = np.sin(2 * np.pi * np.cumsum(Y.hz(Y._smooth(key, 35))) / SR)
    out = np.tanh(1.35 * x) * gate
    return P.lp(out, 240).astype(np.float32)


# ---- everything else ----------------------------------------------------------------------------------

def shots():
    """The drum kit, one hit each -> {name: (n, 2)}, peak 1."""
    rng = np.random.default_rng(3)
    t = np.arange(int(.5 * SR)) / SR

    def gm(kit, key, seconds=.6, vel=1.0):
        x = E.play([(0, seconds * .8, key, vel)], 0, int(seconds * SR), kit)
        return x / np.abs(x).max()

    def both(x):
        return np.stack([x, x], 1)

    kick = np.sin(2 * np.pi * np.cumsum(50 + 210 * np.exp(-t * 42) + 900 * np.exp(-t * 420)) / SR) * np.exp(-t / .1)
    kick = np.tanh(2.6 * kick) + .25 * P.hp(rng.standard_normal(len(t)), 4000) * np.exp(-t / .004)
    body = np.sin(2 * np.pi * np.cumsum(195 + 170 * np.exp(-t * 60)) / SR) * np.exp(-t / .055)
    air = P.hp(rng.standard_normal((len(t), 2)), 2200) * np.exp(-t / .075)[:, None]
    snare = np.tanh(1.9 * both(body) + .5 * air / 2.5)
    real = gm(24, 38, .5)[: len(t)]
    snare[: len(real)] += .55 * real
    kit = {"kick": both(kick), "snare": snare, "ghost": P.hp(gm(0, 38), 300), "roll": P.hp(snare, 220), "clap": gm(25, 39),
           "hat": gm(24, 42, .3), "open": gm(25, 46, .25) * np.linspace(1, 0, int(.25 * SR))[:, None], "ride": P.hp(gm(0, 51, 1.2), 3000), "crash": gm(0, 49, 3.0),
           "tom1": gm(24, 50), "tom2": gm(24, 47), "tom3": gm(24, 43)}
    kit["thunder"] = S.sound("bassdrum", 1)
    T = np.arange(int(1.8 * SR)) / SR
    boom = both(np.sin(2 * np.pi * np.cumsum(38 + 90 * np.exp(-T * 7)) / SR) * np.exp(-T * 2.4))
    kit["impact"] = boom + .35 * P.hp(rng.standard_normal((len(T), 2)), 900) * np.exp(-T / .35)[:, None]
    return {k: v / np.abs(v).max() for k, v in kit.items()}


def saws(**kw):
    return lambda x, seconds, rng: Y.supersaw(x, seconds, rng=rng, **kw)


def plucks(**kw):
    return lambda x, seconds, rng: Y.pluck(x, seconds, rng=rng, **kw)


def played(name, **kw):
    return lambda x, seconds, rng: S.play(name, x, seconds, rng=rng, **kw)


VOICES = {      # name: (sound, level dB, pan, reverb send, sidechain, takes: 2 = played twice, left and right)
    "hook":      (plucks(voices=5, detune=.1, cutoff=1500, bright=9000, decay=.1, release=.12), -25, 0, .35, .3, 2),
    "stab":      (saws(voices=9, detune=.25, adsr=(.003, .25, .5, .15), cutoff=9000), -21, 0, .4, 0, 2),
    "saws":      (saws(voices=7, detune=.24, adsr=(.01, .5, .85, .15), cutoff=7500, drift=6), -24.5, 0, .25, 1.0, 2),
    "lead":      (saws(voices=7, detune=.17, adsr=(.005, .4, .9, .12), cutoff=7500, cutoff_env=5000, env_decay=.12, vibrato=.004), -19.5, 0, .3, .5, 1),
    "lead_high": (saws(voices=5, detune=.2, adsr=(.005, .4, .9, .12), cutoff=10000), -27, 0, .35, .5, 2),
    "pad":       (saws(voices=7, detune=.2, adsr=(.4, 1, .9, .6), cutoff=1600, cutoff_rise=1500, drift=8), -25, 0, .5, .2, 2),
    "pluck":     (plucks(voices=5, detune=.12, cutoff=1000, bright=6000, decay=.14, release=.2), -27, 0, .5, .2, 2),
    "cellos":    (played("cellos_spic"), -23, .3, .25, .3, 1),
    "violins":   (played("violins_spic"), -24, -.35, .3, .3, 1),
    "strings":   (played("violins", legato=True), -19, -.1, .5, 0, 1),
    "brass":     (played("horns", legato=True), -25, .25, .3, .4, 1),
}
KIT = {         # peak level, pan, reverb send
    "kick": (.62, 0, 0), "snare": (.52, 0, .12), "ghost": (.3, .1, .06), "roll": (.34, 0, .15), "clap": (.3, 0, .25), "hat": (.26, .25, .02),
    "open": (.22, -.3, .04), "ride": (.17, .4, .05), "crash": (.4, -.1, .12), "tom1": (.42, .35, .15), "tom2": (.42, 0, .15), "tom3": (.46, -.35, .15),
    "thunder": (.5, 0, .4), "impact": (.4, 0, .1),
}


def render(job):
    """-> (first frame, audio). Runs in its own process and computes only the stretch where the notes sound."""
    kind, take, notes = job
    if kind in ("growl", "sub"):
        return 0, {"growl": growl, "sub": sub}[kind](notes, take)
    first = max(0, int((notes[0][0] - .3) * SR))
    seconds = min(TOTAL, max(s + ln for s, ln, *_ in notes) + 3) - first / SR
    near = [(s - first / SR, ln, k, v) for s, ln, k, v in notes]
    return first, VOICES[kind][0](near, seconds, np.random.default_rng([len(notes), take, first])).astype(np.float32)


# ---- mix ----------------------------------------------------------------------------------------------

def db(v):
    return 10 ** (v / 20)


def level(x):
    """RMS in dB over the moments when the layer is playing."""
    m = (x ** 2).mean(1) if x.ndim == 2 else x ** 2
    m = m[: len(m) // 2205 * 2205].reshape(-1, 2205).mean(1)
    return 10 * np.log10(m[m > m.max() * 1e-3].mean() + 1e-12)


def ride(x):
    """Sets each section to its loudness, moving just before the downbeat."""
    at, val = [], []
    for name, bars, (a, b) in SECTIONS:
        i, j = int(AT[name] * BAR * SR), int((AT[name] + bars) * BAR * SR)
        half = (i + j) // 2
        now = [P.lufs(x[i:half]), P.lufs(x[half:j])] if a != b else [P.lufs(x[i:j])] * 2
        g = a + (b - a) * .25 - now[0], a + (b - a) * .75 - now[1]
        at += [i - int(.03 * SR), (i + half) // 2, (half + j) // 2, j - int(.08 * SR)]
        val += [g[0], g[0], g[1], g[1]]
    return x * db(np.interp(np.arange(len(x)), at, val))[:, None]


def main(path):
    bass, L, D = compose()
    jobs = [("sub", 0, bass)]
    parts, cur = [], [bass[0]]                                              # the growl, in stretches
    for a, b in zip(bass, bass[1:]):
        if b[0] - a[0] - a[1] > 8 or (b[3] == "sub") != (a[3] == "sub") or b[0] // 32 != a[0] // 32:
            parts.append(cur)
            cur = []
        cur.append(b)
    parts.append(cur)
    jobs += [("growl", t, p) for p in parts if p[0][3] != "sub" for t in (0, 1)]
    for k, notes in L.items():
        notes = sorted(notes)
        size = 100 if VOICES[k][0].__qualname__.startswith(("saws", "plucks")) else len(notes)
        jobs += [(k, t, notes[i:i + size]) for t in range(VOICES[k][5]) for i in range(0, len(notes), size)]
    jobs.sort(key=lambda j: -len(j[2]) * {"growl": 9, "saws": 4, "pad": 4, "sub": 2}.get(j[0], 1))     # the slow ones first
    print(f"{BARS} bars, {TOTAL:.1f} s, {len(jobs)} jobs", file=sys.stderr)
    S.index()
    takes = {}
    with ProcessPoolExecutor(max(2, min(6, (os.cpu_count() or 4) // 2))) as pool:
        for (k, t, _), (first, x) in zip(jobs, pool.map(render, jobs)):
            whole = takes.setdefault((k, t), np.zeros((N,) + x.shape[1:], dtype=np.float32))
            whole[first:first + len(x)] += x[: N - first]

    kicks, snares = [b for b, v in D["kick"] if v > .5], [b for b, v in D["snare"] if v > .5]

    def duck(times, release):
        d = np.zeros(N)
        for b in times:
            i = int(b * SPB * SR)
            m = min(N - i, int(release * SR))
            d[i:i + m] = np.maximum(d[i:i + m], (1 - np.arange(m) / SR / release) ** 1.5)
        return E.lp(d, 250)

    d_kick, d_snare, d_pump = duck(kicks, .11), duck(snares, .09), duck(kicks + snares, SPB * .6)
    mix, send = np.zeros((N, 2)), np.zeros((N, 2))
    low = takes["sub", 0].astype(float)
    mix += (low * db(-17.5 - level(low)) * (1 - .92 * d_kick))[:, None]
    g = np.stack([takes["growl", 0], takes["growl", 1]], 1).astype(float)
    centre = P.lp(g.mean(1), 260)[:, None]
    g = centre + P.hp(g, 260)                                               # wide on top, one point below
    g = P.shelf(P.peak(g, 700, -3, .7), 3500, 5)
    g *= (db(-14.5 - level(g)) * (1 - .8 * d_kick) * (1 - .45 * d_snare))[:, None]
    mix += g
    send += P.hp(g, 800) * .06
    for k, (_, lvl, pan, rev, side, many) in VOICES.items():
        x = takes[k, 0].astype(float)
        x = P.pan(x, -.75, .5) + P.pan(takes[k, 1].astype(float), .75, .5) if many == 2 else P.pan(x, pan, .5)
        x = P.hp(x, 170 if k in ("cellos", "brass") else 230)
        x *= (db(lvl - level(x)) * np.clip(1 - side * d_pump, .05, 1))[:, None]
        mix += x
        send += x * rev
        if k in ("lead", "hook", "strings"):                                # a dotted-eighth echo
            j = int(.75 * SPB * SR)
            for n in (1, 2, 3):
                send[j * n:] += x[:-j * n] * .22 * .5 ** n
    kit = shots()
    drums, room = np.zeros((N + 4 * SR, 2)), np.zeros((N + 4 * SR, 2))
    for piece, hits in D.items():
        peak, pan, rev = KIT[piece]
        shot = P.pan(kit[piece], pan, 1.0)
        for b, v in hits:
            i = int(b * SPB * SR)
            drums[i:i + len(shot)] += shot * (v * peak)
            if rev:
                room[i:i + len(shot)] += shot * (v * peak * rev)
    send += room[:N]
    drums = np.tanh(1.25 * drums[:N]) / 1.1
    mix += drums

    rng = np.random.default_rng(9)
    for name in ("build", "build2"):                                        # noise that climbs, and a tone that climbs with it
        i, j = int(AT[name] * BAR * SR), int((AT[name] + 8) * BAR * SR - SPB * SR)
        pos, noise = np.linspace(0, 1, j - i), rng.standard_normal((j - i, 2))
        r = sum(P.lp(P.hp(noise, lo), hi) * (np.clip(1 - np.abs(pos * 3 - k), 0, 1) * pos ** 2)[:, None]
                for k, (lo, hi) in enumerate(((300, 1200), (900, 3500), (2500, 8000), (5000, 14000))))
        tone = Y.saw(Y.hz(53 + 24 * pos ** 1.6), j - i) * pos ** 2
        r = r / np.abs(r).max() + .22 * P.lp(tone, 5000)[:, None]
        mix[i:j] += r * .16
        send[i:j] += r * .04
    mix += P.convolve(P.hp(send, 280), P.hall(seconds=1.5, bright=1.0, predelay=.02)) * .5

    # the V: lows and highs up, the middle out of the way
    mix = P.hp(mix, 30, 4)
    mix = P.shelf(mix, 90, 1.5, high=False)
    mix = P.peak(mix, 550, -3.5, .55)
    mix = P.shelf(mix, 7000, 4.5)
    dark = P.lp(mix, 1100, 2)                                               # the intro's beat comes out from behind a door
    w = np.interp(np.arange(N), [int(8 * BAR * SR), int(16 * BAR * SR)], [.65, 0])
    mix = mix * (1 - w)[:, None] + dark * w[:, None]
    mix = ride(ride(mix))
    for name, bar, a, b in HUSH:                                            # everything stops, echoes too
        i, j = (int(((AT[name] + bar) * 4 + q) * SPB * SR) for q in (a, b))
        f = int(.012 * SR)
        mix[i:i + f] *= np.linspace(1, 0, f)[:, None]
        mix[i + f:j] = 0
    mix = P.master(mix, TARGET, ceiling=-1.2, warm=0.0, air=0.0, squeeze=1.4)
    mix[-3 * SR:] *= np.linspace(1, 0, 3 * SR)[:, None] ** 1.5
    mix[:220] *= np.linspace(0, 1, 220)[:, None]
    mix = np.concatenate([np.zeros((SR // 20, 2)), mix])
    print(f"{P.lufs(mix):.1f} LUFS, true peak {P.true_peak(mix):.1f} dB", file=sys.stderr)
    sf.write(path, mix.astype(np.float32), SR, subtype="PCM_16")


if __name__ == "__main__":
    main(sys.argv[1])
