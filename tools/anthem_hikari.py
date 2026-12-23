"""A hand-arranged, full-length dance-pop anthem on komorebi's SoundFont player.

Intro (filtered) -> Verse -> Build (snare roll, riser, break) -> Chorus (drop) -> Verse 2 -> Build 2
-> Final chorus a half step up -> Outro. Key D major, 128 BPM, J-pop "royal road" chorus (IV V iii vi).
"""
import sys
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve
from komorebi import engine as E, space, synth as Y, surge as S

BPM = 128
SPB = 60 / BPM          # seconds per beat
SR = E.SR
rng = np.random.default_rng(128)

NOTE = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "Bb": 10, "B": 11}


def midi(name):
    pc, octv = (name[:2], name[2:]) if name[1:2] in "#b" else (name[:1], name[1:])
    return NOTE[pc] + 12 * (int(octv) + 1)


def chord(sym):
    root = sym[:2] if sym[1:2] in "#b" else sym[:1]
    q = sym[len(root):]
    return NOTE[root], (0, 3, 7) if q == "m" else (0, 4, 7)


def voice(sym, lo, tr=0):
    r, shape = chord(sym)
    return sorted(lo + ((r + tr + i - lo) % 12) for i in shape)


def bars(text):
    """'D5:.5 E5:1 r:.5 | ...' -> list of bars, each [(beat, length, midi)]."""
    out = []
    for bar in text.split("|"):
        t, notes = 0.0, []
        for tok in bar.split():
            n, d = tok.split(":")
            d = float(d)
            if n != "r":
                notes.append((t, d, midi(n)))
            t += d
        assert abs(t - 4) < 1e-6, (bar, t)
        out.append(notes)
    return out


# ---- the song ---------------------------------------------------------------------------------

CHORUS_CH = "G A F#m Bm G A D D G A F#m Bm Em A D D".split()
VERSE_CH = "Bm G D A Bm G D A".split()
BUILD_CH = "G A F#m Bm Em F#m G A".split()

HOOK = bars("""
D5:.5 E5:.5 F#5:1 G5:.5 F#5:1.5 | E5:1 D5:.5 E5:.5 A5:2 | A5:.5 B5:.5 A5:.5 F#5:1 E5:.5 F#5:1 |
D5:1 B4:1.5 r:.5 A4:.5 C#5:.5 |
D5:.5 E5:.5 F#5:1 G5:.5 F#5:1.5 | E5:1 F#5:.5 G5:.5 A5:1 B5:1 | A5:2.5 F#5:.5 E5:.5 D5:.5 | D5:2 r:1 A4:.5 C#5:.5 |
D5:.5 E5:.5 F#5:1 G5:.5 F#5:1.5 | E5:1 D5:.5 E5:.5 A5:2 | A5:.5 B5:.5 A5:.5 F#5:1 E5:.5 F#5:1 |
D5:1 B4:1.5 r:.5 A4:.5 C#5:.5 |
G5:.5 F#5:.5 E5:1 G5:.5 B5:1.5 | A5:1 G5:.5 F#5:.5 E5:1 C#5:1 | D5:.5 E5:.5 F#5:.5 A5:.5 D6:2 | r:4
""")
VERSE = bars("""
r:.5 F#4:.5 B4:.5 B4:.5 C#5:.5 D5:1 r:.5 | D5:.5 C#5:.5 B4:.5 A4:.5 B4:2 |
r:.5 F#4:.5 A4:.5 A4:.5 B4:.5 D5:1 E5:.5 | E5:1.5 C#5:.5 A4:2 |
r:.5 F#4:.5 B4:.5 B4:.5 C#5:.5 D5:1 r:.5 | D5:.5 C#5:.5 B4:.5 D5:.5 G5:2 |
F#5:1 E5:.5 D5:.5 D5:.5 E5:.5 F#5:1 | E5:3 r:1
""")
BUILD = bars("""
B4:.5 D5:.5 B4:.5 D5:.5 E5:2 | C#5:.5 E5:.5 C#5:.5 E5:.5 F#5:2 | C#5:.5 F#5:.5 C#5:.5 F#5:.5 A5:2 | F#5:1 E5:1 D5:2 |
E5:.5 E5:.5 E5:.5 F#5:.5 G5:2 | F#5:.5 F#5:.5 F#5:.5 G5:.5 A5:2 | B5:4 | r:3 A4:.5 C#5:.5
""")
OUTRO = bars("D5:.5 E5:.5 F#5:1 G5:.5 F#5:1.5 | E5:1 F#5:.5 G5:.5 A5:2 | D6:4 | r:4")

# (name, chords, melody, transpose per bar)
SECTIONS = [
    ("intro", CHORUS_CH[:4] * 2, None, 0),
    ("verse", VERSE_CH, VERSE, 0),
    ("build", BUILD_CH, BUILD, 0),
    ("chorus", CHORUS_CH, HOOK, 0),
    ("verse2", VERSE_CH, VERSE, 0),
    ("build2", BUILD_CH, BUILD, [0] * 7 + [1]),   # the last bar is already in the new key: V of E-flat
    ("chorus2", CHORUS_CH, HOOK, 1),
    ("outro", "G A D D".split(), OUTRO, 1),
]
import os
import pedalboard as pb

L = {}
kicks = []        # (beat, velocity)
pumps = []        # (beat, depth) for the music sidechain
risers, drops = [], []
filt = []         # (start beat, end beat, from Hz, to Hz) master low-pass automation


def add(layer, beat, length, key, vel, **kw):
    vel = float(np.clip(vel + rng.normal(0, 0.025), 0.05, 1))
    L.setdefault(layer, []).append((beat * SPB, length * SPB, int(key), vel))


CRASH, TOM_H, TOM_M, TOM_L = 49, 50, 47, 43
SNARE, CLAP, HAT, OPENHAT, SHAKER = E.SNARE, E.CLAP, E.HAT, E.OPENHAT, E.TAMB


def drum(beat, key, vel):
    add("drums", beat, 0.25, key, vel)


def kick(beat, vel=1.0, pump=0.7):
    kicks.append((beat, vel))
    pumps.append((beat, pump))


bar0 = 0
for name, chords, melody, tr in SECTIONS:
    nb = len(chords)
    trs = tr if isinstance(tr, list) else [tr] * nb
    chorus, build, verse = name.startswith("chorus"), name.startswith("build"), name.startswith("verse")
    if name == "intro":
        filt.append((bar0 * 4, (bar0 + 6) * 4, 500, 500))
        filt.append(((bar0 + 6) * 4, (bar0 + 8) * 4, 500, 6000))
    if verse:
        filt.append((bar0 * 4, (bar0 + nb) * 4, 7000, 7000))
    if build:
        filt.append((bar0 * 4, (bar0 + nb) * 4, 6000, 18000))
    for i, sym in enumerate(chords):
        b = (bar0 + i) * 4
        t = trs[i]
        r = chord(sym)[0] + t
        sub_root = 26 + ((r - 26) % 12)            # D1..C#2: the real low end
        triad = voice(sym, 57, t)
        hi = voice(sym, 64, t)
        top = voice(sym, 69, t)
        last = i == nb - 1

        # ---- melody
        if melody:
            for mb, ml, key in melody[i]:
                key += t
                if chorus or name == "outro":
                    add("lead", b + mb, ml * 0.95, key, 0.95)
                    add("lead_oct", b + mb, ml * 0.6, key + 12, 0.6)
                    if name in ("chorus2", "outro"):
                        add("lead_hi", b + mb, ml * 0.95, key + 12, 0.75)
                elif build:
                    add("buildlead", b + mb, ml * 0.9, key, 0.7 + 0.03 * i)
                else:
                    add("vlead", b + mb, ml * 0.9, key, 0.85)
        if name == "intro" and i >= 4:
            for mb, ml, key in HOOK[i - 4]:
                add("bell", b + mb, ml * 0.5, key + 12, 0.7)

        # ---- harmony
        if name == "intro":
            for off in (0, 0.75, 1.5, 2.5, 3.25):
                for k in triad + [top[-1]]:
                    add("stab", b + off, 0.25, k, 0.8)
            for k in triad:
                add("pad", b, 4, k, 0.6)
        elif verse:
            for off in (0.5, 1.5, 2.5, 3.5) if name == "verse" else (0.5, 1.25, 2.5, 3.25, 3.75):
                for k in triad:
                    add("stab", b + off, 0.2, k, 0.55)
            for k in triad:
                add("pad", b, 4, k, 0.55)
        elif build and not last:
            for k in triad + [hi[-1]]:
                add("ss_build", b, 4, k, 0.5 + 0.06 * i)
            for s in range(8 if i < 6 else 16):
                for k in triad:
                    add("stab", b + s * (0.5 if i < 6 else 0.25), 0.18, k, 0.45 + 0.05 * i)
        elif chorus or (name == "outro" and i < 2):
            # the wall: a nine-voice supersaw chord from the root's fifth up to the top voice
            for k in [sub_root + 24, sub_root + 31] + triad + top:
                add("ss_chords", b, 3.9, k, 0.85)
            for off in (0, 0.75, 1.5, 2.5, 3.25):
                for k in hi + [hi[0] + 12]:
                    add("stab", b + off, 0.3, k, 0.9 if off in (0, 1.5) else 0.75)
        elif name == "outro" and i == 2:
            for k in [sub_root + 24, sub_root + 31] + triad + top:
                add("ss_chords", b, 7.5, k, 0.95)

        # ---- arp
        if (chorus or build) and not (build and last):
            tones = voice(sym, 74, t) + [voice(sym, 74, t)[0] + 12]
            order = (0, 1, 2, 3, 2, 1, 2, 3) * 2
            for s in range(16):
                add("arp", b + s * 0.25, 0.15, tones[order[s]], 0.6 if s % 4 == 0 else 0.42)

        # ---- low end
        if name == "intro" and i >= 4:
            add("sub", b, 3.9, sub_root, 0.6)
        elif verse:
            pattern = ((0, 1.5), (1.75, 0.6), (2.5, 1.4)) if name == "verse" else ((0, 1.4), (1.5, 0.4), (2.5, 0.9), (3.5, 0.4))
            for off, ln in pattern:
                add("b808", b + off, ln, sub_root + 12 if name == "verse2" and off == 3.5 else sub_root, 0.9)
        elif build and not last:
            n8 = 4 if i < 4 else 8 if i < 6 else 16
            for s in range(n8):
                add("sub", b + s * 4 / n8, 4 / n8 * 0.85, sub_root, 0.85)
        elif chorus or (name == "outro" and i < 2):
            for q in range(4):
                add("sub", b + q, 0.95, sub_root, 1.0)
                add("midbass", b + q + 0.02, 0.9, sub_root + 12, 0.9)
        elif name == "outro" and i == 2:
            add("b808", b, 6, sub_root, 1.0)

        # ---- drums
        if name == "intro" and i >= 4:
            for q in range(4):
                kick(b + q, 0.8, 0.3)
                drum(b + q + 0.5, OPENHAT, 0.35)
            if i == 6:
                risers.append((b, b + 8))
        elif verse:
            for k in (0, 1.75, 2.5) if name == "verse" else (0, 1, 2, 2.5, 3):
                kick(b + k, 0.9, 0.35)
            drum(b + 1, CLAP, 0.85)
            drum(b + 3, CLAP, 0.85)
            drum(b + 1, SNARE, 0.5)
            drum(b + 3, SNARE, 0.5)
            for s in range(8 if name == "verse" else 16):
                drum(b + s * (0.5 if name == "verse" else 0.25), HAT, 0.5 if s % 2 else 0.35)
            if last:
                for s in (3, 3.25, 3.5, 3.75):
                    drum(b + s, SNARE, 0.55 + (s - 3) * 0.5)
            if i == 0:
                drum(b, CRASH, 0.7)
        elif build:
            if i == 0:
                drum(b, CRASH, 0.8)
                risers.append((b, b + 31))
            if not last:
                for q in range(4):
                    kick(b + q, 0.85, 0.45)
            nn = 4 if i < 4 else 8 if i < 6 else 16
            stop = 2 if last else 4
            for s in range(int(nn * stop / 4)):
                prog = (i * 4 + s * 4 / nn) / 32
                drum(b + s * 4 / nn, SNARE, 0.35 + 0.6 * prog)
                if i >= 4:
                    drum(b + s * 4 / nn, CLAP, 0.3 + 0.6 * prog)
        elif chorus or (name == "outro" and i < 2):
            for q in range(4):
                kick(b + q, 1.0, 0.75)
                drum(b + q + 0.5, OPENHAT, 0.6)
            drum(b + 1, CLAP, 1.0)
            drum(b + 3, CLAP, 1.0)
            drum(b + 1, SNARE, 0.7)
            drum(b + 3, SNARE, 0.7)
            for s in range(16):
                if s % 4 != 2:
                    drum(b + s * 0.25, HAT, 0.3 if s % 2 else 0.45)
                drum(b + s * 0.25, SHAKER, 0.25 if s % 2 else 0.18)
            if i % 4 == 0:
                drum(b, CRASH, 1.0 if i == 0 else 0.75)
            if i == 0:
                drops.append(b)
            if last and chorus:
                for s, k in zip((2, 2.5, 3, 3.25, 3.5, 3.75), (TOM_H, TOM_H, TOM_M, TOM_M, TOM_L, TOM_L)):
                    drum(b + s, k, 0.9)
        elif name == "outro" and i == 2:
            kick(b, 1.0, 0.0)
            drum(b, CRASH, 1.0)
            drops.append(b)
    bar0 += nb

TOTAL = bar0 * 4 * SPB + 1.5
n = int(TOTAL * SR)
print(f"{bar0} bars, {TOTAL:.1f} s", file=sys.stderr)

# ---- voices -------------------------------------------------------------------------------------
V = {
    # layer: (render(notes) -> (n,2), pan, reverb send, level, pump: "music" | "sub" | None)
    "lead":      (lambda x: Y.supersaw(x, TOTAL, voices=7, detune=0.16, adsr=(0.004, 0.4, 0.9, 0.12), cutoff=6500,
                                       cutoff_env=5000, env_decay=0.12, vibrato=0.004, rng=rng), 0.0, 0.25, 0.21, "music"),
    "lead_oct":  (lambda x: Y.pluck(x, TOTAL, cutoff=1500, bright=9000, decay=0.12, rng=rng), 0.0, 0.3, 0.07, "music"),
    "lead_hi":   (lambda x: Y.supersaw(x, TOTAL, voices=7, detune=0.2, cutoff=8000, rng=rng), 0.0, 0.35, 0.08, "music"),
    "buildlead": (lambda x: Y.supersaw(x, TOTAL, voices=5, detune=0.12, cutoff=3500, rng=rng), 0.0, 0.3, 0.13, "music"),
    "vlead":     (lambda x: Y.pluck(x, TOTAL, voices=5, detune=0.08, cutoff=1200, bright=6000, decay=0.22, release=0.15, rng=rng), 0.0, 0.3, 0.16, "music"),
    "bell":      (lambda x: Y.pluck(x, TOTAL, voices=3, detune=0.05, cutoff=2500, bright=9000, decay=0.25, release=0.3, rng=rng), 0.2, 0.5, 0.08, None),
    "stab":      (lambda x: Y.pluck(x, TOTAL, voices=7, detune=0.18, cutoff=900, bright=6500, decay=0.1, release=0.08, rng=rng), -0.1, 0.25, 0.13, "music"),
    "pad":       (lambda x: Y.supersaw(x, TOTAL, voices=7, detune=0.2, adsr=(0.6, 1.0, 0.9, 0.8), cutoff=2200, rng=rng), 0.0, 0.5, 0.06, "music"),
    "ss_build":  (lambda x: Y.supersaw(x, TOTAL, voices=9, detune=0.24, adsr=(0.05, 1, 0.9, 0.2), rng=rng,
                                       cutoffs=[500 * 2 ** (6 * (s - x[0][0]) / (x[-1][0] - x[0][0] + 1e-9)) for s, *_ in x]), 0.0, 0.35, 0.10, "music"),
    "ss_chords": (lambda x: Y.supersaw(x, TOTAL, voices=9, detune=0.26, adsr=(0.01, 0.6, 0.9, 0.25), cutoff=12000, rng=rng), 0.0, 0.3, 0.21, "music"),
    "arp":       (lambda x: Y.pluck(x, TOTAL, voices=3, detune=0.06, cutoff=1200, bright=8000, decay=0.07, rng=rng), 0.35, 0.3, 0.05, "music"),
    "sub":       (lambda x: Y.sub(x, TOTAL, drive=1.8), 0.0, 0.0, 0.21, "sub"),
    "b808":      (lambda x: Y.bass808(x, TOTAL, drive=2.8, decay=1.0), 0.0, 0.0, 0.16, "sub"),
    "midbass":   (lambda x: Y.supersaw(x, TOTAL, voices=5, detune=0.1, width=0.3, adsr=(0.003, 0.3, 0.8, 0.05), cutoff=900, rng=rng), 0.0, 0.0, 0.09, "sub"),
}


def P(rel):
    return os.path.join(S.DATA, "patches_" + rel + ".fxp")


DRUMS = {
    SNARE:   [(P("3rdparty/Kinsey Dulcet/Percussion/909ish Snare"), 60, 0.5, 0, 0.15)],
    CLAP:    [(P("3rdparty/Kinsey Dulcet/Percussion/S+H Clap"), 60, 0.75, 0, 0.22), (P("3rdparty/TNMG/Drums/Clap - Noise Layer"), 60, 0.55, 0, 0.22)],
    HAT:     [(P("3rdparty/Kinsey Dulcet/Percussion/Tasty Hats"), 60, 0.3, 0.25, 0.05)],
    OPENHAT: [(P("3rdparty/Giana Brotherz/Drums/Open Hi-Hat"), 60, 0.42, -0.2, 0.08)],
    SHAKER:  [(P("3rdparty/Kinsey Dulcet/Percussion/Tasty Hats"), 72, 0.16, -0.4, 0.05)],
    CRASH:   [(P("3rdparty/Nick Moritz/FX/Noise Crash 1"), 60, 0.5, 0, 0.2)],
    TOM_H:   [(P("3rdparty/Malfunction/Drums/Tom 1"), 67, 0.9, 0.3, 0.15)],
    TOM_M:   [(P("3rdparty/Malfunction/Drums/Tom 1"), 62, 0.9, 0, 0.15)],
    TOM_L:   [(P("3rdparty/Malfunction/Drums/Tom 1"), 55, 0.9, -0.3, 0.15)],
}


def rms(x):
    m = np.abs(x).max(1) > 1e-4
    return np.sqrt(np.mean(x[m] ** 2)) if m.any() else 1


def panned(x, pan):
    p = (pan + 1) * np.pi / 4
    return x * np.array([np.cos(p), np.sin(p)]) * 1.414


def duck_curve(depth_scale, release):
    d = np.ones(n)
    for kb, depth in pumps:
        i = int(kb * SPB * SR)
        m = min(n - i, int(SPB * SR))
        if m > 0 and depth > 0:
            tt = E.tsec(m)
            shape = 1 - min(1, depth * depth_scale) * np.clip(1 - tt / release, 0, 1) ** 1.6
            d[i:i + m] = np.minimum(d[i:i + m], shape)
    return E.lp(d, 300)


pump_music = duck_curve(1.0, SPB * 0.85)    # the big-room pump
pump_sub = duck_curve(1.4, 0.16)            # the sub gets out of the kick's way, fast

mix = np.zeros((n, 2))
send = np.zeros((n, 2))
stems = {}
for layer, notes in L.items():
    if layer == "drums":
        continue
    render, pan, rev, level, pump = V[layer]
    x = render(notes)[:n]
    x = x / (rms(x) or 1) * level
    if pump == "music":
        x *= pump_music[:, None]
    elif pump == "sub":
        x *= pump_sub[:, None]
    x = panned(x, pan)
    stems[layer] = x
    mix += x
    send += x * rev
    print("voice", layer, file=sys.stderr)

# drums: our kick, Surge for the rest
kk = Y.kick([(kb * SPB, v) for kb, v in kicks], TOTAL, tune=49, punch=160, decay=0.38)[:n]
mix += kk / np.abs(kk).max() * 0.55
drums = np.zeros((n, 2))
by_key = {}
for s, l, key, v in L["drums"]:
    by_key.setdefault(key, []).append((s, v))
for key, hits in by_key.items():
    for k, (patch, play_key, g, pan, rv) in enumerate(DRUMS[key]):
        y = S.play(patch, [(s, 2.5 if key == CRASH else 0.2, play_key, v) for s, v in hits], TOTAL, key="d")[:n]
        S._plugins.pop("d", None)
        y = panned(y / (np.abs(y).max() or 1) * g, pan)
        drums += y
        send += y * rv * 0.3
    print("drum", key, file=sys.stderr)
mix += drums * 0.3

# risers (noise sweeping up, cut dead at the drop) and drop impacts with a sub boom
riser = np.zeros(n)
for a, b in risers:
    i, j = int(a * SPB * SR), int(b * SPB * SR)
    seg = j - i
    noise = rng.standard_normal(seg)
    pos = np.linspace(0, 1, seg)
    stages = [E.band(noise, lo, hi) for lo, hi in ((300, 1200), (800, 3000), (2000, 7000), (4000, 14000))]
    w = np.clip(pos * 3, 0, 3)
    out = sum(st * np.clip(1 - np.abs(w - k), 0, 1) for k, st in enumerate(stages))
    riser[i:j] += out * pos ** 2.2
riser = riser / (rms(riser[:, None]) or 1) * 0.05
mix += np.stack([riser, np.roll(riser, 300)], 1)
mix += Y.noise_hit([(d * SPB, 1) for d in drops], TOTAL, decay=0.7)[:n] / 3 * 0.12
m = int(2.0 * SR)
tt = E.tsec(m)
boom = np.sin(2 * np.pi * np.cumsum(36 + 80 * np.exp(-tt * 5)) / SR) * np.exp(-tt * 1.4)
bm = np.zeros(n)
for d in drops:
    E.place(bm, boom, d * SPB)
mix += bm[:, None] * 0.35

# reverb and the lead's dotted-eighth echo
hall = pb.Pedalboard([pb.HighpassFilter(300), pb.Reverb(room_size=0.85, damping=0.5, wet_level=1.0, dry_level=0.0, width=1.0)])
mix += hall(send.T.astype(np.float32), SR).T[:n] * 0.32
for nm in ("lead", "vlead"):
    if nm in stems:
        echo = pb.Pedalboard([pb.Delay(delay_seconds=SPB * 0.75, feedback=0.3, mix=1.0), pb.HighpassFilter(500), pb.LowpassFilter(6500)])
        mix += echo(stems[nm].T.astype(np.float32), SR).T[:n] * 0.16

# master low-pass automation: closed intro, a darker verse, builds opening up; choruses are fully open
fc = np.full(n, 20000.0)
for a, b, f0, f1 in filt:
    i, j = int(a * SPB * SR), int(b * SPB * SR)
    fc[i:j] = np.geomspace(f0, f1, j - i)
# apply as a crossfade over a few static filters (cheap and smooth enough)
bank = [(f, E.lp(E.lp(mix, f), f)) for f in (500, 1000, 2000, 4000, 7000)] + [(20000, mix)]
logf = np.log(np.clip(fc, 500, 20000))
out = np.zeros_like(mix)
fs = np.log([f for f, _ in bank])
for k, (f, y) in enumerate(bank):
    lo = fs[k - 1] if k else fs[k] - 1
    hi = fs[k + 1] if k + 1 < len(fs) else fs[k] + 1
    w = np.where(logf <= fs[k], np.clip((logf - lo) / (fs[k] - lo), 0, 1), np.clip((hi - logf) / (hi - fs[k]), 0, 1))
    out += y * w[:, None]
mix = out

# section levels: the drops hit hardest
DB = {"intro": (-6, -6), "verse": (-8.5, -8.5), "build": (-8, -2.5), "chorus": (0, 0), "verse2": (-8, -8),
      "build2": (-8, -2), "chorus2": (0.8, 0.8), "outro": (0.5, 0.5)}
gdb = np.full(n, DB["outro"][1])
b = 0
for name, chords, _, _ in SECTIONS:
    i, j = int(b * 4 * SPB * SR), int((b + len(chords)) * 4 * SPB * SR)
    gdb[i:j] = np.linspace(*DB[name], j - i)
    b += len(chords)
mix *= 10 ** (gdb / 20)[:, None]

mix = E.hp(mix, 22)
mix /= np.abs(mix).max() or 1
master = pb.Pedalboard([pb.HighShelfFilter(cutoff_frequency_hz=7000, gain_db=3.5),
                        pb.LowShelfFilter(cutoff_frequency_hz=80, gain_db=1.5),
                        pb.Compressor(threshold_db=-14, ratio=2.5, attack_ms=20, release_ms=150), pb.Gain(10),
                        pb.Limiter(threshold_db=-1.0, release_ms=100)])
mix = master((mix * 0.7).T.astype(np.float32), SR).T.astype(float)
fo = int(3.0 * SR)
mix[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 1.5
mix *= 10 ** ((-16.0 - space.lufs(mix)) / 20)                 # -16 LUFS, like the other songs
mix *= space.limit_gain(mix)[:, None]                        # only acts if that is raised a lot
print(f"{space.lufs(mix):.1f} LUFS, true peak {space.true_peak(mix):.1f} dB", file=sys.stderr)
sf.write(sys.argv[1], mix.astype(np.float32), SR, subtype="PCM_16")
