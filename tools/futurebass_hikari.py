"""「光の方へ」future bass version. 150 BPM, D major, half-time drops.

Intro -> Verse -> Build (the sung hook) -> Drop 1 -> Break (piano) -> Build 2 -> Drop 2 (varied) -> Outro.
Chords are extended and openly voiced (maj9, sus4, m7(11), m9); drop chords scoop up in pitch and wobble;
the drop's lead is a short pitched-up vocal chop hook; the bass is a sine sub plus a driven mid layer.

    python tools/futurebass_hikari.py out.wav
"""
import os
import sys
import numpy as np
import soundfile as sf
import pedalboard as pb
from komorebi import engine as E, space, synth as Y, surge as S

BPM = 150
SPB = 60 / BPM
SR = 44100
rng = np.random.default_rng(150)
NOTE = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "Bb": 10, "B": 11}


def midi(name):
    pc, o = (name[:2], name[2:]) if name[1:2] in "#b" else (name[:1], name[1:])
    return NOTE[pc] + 12 * (int(o) + 1)


def bars(text):
    out = []
    for bar in text.split("|"):
        t, notes = 0.0, []
        for tok in bar.split():
            nm, d = tok.split(":")
            if nm != "r":
                notes.append((t, float(d), midi(nm)))
            t += float(d)
        assert abs(t - 4) < 1e-6, (bar, t)
        out.append(notes)
    return out


# ---- harmony: open voicings with the colour notes on top; bass roots kept apart -----------------
CH = {  # name: (bass root midi in D1..C#2, voicing)
    "Gmaj9":  (31, [55, 62, 66, 69, 71, 74]),
    "Asus4":  (33, [57, 62, 64, 69, 71, 76]),
    "Aadd9":  (33, [57, 61, 64, 69, 71, 76]),
    "F#m11":  (30, [54, 61, 64, 69, 71, 73]),
    "Bm9":    (35, [59, 62, 66, 69, 73, 74]),
    "Em9":    (28, [52, 59, 62, 66, 67, 71]),
    "Dmaj9":  (26, [57, 61, 64, 66, 69, 73]),
    "D/F#":   (30, [57, 62, 66, 69, 74, 76]),
}
DROP_A = ["Gmaj9", "Aadd9", "F#m11", "Bm9", "Gmaj9", "Aadd9", "Bm9", "D/F#"]
DROP_B = ["Gmaj9", "Aadd9", "F#m11", "Bm9", "Em9", "F#m11", "Gmaj9", "Aadd9"]
VERSE = ["Bm9", "Gmaj9", "Dmaj9", "Aadd9"] * 2
BUILD = ["Gmaj9", "Aadd9", "F#m11", "Bm9", "Em9", "Aadd9", "Gmaj9", "Aadd9"]

# the original hook, now sung by the voice synth over the build
HOOK = bars("""
D5:.5 E5:.5 F#5:1 G5:.5 F#5:1.5 | E5:1 D5:.5 E5:.5 A5:2 | A5:.5 B5:.5 A5:.5 F#5:1 E5:.5 F#5:1 |
D5:1 B4:1.5 r:1.5 | G5:.5 F#5:.5 E5:1 G5:.5 B5:1.5 | A5:1 G5:.5 F#5:.5 E5:1 C#5:1 | D5:.5 E5:.5 F#5:.5 A5:.5 B5:2 |
r:4
""")
VERSE_MEL = bars("""
r:.5 F#4:.5 B4:.5 B4:.5 C#5:.5 D5:1 r:.5 | D5:.5 C#5:.5 B4:.5 A4:.5 B4:2 |
r:.5 F#4:.5 A4:.5 A4:.5 B4:.5 D5:1 E5:.5 | E5:1.5 C#5:.5 A4:2 |
r:.5 F#4:.5 B4:.5 B4:.5 C#5:.5 D5:1 r:.5 | D5:.5 C#5:.5 B4:.5 D5:.5 G5:2 |
F#5:1 E5:.5 D5:.5 D5:.5 E5:.5 F#5:1 | E5:3 r:1
""")
# the drop hook: short, syncopated, chord tones up high, sung as chops
CHOP_A = bars("""
F#5:.5 r:.25 A5:.25 r:.5 B5:.5 r:.5 A5:.25 r:.25 F#5:1 | E5:.5 r:.25 A5:.25 r:.5 B5:.5 r:.5 C#6:.5 r:1 |
C#6:.5 r:.25 B5:.25 r:.5 A5:.5 r:.5 E5:.25 r:.25 F#5:1 | D6:.75 C#6:.25 r:.5 B5:.5 r:.5 F#5:1.5 |
F#5:.5 r:.25 A5:.25 r:.5 B5:.5 r:.5 A5:.25 r:.25 F#5:1 | E5:.5 r:.25 A5:.25 r:.5 B5:.5 r:.5 C#6:.5 r:1 |
D6:.5 r:.25 F#6:.25 r:.5 E6:.5 r:.5 D6:.25 r:.25 B5:1 |
F#5:.25 F#5:.25 F#5:.25 F#5:.25 A5:.25 A5:.25 B5:.25 B5:.25 C#6:.25 C#6:.25 D6:.25 D6:.25 E6:.5 r:.5
""")
CHOP_B = CHOP_A[:6] + bars("""
D6:.5 r:.25 F#6:.25 r:.5 E6:.5 r:.5 D6:.25 r:.25 B5:1 | A5:.5 B5:.5 C#6:.5 E6:.5 F#6:2
""")

# drop chord rhythms (beat, length) per bar: the off-grid future-bass stab pattern, with a held wobble at the end
RHY_A = [(0, 0.7), (0.75, 0.5), (1.5, 0.9), (2.5, 0.4), (3.0, 1.0)]
RHY_B = [(0, 1.4), (1.5, 0.4), (2.0, 2.0)]   # drop 2: longer chords that wobble in triplets

CHOP_VOWELS = ["ia", "a", "ua", "o", "ea", "a", "ia", "u", "oa", "e"]
TOP_VOWELS = ["a", "a", "oa", "a", "e", "ia", "o", "a", "u", "a"]

SECTIONS = [("intro", VERSE[:4] * 2), ("verse", VERSE), ("build", BUILD), ("drop", DROP_A + DROP_B),
            ("break", DROP_A), ("build2", BUILD), ("drop2", DROP_A + DROP_B), ("outro", ["Gmaj9", "Aadd9", "Dmaj9", "Dmaj9"])]

L = {}
kicks, pumps, risers, drops, swells, filt = [], [], [], [], [], []


def add(layer, beat, length, key, vel):
    L.setdefault(layer, []).append((beat * SPB, length * SPB, int(key), float(np.clip(vel + rng.normal(0, 0.025), 0.05, 1))))


SNARE, CLAP, HAT, OPENHAT, CRASH, SNAP = E.SNARE, E.CLAP, E.HAT, E.OPENHAT, 49, 37


def drum(beat, key, vel):
    add("drums", beat, 0.2, key, vel)


def kick(beat, vel=1.0, pump=0.7):
    kicks.append((beat, vel))
    pumps.append((beat, pump))


def hats_trap(b, roll, lift=0.0):
    """Trap hats: eighths, with a sixteenth or thirty-second roll at the end of the bar."""
    for s in range(8):
        drum(b + s * 0.5, HAT, (0.5 if s % 2 == 0 else 0.35) + lift)
    if roll == 1:
        for s in range(4):
            drum(b + 3 + s * 0.25, HAT, 0.3 + s * 0.08)
    elif roll == 2:
        for s in range(8):
            drum(b + 3 + s * 0.125, HAT, 0.25 + s * 0.05)


bar0 = 0
for name, chords in SECTIONS:
    nb = len(chords)
    drop, build = name.startswith("drop"), name.startswith("build")
    if name == "intro":
        filt += [(bar0 * 4, (bar0 + 6) * 4, 700, 700), ((bar0 + 6) * 4, (bar0 + 8) * 4, 700, 8000)]
    if name in ("verse", "break"):
        filt.append((bar0 * 4, (bar0 + nb) * 4, 9000, 9000))
    if build:
        filt.append((bar0 * 4, (bar0 + nb) * 4, 5000, 18000))
    for i, sym in enumerate(chords):
        b = (bar0 + i) * 4
        root, vc = CH[sym]
        last = i == nb - 1

        if name in ("intro", "break"):
            # piano: broken, roomy; the break also echoes the chop hook softly
            for k, note in enumerate(vc):
                add("piano", b + k * 0.25, 3.5 - k * 0.25, note, 0.55 if k else 0.65)
            add("piano", b, 3.8, root + 12, 0.5)
            if name == "intro" and i >= 4:
                for mb, ml, key in CHOP_A[i - 4]:
                    add("chop_soft", b + mb, ml, key, 0.65)
            if name == "break":
                for mb, ml, key in CHOP_A[i]:
                    add("chop_soft", b + mb, ml, key, 0.55)
                add("sub", b, 3.8, root, 0.6)
                for k in vc:
                    add("pad", b, 4, k, 0.5)
        elif name == "verse":
            for off in (0.5, 1.75, 2.5, 3.5):
                for k in vc[1:5]:
                    add("pluck", b + off, 0.2, k, 0.55)
            for mb, ml, key in VERSE_MEL[i]:
                add("vlead", b + mb, ml * 0.9, key, 0.85)
            for off, ln in ((0, 1.4), (1.75, 0.6), (2.5, 1.4)):
                add("b808", b + off, ln, root, 0.9)
            kick(b, 0.9, 0.35)
            kick(b + 2.5, 0.7, 0.3)
            drum(b + 2, CLAP, 0.85)
            drum(b + 2, SNAP, 0.5)
            hats_trap(b, 1 if i % 4 == 3 else 0)
            if i == 0:
                drum(b, CRASH, 0.6)
        elif build:
            # the sung hook, pads swelling, the snare roll tightening
            for mb, ml, key in HOOK[i]:
                add("topline", b + mb, ml * 0.95, key, 0.8 + 0.02 * i)
            if not last:
                for k in vc:
                    add("pad", b, 4, k, 0.5 + 0.05 * i)
                for s in range(8 if i < 6 else 16):
                    for k in vc[1:5]:
                        add("pluck", b + s * (0.5 if i < 6 else 0.25), 0.15, k, 0.4 + 0.05 * i)
                add("sub", b, 3.9, root, 0.7)
            if i == 0:
                risers.append((b, b + 30))
                drum(b, CRASH, 0.7)
            nn = 4 if i < 4 else 8 if i < 6 else 16
            stop = 2 if last else 4
            for s in range(int(nn * stop / 4)):
                prog = (i * 4 + s * 4 / nn) / 32
                drum(b + s * 4 / nn, SNARE, 0.3 + 0.65 * prog)
                if i >= 4:
                    drum(b + s * 4 / nn, CLAP, 0.25 + 0.6 * prog)
            if not last:
                for q in range(4 if i >= 4 else 2):
                    kick(b + q * (1 if i >= 4 else 2), 0.8, 0.4)
            if last:
                swells.append(b + 4)               # a reversed reverb of the drop chord, ending on the drop
                add("chop", b + 3, 0.25, 74, 0.9)  # "hey" pickup, then a breath of silence
                add("chop", b + 3.5, 0.4, 81, 1.0)
        elif drop:
            second = name == "drop2"
            half = i >= 8
            rhy = RHY_B if second and half else RHY_A
            arc = 0.82 + 0.12 * (i % 4) / 3          # each four-bar phrase leans forward
            for h, (off, ln) in enumerate(rhy):
                accent = 1.0 if h == 0 else 0.86 if off % 1 == 0 else 0.78
                for k in vc:
                    add("chords_b" if rhy is RHY_B else "chords", b + off, ln, k, arc * accent)
                    add("chords_hi", b + off, ln * 0.6, k + 12, 0.45 * accent)
            chop = (CHOP_B if second else CHOP_A)[i % 8]
            for mb, ml, key in chop:
                add("chop", b + mb, ml, key + (12 if second and i >= 12 else 0), (0.95 if mb % 1 == 0 else 0.8) * (0.9 + 0.1 * (i % 4) / 3))
            # bass: sub on the roots, a driven mid layer with the chord hits
            add("sub", b, 1.9, root, 1.0)
            add("sub", b + 2, 1.9, root if i % 2 == 0 else root + (12 if i % 4 == 1 else 7), 0.95)
            for off, ln in rhy:
                add("midbass", b + off, ln * 0.9, root + 24, 0.9)
            # half-time drums; drop 2's second half goes double-time
            if second and half:
                for q in (0, 1.5, 2.5):
                    kick(b + q, 1.0, 0.65)
                drum(b + 1, CLAP, 1.0)
                drum(b + 3, CLAP, 1.0)
                drum(b + 1, SNARE, 0.7)
                drum(b + 3, SNARE, 0.7)
                for s in range(16):
                    drum(b + s * 0.25, HAT, 0.45 if s % 2 == 0 else 0.3)
            else:
                kick(b, 1.0, 0.8)
                if i % 2:
                    kick(b + 2.5, 0.85, 0.55)
                kick(b + 3.5, 0.6, 0.3) if i % 4 == 3 else None
                drum(b + 2, CLAP, 1.0)
                drum(b + 2, SNARE, 0.75)
                drum(b + 2, SNAP, 0.6)
                hats_trap(b, (1, 0, 2, 0)[i % 4], lift=0.2)
                drum(b + 1.5, OPENHAT, 0.4)
            if i % 8 == 0:
                drum(b, CRASH, 1.0 if i == 0 else 0.7)
            if i == 0:
                drops.append(b)
        elif name == "outro":
            for k in vc:
                add("chords", b, 3.5 if i < 2 else 7.5, k, 0.8) if i < 3 else None
            if i == 0:
                drum(b, CRASH, 0.9)
                kick(b, 1.0, 0.0)
            if i < 3:
                add("sub", b, 3.9 if i < 2 else 7.5, root, 0.8)
            if i < 2:
                for mb, ml, key in CHOP_A[i]:
                    add("chop_soft", b + mb, ml, key, 0.7)
    bar0 += nb

TOTAL = bar0 * 4 * SPB + 3.0
n = int(TOTAL * SR)
print(f"{bar0} bars, {TOTAL:.1f} s", file=sys.stderr)

# ---- voices -------------------------------------------------------------------------------------
V = {   # layer: (render, pan, reverb send, level, sidechain)
    # every voice now breathes: a real attack, a release that rings into the next hit, filters that move
    "chords":    (lambda x: Y.supersaw(x, TOTAL, voices=9, detune=0.3, adsr=(0.012, 0.45, 0.72, 0.35), cutoff=3200,
                                       cutoff_env=7000, env_decay=0.14, cutoff_rise=4500, drift=7, fade=0.2,
                                       bend=2.0, bend_time=0.08, rng=rng), 0.0, 0.3, 0.20, "music"),
    "chords_b":  (lambda x: Y.supersaw(x, TOTAL, voices=9, detune=0.3, adsr=(0.02, 0.5, 0.8, 0.4), cutoff=3500,
                                       cutoff_env=6000, env_decay=0.16, cutoff_rise=5000, drift=7, bend=2.5, bend_time=0.1,
                                       trem_hz=BPM / 60 * 3, trem_depth=0.75, trem_from=SPB * 0.5, rng=rng), 0.0, 0.3, 0.20, "music"),
    "chords_hi": (lambda x: Y.supersaw(x, TOTAL, voices=7, detune=0.22, adsr=(0.01, 0.25, 0.35, 0.3), cutoff=7000,
                                       cutoff_env=6000, env_decay=0.1, drift=9, bend=2.0, rng=rng), 0.0, 0.4, 0.085, "music"),
    "chop":      (lambda x: Y.sing(x, TOTAL, vowels=CHOP_VOWELS, shift=1.25, breath=0.05, vibrato=0.12, glide=0.03,
                                   scoop=1.0, attack=0.012, release=0.13, gap=0.06, dip=0.3, swell=0.05, tail=0.45,
                                   consonant=0.06, rng=rng), 0.0, 0.35, 0.17, "music"),
    "chop_soft": (lambda x: Y.sing(x, TOTAL, vowels=CHOP_VOWELS, shift=1.2, breath=0.08, vibrato=0.1, glide=0.04,
                                   scoop=0.6, attack=0.05, release=0.35, gap=0.06, tail=0.5, rng=rng), 0.15, 0.6, 0.08, None),
    "topline":   (lambda x: Y.sing(x, TOTAL, vowels=TOP_VOWELS, shift=1.1, breath=0.07, vibrato=0.35, glide=0.07,
                                   scoop=0.8, attack=0.08, release=0.3, gap=0.12, dip=0.3, swell=0.2, tail=0.3,
                                   consonant=0.03, rng=rng), 0.0, 0.4, 0.16, "music"),
    "vlead":     (lambda x: Y.pluck(x, TOTAL, voices=5, detune=0.08, cutoff=1200, bright=5000, decay=0.3, release=0.35,
                                    attack=0.006, sustain=0.15, drift=5, rng=rng), 0.0, 0.35, 0.13, "music"),
    "pluck":     (lambda x: Y.pluck(x, TOTAL, voices=7, detune=0.15, cutoff=800, bright=4500, decay=0.12, release=0.3,
                                    attack=0.004, drift=6, rng=rng), -0.15, 0.35, 0.09, "music"),
    "pad":       (lambda x: Y.supersaw(x, TOTAL, voices=7, detune=0.2, adsr=(1.2, 1.5, 0.9, 1.8), cutoff=1000,
                                       cutoff_rise=3500, drift=10, rng=rng), 0.0, 0.55, 0.07, "music"),
    "piano":     (lambda x: E.play(x, 0, n), 0.0, 0.45, 0.13, None),
    "sub":       (lambda x: Y.sub(x, TOTAL, drive=1.6), 0.0, 0.0, 0.22, "sub"),
    "b808":      (lambda x: Y.bass808(x, TOTAL, drive=2.5, decay=0.9), 0.0, 0.0, 0.17, "sub"),
    "midbass":   (lambda x: Y.supersaw(x, TOTAL, voices=5, detune=0.15, width=0.4, adsr=(0.006, 0.3, 0.7, 0.12),
                                       cutoff=1500, cutoff_env=2500, env_decay=0.08, cutoff_rise=1500, drift=5, bend=2.0,
                                       rng=rng), 0.0, 0.0, 0.09, "sub"),
}


def P(rel):
    return os.path.join(S.DATA, "patches_" + rel + ".fxp")


DRUMS = {
    SNARE:   [(P("3rdparty/Kinsey Dulcet/Percussion/909ish Snare"), 60, 0.55, 0, 0.3)],
    CLAP:    [(P("3rdparty/Kinsey Dulcet/Percussion/S+H Clap"), 60, 0.8, 0, 0.35), (P("3rdparty/TNMG/Drums/Clap - Noise Layer"), 60, 0.55, 0, 0.35)],
    SNAP:    [(P("3rdparty/Cybersoda/Drums/Snap"), 60, 0.4, 0.1, 0.2)],
    HAT:     [(P("3rdparty/Kinsey Dulcet/Percussion/Tasty Hats"), 60, 0.3, 0.2, 0.05)],
    OPENHAT: [(P("3rdparty/Giana Brotherz/Drums/Open Hi-Hat"), 60, 0.35, -0.2, 0.08)],
    CRASH:   [(P("3rdparty/Nick Moritz/FX/Noise Crash 1"), 60, 0.5, 0, 0.2)],
}


def rms(x):
    m = np.abs(x).max(1) > 1e-4
    return np.sqrt(np.mean(x[m] ** 2)) if m.any() else 1


def panned(x, pan):
    p = (pan + 1) * np.pi / 4
    return x * np.array([np.cos(p), np.sin(p)]) * 1.414


def duck_curve(scale, release):
    d = np.ones(n)
    for kb, depth in pumps:
        i = int(kb * SPB * SR)
        m = min(n - i, int(2 * SPB * SR))
        if m > 0 and depth > 0:
            shape = 1 - min(1, depth * scale) * np.clip(1 - E.tsec(m) / release, 0, 1) ** 1.8
            d[i:i + m] = np.minimum(d[i:i + m], shape)
    return E.lp(d, 250)


pump_music = duck_curve(1.0, SPB * 1.1)
pump_sub = duck_curve(1.5, 0.2)

chorus_fx = pb.Pedalboard([pb.Chorus(rate_hz=0.7, depth=0.25, centre_delay_ms=8, feedback=0.0, mix=0.5)])
mix, send, stems = np.zeros((n, 2)), np.zeros((n, 2)), {}
for layer, notes in L.items():
    if layer == "drums":
        continue
    render, pan, rev, level, pump = V[layer]
    x = render(notes)[:n]
    if layer.startswith("chords"):
        x = chorus_fx(x.T.astype(np.float32), SR).T.astype(float)
        x = Y.ott(x, 0.55)
        x = np.tanh(x / (np.abs(x).max() or 1) * 1.6)
    if layer == "midbass":
        x = Y._hp(np.tanh(x / (np.abs(x).max() or 1) * 4), 160)
    if layer.startswith("chop") or layer == "topline":
        x = Y._hp(x, 250)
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

kk = Y.kick([(kb * SPB, v) for kb, v in kicks], TOTAL, tune=52, punch=170, decay=0.45, click=0.6)[:n]
mix += kk / np.abs(kk).max() * 0.58
drums = np.zeros((n, 2))
by_key = {}
for s, l, key, v in L["drums"]:
    by_key.setdefault(key, []).append((s, v))
for key, hits in by_key.items():
    for patch, play_key, g, pan, rv in DRUMS[key]:
        y = S.play(patch, [(s, 2.5 if key == CRASH else 0.2, play_key, v) for s, v in hits], TOTAL, key="d")[:n]
        S._plugins.pop("d", None)
        y = panned(y / (np.abs(y).max() or 1) * g, pan)
        drums += y
        send += y * rv * 0.3
    print("drum", key, file=sys.stderr)
mix += drums * 0.32

# FX: noise risers cut at the drop, reversed-reverb swells into the drop, impacts with a sub boom
riser = np.zeros(n)
for a, b in risers:
    i, j = int(a * SPB * SR), int(b * SPB * SR)
    seg = j - i
    noise = rng.standard_normal(seg)
    pos = np.linspace(0, 1, seg)
    stages = [E.band(noise, lo, hi) for lo, hi in ((300, 1200), (800, 3000), (2000, 7000), (4000, 14000))]
    w = np.clip(pos * 3, 0, 3)
    riser[i:j] += sum(st * np.clip(1 - np.abs(w - k), 0, 1) for k, st in enumerate(stages)) * pos ** 2.2
mix += np.stack([riser, np.roll(riser, 300)], 1) / (rms(riser[:, None]) or 1) * 0.04
long_verb = pb.Pedalboard([pb.Reverb(room_size=0.97, damping=0.3, wet_level=1.0, dry_level=0.0, width=1.0)])
for at in swells:
    hit = Y.supersaw([(0, SPB * 0.5, k, 0.9) for k in CH["Gmaj9"][1]], SPB * 8, voices=7, detune=0.25, rng=rng)
    tail = long_verb(hit.T.astype(np.float32), SR).T[::-1]
    seg = tail[-int(SPB * 4 * SR):]
    seg = seg / (np.abs(seg).max() or 1) * 0.35
    j = int(at * SPB * SR)
    mix[j - len(seg):j] += seg
mix += Y.noise_hit([(d * SPB, 1) for d in drops], TOTAL, decay=0.8)[:n] / 3 * 0.1
m = int(2.2 * SR)
tt = E.tsec(m)
boom = np.sin(2 * np.pi * np.cumsum(34 + 90 * np.exp(-tt * 5)) / SR) * np.exp(-tt * 1.3)
bm = np.zeros(n)
for d in drops:
    E.place(bm, boom, d * SPB)
mix += bm[:, None] * 0.35

hall = pb.Pedalboard([pb.HighpassFilter(300), pb.Reverb(room_size=0.88, damping=0.45, wet_level=1.0, dry_level=0.0, width=1.0)])
mix += hall(send.T.astype(np.float32), SR).T[:n] * 0.32
for nm, fb, lvl in (("chop", 0.3, 0.14), ("topline", 0.3, 0.16), ("vlead", 0.3, 0.14), ("chop_soft", 0.45, 0.25)):
    if nm in stems:
        echo = pb.Pedalboard([pb.Delay(delay_seconds=SPB * 0.75, feedback=fb, mix=1.0), pb.HighpassFilter(500), pb.LowpassFilter(7000)])
        mix += echo(stems[nm].T.astype(np.float32), SR).T[:n] * lvl

# master low-pass automation (closed intro, darker verse and break, builds opening up)
fc = np.full(n, 20000.0)
for a, b, f0, f1 in filt:
    i, j = int(a * SPB * SR), int(b * SPB * SR)
    fc[i:j] = np.geomspace(f0, f1, j - i)
bank = [(f, E.lp(E.lp(mix, f), f)) for f in (700, 1400, 2800, 5000, 9000)] + [(20000, mix)]
logf, fs = np.log(np.clip(fc, 700, 20000)), np.log([f for f, _ in bank])
out = np.zeros_like(mix)
for k, (f, y) in enumerate(bank):
    lo = fs[k - 1] if k else fs[k] - 1
    hi = fs[k + 1] if k + 1 < len(fs) else fs[k] + 1
    w = np.where(logf <= fs[k], np.clip((logf - lo) / (fs[k] - lo), 0, 1), np.clip((hi - logf) / (hi - fs[k]), 0, 1))
    out += y * w[:, None]
mix = out

DB = {"intro": (-7, -7), "verse": (-8, -8), "build": (-10, -4.5), "drop": (0, 0), "break": (-9, -9),
      "build2": (-10, -4), "drop2": (0.6, 0.6), "outro": (-1, -4)}
gdb = np.full(n, -4.0)
b = 0
for name, chords in SECTIONS:
    i, j = int(b * 4 * SPB * SR), int((b + len(chords)) * 4 * SPB * SR)
    gdb[i:j] = np.linspace(*DB[name], j - i)
    b += len(chords)
mix *= 10 ** (gdb / 20)[:, None]

mix = E.hp(mix, 22)
mix /= np.abs(mix).max() or 1
master = pb.Pedalboard([pb.HighShelfFilter(cutoff_frequency_hz=8000, gain_db=2.5), pb.LowShelfFilter(cutoff_frequency_hz=70, gain_db=1.0),
                        pb.Compressor(threshold_db=-14, ratio=2.5, attack_ms=25, release_ms=150), pb.Gain(10),
                        pb.Limiter(threshold_db=-1.0, release_ms=100)])
mix = master((mix * 0.7).T.astype(np.float32), SR).T.astype(float)
fo = int(4.0 * SR)
mix[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 1.5
mix *= 10 ** ((-16.0 - space.lufs(mix)) / 20)                 # -16 LUFS, like the other songs
mix *= space.limit_gain(mix)[:, None]                        # only acts if that is raised a lot
print(f"{space.lufs(mix):.1f} LUFS, true peak {space.true_peak(mix):.1f} dB", file=sys.stderr)
sf.write(sys.argv[1], mix.astype(np.float32), SR, subtype="PCM_16")
