"""「雨上がりのスウィング」: a medium-swing jazz tune for a small club quintet (piano, vibraphone, guitar, bass, drums).

F major, 138 BPM, 32-bar AABA. Intro -> theme -> piano solo (AA) and vibraphone solo (BA) -> guitar solo, a shout
and a drum break (four bars each) -> last bridge and A -> tag, slowing down onto two held chords.

The theme is voiced the way the 1950s piano-and-vibes quintets did it: the piano plays "locked hands" (four-note close
chords under every melody note, with the melody doubled an octave down), the vibraphone doubles the top line and the
guitar the bottom one. Melodies and solos are written out by hand; the walking bass is searched for note by note over
the chord chart, and the left-hand comping picks rootless voicings that move as little as possible.

The piano is the recorded Salamander Grand (CC BY 3.0: credit it), so run `python -m komorebi fetch` once first.
Usage: python tools/jazz_ameagari.py out.wav [folder for stems]
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import numpy as np
import soundfile as sf
from komorebi import engine as E, samples as S, scores, space as P

BPM = 138
SR = E.SR
TARGET = -16.0       # LUFS, like the other songs
rng = np.random.default_rng(1138)

PC = {"C": 0, "Db": 1, "C#": 1, "D": 2, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "Bb": 10, "B": 11}
# kind: (four notes for close voicings, scale for the bass, rootless left-hand voicing)
KINDS = {
    "maj7":  ((0, 4, 7, 9),  (0, 2, 4, 5, 7, 9, 11), (4, 7, 9, 2)),
    "6":     ((0, 4, 7, 9),  (0, 2, 4, 5, 7, 9, 11), (4, 7, 9, 2)),
    "maj9":  ((0, 4, 7, 9),  (0, 2, 4, 5, 7, 9, 11), (4, 7, 11, 2)),
    "m7":    ((0, 3, 7, 10), (0, 2, 3, 5, 7, 9, 10), (3, 7, 10, 2)),
    "7":     ((2, 4, 7, 10), (0, 2, 4, 5, 7, 9, 10), (4, 9, 10, 2)),
    "7b9":   ((1, 4, 7, 10), (0, 1, 4, 5, 7, 8, 10), (4, 7, 10, 1)),
    "m7b5":  ((0, 3, 6, 10), (0, 1, 3, 5, 6, 8, 10), (3, 6, 10, 0)),
}
BASS_TONES = {"maj7": (0, 4, 7, 9), "6": (0, 4, 7, 9), "maj9": (0, 4, 7), "m7": (0, 3, 7, 10), "7": (0, 4, 7, 10), "7b9": (0, 4, 7, 10),
              "m7b5": (0, 3, 6, 10)}


def chart(text):
    """'Fmaj7 Em7b5,A7b9' -> bars, each [(beat, length, root, kind)]."""
    bars = []
    for bar in text.split():
        syms = bar.split(",")
        one = 4 / len(syms)
        out = []
        for i, s in enumerate(syms):
            root = s[:2] if s[1:2] in ("b", "#") else s[:1]
            out.append((i * one, one, PC[root], s[len(root):]))
            assert out[-1][3] in KINDS, s
        bars.append(out)
    return bars


def line(text):
    """'C6:1.5 r:1/2 | ...' -> bars, each [(beat, length, midi)]; every bar has to add up to four beats."""
    bars = []
    for bar in text.strip().split("|"):
        t, notes = Fraction(0), []
        for tok in bar.split():
            name, d = tok.split(":")
            d = Fraction(d)
            if name != "r":
                notes.append((float(t), float(d), PC[name[:-1]] + 12 * (int(name[-1]) + 1)))
            t += d
        assert t == 4, (bar, float(t))
        bars.append(notes)
    return bars


# ---- the tune -----------------------------------------------------------------------------------

A1 = "Fmaj7 Em7b5,A7b9 Dm7 Cm7,F7 Bbmaj7 Bbm7,Eb7 Am7,D7b9 Gm7,C7"
A2 = "Fmaj7 Em7b5,A7b9 Dm7 Cm7,F7 Bbmaj7 Bbm7,Eb7 Gm7,C7 F6,F7b9"
A3 = "Fmaj7 Em7b5,A7b9 Dm7 Cm7,F7 Bbmaj7 Bbm7,Eb7 Gm7,C7 F6"
B = "Bbm7 Eb7 Abmaj7 Dbmaj7 Am7b5 D7b9 Gm7 C7"
INTRO = "Am7,D7b9 Gm7,C7 Am7,D7b9 Gm7,C7"
TAG = "Am7,D7b9 Gm7,C7 Am7,D7b9 Gm7,C7 Gbmaj7 Fmaj9"

INTRO_MEL = "r:1 E6:1.5 C6:.5 A5:.5 F#5:.5 | G5:1 r:.5 D6:1 Bb5:.5 A5:.5 G5:.5 | r:1 E6:1.5 C6:.5 Eb6:.5 C6:.5 | D6:1 Bb5:.5 E5:1 r:.5 G5:.5 A5:.5"
# one rhythm (long, short, rest, short, long) that sinks a step at a time, then climbs out
A_HEAD = """
C6:1.5 A5:.5 r:.5 G5:.5 A5:1 | Bb5:1.5 G5:.5 r:.5 E5:.5 G5:1 | F5:.5 A5:.5 r:.5 C6:1.5 A5:1 | Bb5:.5 G5:1 Eb5:.5 r:1 F5:.5 G5:.5 |
A5:1.5 F5:.5 r:.5 D5:.5 F5:1 | Ab5:1.5 F5:.5 r:.5 Db5:.5 F5:1 """
A1_MEL = A_HEAD + "| E5:.5 G5:.5 C6:1 r:.5 A5:.5 F#5:.5 Eb5:.5 | D5:1 F5:.5 E5:1 r:.5 G5:.5 A5:.5"
A2_MEL = A_HEAD + "| D5:.5 F5:.5 Bb5:1 r:.5 A5:.5 G5:.5 E5:.5 | F5:1.5 r:1.5 C5:.5 Eb5:.5"
A3_MEL = A_HEAD + "| D5:.5 F5:.5 Bb5:1 r:.5 A5:.5 G5:.5 E5:.5 | F5:2 r:2"
AT_MEL = A_HEAD + "| D5:.5 F5:.5 Bb5:1 r:.5 A5:.5 G5:.5 E5:.5 | F5:1.5 r:2.5"
B_MEL = """
F5:3 Ab5:1 | C6:1.5 Bb5:1 G5:.5 F5:1 | G5:3 Eb5:1 | C6:1.5 Ab5:1 F5:.5 Eb5:1 |
Eb5:.5 G5:.5 A5:.5 C6:2.5 | Bb5:.5 A5:.5 F#5:.5 Eb5:1.5 D5:1 | Bb5:3 A5:.5 G5:.5 | E5:.5 G5:.5 Bb5:.5 D6:1.5 G5:.5 A5:.5"""
TAG_MEL = """
E5:.5 G5:.5 C6:1 r:.5 A5:.5 F#5:.5 Eb5:.5 | D5:.5 F5:.5 Bb5:1 r:.5 A5:.5 G5:.5 E5:.5 |
E5:.5 G5:.5 C6:1 r:.5 A5:.5 F#5:.5 Eb5:.5 | D5:1 F5:1 A5:1 G5:1 | F5:4 | r:4"""

PIANO_SOLO = """
r:1 C6:.5 A5:.5 G5:.5 A5:.5 r:1 | r:.5 Bb5:.5 G5:.5 E5:.5 C#5:.5 E5:.5 G5:.5 Bb5:.5 | A5:1 F5:.5 D5:.5 r:.5 F5:.5 A5:.5 C6:.5 |
Eb6:.5 D6:.5 C6:.5 G5:.5 A5:.5 C6:.5 Eb6:.5 Gb6:.5 | F6:1 D6:.5 Bb5:.5 r:.5 A5:.5 Bb5:.5 D6:.5 |
Db6:.5 F6:.5 r:.5 Db6:.5 Bb5:.5 G5:.5 F5:.5 Eb5:.5 | E5:.5 G5:.5 C6:.5 E6:.5 Eb6:.5 C6:.5 A5:.5 F#5:.5 | G5:.5 Bb5:.5 D6:.5 F6:.5 E6:1 r:1 |
C6:1/3 D6:1/3 C6:1/3 A5:.5 F5:.5 r:.5 G#5:.5 A5:.5 C6:.5 | D6:.5 Bb5:.5 G5:.5 E5:.5 F5:.5 E5:.5 C#5:.5 Bb4:.5 | A4:.5 D5:.5 F5:.5 A5:.5 C6:1.5 r:.5 |
r:.5 G5:.5 Bb5:.5 D6:.5 C6:.5 A5:.5 F#5:.5 Eb5:.5 | D5:.5 F5:.5 A5:.5 C6:.5 D6:1 F6:1 | Ab6:.5 F6:.5 Db6:.5 Bb5:.5 C6:.5 Bb5:.5 G5:.5 Eb5:.5 |
D5:.5 F5:.5 Bb5:.5 D6:.5 Db6:.5 Bb5:.5 G5:.5 E5:.5 | F5:.5 A5:.5 C6:.5 D6:.5 F6:1 r:1"""
VIBES_SOLO_B = """
r:1 F5:.5 Ab5:.5 C6:1.5 Bb5:.5 | G5:.5 Bb5:.5 Db6:.5 F6:.5 Eb6:1 r:1 | r:.5 Eb5:.5 G5:.5 Bb5:.5 C6:1 Eb6:1 | F6:.5 Eb6:.5 C6:.5 Ab5:.5 F5:1 r:1 |
r:.5 G5:.5 A5:.5 C6:.5 Eb6:.5 D6:.5 C6:.5 A5:.5 | F#5:.5 A5:.5 C6:.5 Eb6:.5 D6:1 r:1 | Bb5:1/3 C6:1/3 D6:1/3 F6:1 D6:.5 Bb5:.5 G5:1 |
r:.5 E5:.5 G5:.5 Bb5:.5 D6:.5 Db6:.5 Bb5:.5 G5:.5"""
VIBES_SOLO_A = """
A5:1 C6:.5 A5:.5 r:.5 F6:.5 E6:.5 C6:.5 | Bb5:.5 D6:.5 r:.5 G5:.5 A5:.5 Bb5:.5 C#6:.5 E6:.5 | F6:1.5 E6:.5 D6:.5 C6:.5 A5:1 |
r:.5 Eb5:.5 G5:.5 Bb5:.5 A5:.5 C6:.5 Eb6:.5 C6:.5 | D6:1 r:.5 F5:.5 A5:.5 D6:.5 C6:1 | Db6:1 r:.5 F5:.5 G5:.5 Db6:.5 Bb5:1 |
D6:.5 Bb5:.5 G5:.5 D5:.5 E5:.5 G5:.5 Bb5:.5 D6:.5 | C6:1 A5:.5 F5:.5 r:2"""
GUITAR_SOLO = """
r:.5 C4:.5 F4:.5 A4:.5 C5:.5 D5:.5 C5:1 | Bb4:.5 D5:.5 C5:.5 Bb4:.5 A4:.5 G4:.5 E4:.5 C#4:.5 | D4:.5 F4:.5 A4:1 r:.5 C5:.5 A4:1 |
G4:.5 Bb4:.5 Eb5:.5 D5:.5 C5:.5 A4:.5 F4:.5 Eb4:.5 | D4:.5 F4:.5 Bb4:1 r:.5 D5:.5 F5:1 | Db5:.5 F5:.5 Db5:.5 Bb4:.5 G4:1 r:1 |
E4:.5 G4:.5 C5:.5 E5:.5 Eb5:.5 C5:.5 A4:.5 F#4:.5 | G4:.5 Bb4:.5 D5:.5 Bb4:.5 C5:1 r:1"""
SHOUT = """
r:.5 A5:.5 C6:1 r:.5 D6:.5 C6:1 | r:.5 Bb5:.5 D6:1 r:.5 C#6:.5 Bb5:1 | r:.5 A5:.5 C6:.5 D6:.5 F6:1.5 r:.5 | Eb6:1 D6:.5 C6:1 r:1.5"""

# (name, chords, melody, who plays it, bass, drums)
SECTIONS = [
    ("intro", INTRO, INTRO_MEL, "solo_piano", "two", "intro"),
    ("A1", A1, A1_MEL, "locked", "two", "brush"),
    ("A2", A2, A2_MEL, "locked", "two", "brush"),
    ("B", B, B_MEL, "vibes_tune", "walk", "brush"),
    ("A3", A3, A3_MEL, "locked", "walk", "brush"),
    ("piano solo", A1 + " " + A2, PIANO_SOLO, "solo_piano", "walk", "ride"),
    ("vibes solo B", B, VIBES_SOLO_B, "solo_vibes", "walk", "ride"),
    ("vibes solo A", A3, VIBES_SOLO_A, "solo_vibes", "walk", "ride"),
    ("guitar solo", A1, GUITAR_SOLO, "solo_guitar", "walk", "soft"),
    ("shout", "Fmaj7 Em7b5,A7b9 Dm7 Cm7,F7", SHOUT, "locked", "walk", "ride"),
    ("drum break", "Bbmaj7 Bbm7,Eb7 Gm7,C7 F6,F7b9", None, None, None, "break"),
    ("last B", B, B_MEL, "vibes_tune", "walk", "ride"),
    ("last A", A3, AT_MEL, "locked", "walk", "ride"),
    ("tag", TAG, TAG_MEL, "locked", "tag", "tag"),
]

L = {}               # layer -> [(beat, length, midi, velocity)]


def add(layer, beat, length, key, vel, late=0.0):
    vel = float(np.clip(vel + rng.normal(0, 0.02), 0.05, 1))
    L.setdefault(layer, []).append((max(0.0, beat + late + rng.normal(0, 0.007)), length, int(key), vel))


def swing(beat, ratio=0.63):
    """Moves the 'and' of a beat late. Triplets stay where they are."""
    whole = np.floor(beat + 1e-6)
    return whole + ratio if abs(beat - whole - 0.5) < 0.01 else beat


# ---- melody and solos ---------------------------------------------------------------------------

def chord_at(bars, beat):
    """The chord sounding at a beat; an 'and' just before a change already belongs to the next chord."""
    beat = min(beat + (0.5 if abs(beat % 1 - 0.5) < 0.01 else 0), len(bars) * 4 - 0.01)
    return next((r, k) for at, ln, r, k in bars[int(beat // 4)] if at <= beat % 4 < at + ln)


def locked(key, root, kind):
    """A close four-note chord hanging under a melody note. A note outside the chord replaces the nearest chord tone."""
    tones = [(root + t) % 12 for t in KINDS[kind][0]]
    if key % 12 not in tones:
        tones.remove(min(tones, key=lambda t: min((key - t) % 12, (t - key) % 12) + 0.1 * ((t - key) % 12 < 6)))
    under = sorted(key - (key - t) % 12 for t in tones if t != key % 12)
    return [key] + under[::-1][:3]


def phrase(notes, base):
    """Velocities for a line: higher notes louder, tops of the line accented, passing notes ghosted a little."""
    out = []
    for i, (t, ln, k) in enumerate(notes):
        before, after = (notes[i - 1][2] if i else k - 1), (notes[i + 1][2] if i + 1 < len(notes) else k - 1)
        v = base + 0.006 * (k - 76)
        v += 0.07 if before < k > after else -0.05 if before > k < after else 0
        v += 0.05 if ln >= 1 else 0
        out.append((t, ln, k, v))
    return out


def play_melody(at, bars, text, who, soft=0.0):
    notes = [(i * 4 + t, ln, k) for i, bar in enumerate(line(text)) for t, ln, k in bar]
    assert max(t for t, *_ in notes) < len(bars) * 4
    for t, ln, k, v in phrase(notes, 0.74 - soft):
        on, end = swing(t), swing(t + ln)
        gate = 0.93 if ln < 1 else 0.96
        # a short note before a rest or a leap is clipped, as a horn player would
        length = max(0.2, (end - on) * gate)
        if who == "solo_piano":
            add("solo_piano", at + on, length, k, v, late=0.02)
        elif who in ("solo_vibes", "vibes_tune"):
            add(who, at + on, length + 0.12, k, v, late=0.025)
        elif who == "solo_guitar":
            add("solo_guitar", at + on, length, k, v, late=0.025)
        else:
            root, kind = chord_at(bars, t)
            top, *inner = locked(k, root, kind)
            add("locked", at + on, length, top, v, late=0.01)
            for x in inner:
                add("locked", at + on, length, x, v - 0.17, late=0.01)
            add("locked", at + on, length, k - 12, v - 0.06, late=0.01)
            add("locked_vibes", at + on, length + 0.05, k, v, late=0.012)
            add("locked_guitar", at + on, length, k - 12, v, late=0.012)


# ---- comping ------------------------------------------------------------------------------------

def voicing(root, kind, prev, lo=51, hi=69):
    """The rootless voicing (any inversion) that moves least from the previous one."""
    pcs = [(root + t) % 12 for t in KINDS[kind][2]]
    options = []
    for bottom in range(lo, lo + 12):
        if bottom % 12 not in pcs:
            continue
        v = sorted(bottom + (p - bottom) % 12 for p in pcs)
        if v[-1] <= hi and v[1] - v[0] > 1 and v[-1] - v[-2] > 1:      # no semitone at the edges
            options.append(v)
    assert options, (root, kind)
    return min(options, key=lambda v: sum(abs(a - b) for a, b in zip(v, prev)) if prev else abs(np.mean(v) - 59))


COMPS = [[(0, .45), (1.5, 1.1)], [(1.5, .4), (3.5, .9)], [(.5, .4), (2.5, 1.0)], [(1, .35), (2.5, .4)], [(0, 1.3), (2.5, .4)],
         [(1.5, .4), (3, .35)], [(2.5, .9)], [(0.5, 1.2), (3.5, .8)]]
_last = {"v": None, "comp": -1, "tied": False}


def clear(voices, start, length, tune):
    """Leaves out a note a semitone (or a flat ninth) under a melody note that sounds with it."""
    over = [k for t, ln, k in tune if min(t + ln, start + length) - max(t, start) > 0.15]
    return [x for x in voices if not any((k - x) % 12 == 1 for k in over)]


def comp(at, bars, vel=0.5, busy=1.0, tune=()):
    for i in range(len(bars)):
        k = _last["comp"]
        while k == _last["comp"]:
            k = int(rng.integers(len(COMPS)))
        _last["comp"] = k
        hits = [h for h in COMPS[k] if not (_last["tied"] and h[0] < 1)]
        if busy < 1 and len(hits) > 1 and rng.random() > busy:
            hits = hits[-1:]
        _last["tied"] = False
        for t, ln in hits:
            if i * 4 + t >= len(bars) * 4 - 0.6:
                continue                       # the next section may start with something else
            _last["tied"] |= t == 3.5
            v = _last["v"] = voicing(*chord_at(bars, i * 4 + t), _last["v"])
            on = swing(t, 0.64)
            for j, x in enumerate(clear(v, i * 4 + t, ln, tune)):
                add("comp", at + i * 4 + on + 0.004 * j, ln, x, vel + (0.05 if j == 3 else 0) + (0.05 if ln < 0.5 else 0))


def strum(at, bars, vel=0.45):
    """Four soft guitar chords to the bar, three notes each, cut short."""
    prev = None
    for i, bar in enumerate(bars):
        for q in range(4):
            root, kind = chord_at(bars, i * 4 + q)
            prev = voicing(root, kind, prev, 50, 67)
            for j, x in enumerate(prev[:3]):
                add("strum", at + i * 4 + q + 0.012 * j, 0.5, x, vel + (0.08 if q % 2 else 0))


# ---- bass ---------------------------------------------------------------------------------------

def walk(bars, after, start=None):
    """Quarter notes over the chart: the cheapest path by a few rules (roots on changes, steps, approach notes)."""
    beats = []
    for bar in bars:
        for at, ln, root, kind in bar:
            beats += [(j, int(ln), root, kind) for j in range(int(ln))]
    keys = np.arange(28, 53)
    gap = np.abs(keys[:, None] - keys[None])
    step = np.array([0.9, 0, 0, .25, .3, .35, 1.6, .5, 1.6, 1.8, 2, 2.5, .6] + [4] * 12)[gap]
    rock = 0.9 * np.eye(len(keys))[:, None, :]                         # going straight back to the note before last
    chain = beats + [(0, 4, after[0], after[1])]
    cost, back = None, []                                              # cost[a, b]: the best line ending on a, then b
    for n, (j, ln, root, kind) in enumerate(chain):
        rel = (keys - root) % 12
        tone, scale = np.isin(rel, BASS_TONES[kind]), np.isin(rel, KINDS[kind][1])
        here = 0.005 * (keys - 40) ** 2 + rng.uniform(0, 0.6, len(keys))
        if j == 0:
            here = here + np.where(rel == 0, 0, np.where(tone, 1.3 if ln == 4 else 2.2, 9))
        elif j == ln - 1:                                              # an approach: it only has to lead somewhere
            here = here + np.where(tone, 0.35, np.where(scale, 0.3, 0.5))
        else:
            here = here + np.where(tone, 0, np.where(scale, 0.35, 9))
        if cost is None:
            cost = np.tile(here + (0 if start is None else step[start - 28]), (len(keys), 1))
            continue
        move = step + here
        if j == 0:                                                     # a note outside the chord has to resolve by step
            loose = ~np.isin((keys - chain[n - 1][2]) % 12, BASS_TONES[chain[n - 1][3]])
            move = move + np.where(loose[:, None] & (gap > 2), 5, 0)
        total = cost[:, :, None] + (rock if n > 1 else 0) + move[None]
        back.append(total.argmin(0))
        cost = total.min(0)
    a, b = np.unravel_index(cost.argmin(), cost.shape)
    path = [int(b), int(a)]
    for table in back[:0:-1]:
        path.append(int(table[path[-1], path[-2]]))
    return [int(keys[k]) for k in path[::-1]][:-1]


def low(pc, near=36):
    """The octave of a pitch class nearest to a key, inside the bass's range."""
    return min((k for k in range(28, 50) if k % 12 == pc % 12), key=lambda k: abs(k - near))


_bass = {"last": None}


def bass(at, bars, after, style):
    if style == "walk":
        for q, k in enumerate(walk(bars, after, _bass["last"])):
            add("bass", at + q, 0.92, k, 0.78 + (0.05 if q % 2 else 0), late=-0.008)
            if rng.random() < 0.09:
                add("bass", at + q + 0.66, 0.2, k, 0.5)
            _bass["last"] = k
        return
    for i, bar in enumerate(bars):                     # two to the bar
        for at_, ln, root, kind in bar:
            r = low(root, 35 if root != 4 else 30)
            fifth = 6 if kind == "m7b5" else 7
            add("bass", at + i * 4 + at_, 1.75, r, 0.8, late=-0.005)
            if ln == 4:
                add("bass", at + i * 4 + 2, 1.5 if i % 2 else 1.8, r + fifth if r + fifth <= 43 else r + fifth - 12, 0.74, late=-0.005)
        nxt = low((bars[i + 1][0] if i + 1 < len(bars) else (0, 0) + after)[2])
        if i % 2:                                      # a pickup into the next bar
            add("bass", at + i * 4 + 3 + 0.64, 0.3, nxt + (1 if rng.random() < 0.5 else -1), 0.6)
        _bass["last"] = nxt


# ---- drums --------------------------------------------------------------------------------------
# Each piece of the kit is its own layer, so it can be placed in the mix by itself.

KEYS = {"kick": 36, "rim": 37, "snare": 38, "tap": 38, "slap": 39, "hat": 44, "ride": 51, "bell": 53, "crash": 49, "tom1": 50, "tom2": 47, "tom3": 43}
SWIRL = []           # (beat, length, level): the brush circling on the snare head, synthesized


def hit(piece, beat, vel, late=0.0):
    add(piece, beat, 0.4 if piece not in ("ride", "crash", "bell") else 2.5, KEYS[piece], vel, late)


def ride(at, vel, vary=True):
    for q in range(4):
        hit("ride", at + q, vel + (0.1 if q % 2 else 0))
    skips = [1, 3]
    if vary and rng.random() < 0.3:
        skips = [[1], [3], [0, 1, 3]][int(rng.integers(3))]
    for q in skips:
        hit("ride", at + q + 0.66, vel - 0.12)


def drums(at, nb, style):
    for i in range(nb):
        b = at + 4 * i
        last = i % 8 == 7
        if style in ("intro", "brush", "soft") and not (style == "intro" and i < 1):
            for q in (0, 2):
                SWIRL.append((b + q, 1.7, 0.8))
            for q in (1, 3):
                SWIRL.append((b + q, 0.8, 1.0))
        if style in ("brush", "soft") or (style == "intro" and i >= 2):
            for q in range(4):
                hit("tap", b + q, 0.5 + (0.2 if q % 2 else 0))
            for q in (1, 3):
                hit("tap", b + q + 0.65, 0.42)
                hit("hat", b + q, 0.7)
            for q in (0, 2):
                hit("kick", b + q, 0.3)
            if last or (style == "intro" and i == 3):
                for k, v in ((2 + 2 / 3, 0.5), (3 + 1 / 3, 0.6), (3 + 2 / 3, 0.75)):
                    hit("slap", b + k, v)
        if style == "ride":
            ride(b, 0.62)
            for q in (1, 3):
                hit("hat", b + q, 0.8)
            for q in range(4):
                hit("kick", b + q, 0.22)
            if rng.random() < 0.6:                     # the left hand answers now and then
                hit("snare", b + [0.65, 1.65, 2.65, 3.65][int(rng.integers(4))], rng.uniform(0.25, 0.42))
            if rng.random() < 0.18:
                hit("kick", b + [1.65, 3.65][int(rng.integers(2))], 0.6)
            if last:
                for k, piece, v in ((2 + 2 / 3, "snare", 0.4), (3, "snare", 0.5), (3 + 1 / 3, "tom1", 0.55), (3 + 2 / 3, "tom2", 0.6)):
                    hit(piece, b + k, v)
    if style == "ride":
        hit("crash", at, 0.5)
        hit("kick", at, 0.55)
    if style == "break":                               # the tune's own rhythm first, then triplets around the toms
        for q in range(0, nb * 4):
            if q % 2:
                hit("hat", at + q, 0.9)
        hit("crash", at, 0.6)
        T = 1 / 3
        solo = [(0, "kick", .8), (0, "snare", .7), (1.65, "snare", .75), (2.65, "tom1", .7), (3, "tom2", .8),
                (4, "snare", .7), (5.65, "snare", .75), (6.65, "tom2", .7), (7, "tom3", .85), (7 + 2 * T, "kick", .7),
                (8, "snare", .8), (8 + T, "snare", .35), (8 + 2 * T, "snare", .4), (9, "tom1", .75), (9 + T, "tom1", .45), (9 + 2 * T, "tom1", .5),
                (10, "tom2", .75), (10 + T, "tom2", .45), (10 + 2 * T, "tom2", .5), (11, "tom3", .85), (11 + T, "tom3", .5), (11 + 2 * T, "kick", .8),
                (12, "snare", .85), (12.65, "snare", .6), (13, "tom3", .7), (13.65, "kick", .75)]
        solo += [(14 + j * T, "snare", .35 + .08 * j) for j in range(6)]
        for t, piece, v in solo:
            hit(piece, at + t, v)
    if style == "tag":
        for i in range(3):
            ride(at + 4 * i, 0.55 - 0.05 * i, vary=False)
            for q in (1, 3):
                hit("hat", at + 4 * i + q, 0.7)
            for q in range(4):
                hit("kick", at + 4 * i + q, 0.2)
        for q in range(4):
            hit("ride", at + 12 + q, 0.45)
        for t, v in ((16, 0.5), (20, 0.45)):
            hit("crash", at + t, v)
            hit("kick", at + t, 0.5)


# ---- putting the band together --------------------------------------------------------------------

at = 0
starts = {}
charts = [chart(s[1]) for s in SECTIONS]
for n, (name, _, melody, who, low_style, kit) in enumerate(SECTIONS):
    bars = charts[n]
    starts[name] = at
    after = (charts[n + 1] if n + 1 < len(charts) else bars)[0][0][2:]
    if melody:
        assert len(line(melody)) == len(bars), name
        play_melody(at, bars, melody, who, soft=0.08 if name == "intro" else 0.05 if name in ("A1", "tag") else 0)
    tune = [(i * 4 + t, ln, k) for i, bar in enumerate(line(melody)) for t, ln, k in bar] if melody else []
    if who == "solo_piano":
        comp(at, bars, 0.46, busy=0.6, tune=tune)
    elif who == "vibes_tune":
        comp(at, bars, 0.5, tune=tune)
        strum(at, bars)
    elif who == "solo_vibes":
        comp(at, bars, 0.5, busy=0.8, tune=tune)
    elif who == "solo_guitar":
        comp(at, bars, 0.42, busy=0.4, tune=tune)
    if low_style == "tag":
        bass(at, bars[:3], bars[3][0][2:], "walk")
        for q, k in enumerate((31, 38, 36, 28)):       # G D C E, slowing down
            add("bass", at + 12 + q, 0.95, k, 0.75)
        add("bass", at + 16, 3.8, 30, 0.8)
        add("bass", at + 20, 6, 29, 0.8)
    elif low_style:
        bass(at, bars, after, low_style)
    elif name == "drum break":
        add("bass", at, 0.6, 34, 0.9)                  # one last note, and the band stops
        for x in voicing(10, "maj7", None):
            add("comp", at, 0.4, x, 0.65)
    drums(at, len(bars), kit)
    at += len(bars) * 4

END = starts["tag"] + 20                               # the last chord: rolled upward, vibraphone on top
for j, k in enumerate((41, 48, 52, 57, 64, 67, 72, 76)):
    add("solo_piano", END + 0.1 * j, 7, k, 0.52 + 0.015 * j)
for j, k in enumerate((79, 84, 88, 91)):
    add("solo_vibes", END + 1 + 0.34 * j, 6, k, 0.6 - 0.03 * j)
add("solo_piano", END + 3.4, 4, 100, 0.4)

slow = starts["tag"] + 11
stage = scores.Stage(at, [(0, BPM), (slow, BPM), (slow + 5, 100), (slow + 9, 84), (at + 8, 84)],
                     hall=dict(seconds=0.95, size=(9.0, 13.0, 4.0), bright=0.8, predelay=0.008), wet=0.42, seed=7)
frames = int(stage.total * SR)
print(f"{at // 4} bars", file=sys.stderr)


# ---- sound ----------------------------------------------------------------------------------------

def level(x):
    """RMS in dB over the moments when the layer is playing."""
    m = (x ** 2).mean(1)
    m = m[: len(m) // 2205 * 2205].reshape(-1, 2205).mean(1)
    return 10 * np.log10(m[m > m.max() * 1e-3].mean() + 1e-12)


def gm(layer, program=0, kit=None):
    return E.play(sorted(stage.seconds(L[layer])), program, frames, kit)


def recorded(name, layer, **kw):
    return S.play(name, stage.seconds(L[layer]), stage.total, rng=np.random.default_rng(len(L[layer])), **kw)


def cymbal():
    """The ride with its stick attack held down: at a level where the wash is heard, the bare sample's ping stabs."""
    x = P.shelf(gm("ride", kit=32), 6000, -3)
    return x * P.limit_gain(x, level(x) + 10)[:, None]


def upright():
    """The SoundFont's upright for the body, and the pluck of a recorded bass on top."""
    body, finger = gm("bass", 32), P.hp(recorded("bass_pizz", "bass", vibe=0.0), 350)
    return P.peak(body * 10 ** (-level(body) / 20), 900, 3, 0.8) + finger * 10 ** ((-15 - level(finger)) / 20)


def swirl():
    """The brush on the head: soft filtered noise that swells and fades with each stroke."""
    x = np.zeros(frames)
    for b, ln, v in SWIRL:
        i, j = int(stage.at(b - 0.12) * SR), int(stage.at(b + ln) * SR)
        x[i:j] += np.sin(np.pi * np.linspace(0, 1, j - i) ** 0.6) ** 1.5 * v
    y = E.band(np.random.default_rng(5).standard_normal(frames), 1200, 6500) * x
    return np.stack([y, np.roll(y, 23)], 1)


# layer: (stem, level in dB, pan, distance, sound)
BAND = {
    "locked": ("piano", -20.5, -0.12, 0.2, lambda: recorded("piano", "locked", vibe=0.4)),
    "solo_piano": ("piano", -20.0, -0.12, 0.2, lambda: recorded("piano", "solo_piano", vibe=0.4)),
    "comp": ("piano", -24.5, -0.16, 0.25, lambda: recorded("piano", "comp", vibe=0.4)),
    "locked_vibes": ("vibes", -25.0, 0.3, 0.3, lambda: gm("locked_vibes", 11)),
    "vibes_tune": ("vibes", -21.0, 0.25, 0.3, lambda: gm("vibes_tune", 11)),
    "solo_vibes": ("vibes", -21.0, 0.25, 0.3, lambda: gm("solo_vibes", 11)),
    "locked_guitar": ("guitar", -27.0, -0.4, 0.2, lambda: P.lp(gm("locked_guitar", 26), 3800)),
    "solo_guitar": ("guitar", -20.5, -0.3, 0.2, lambda: P.lp(gm("solo_guitar", 26), 4200)),
    "strum": ("guitar", -29.0, -0.45, 0.2, lambda: P.lp(P.hp(gm("strum", 26), 160), 3000)),
    "bass": ("bass", -21.0, 0.05, 0.08, upright),
    "swirl": ("drums", -37.0, 0.1, 0.1, swirl),
}
for layer, kit, db, pan, depth in (("kick", 32, -30, 0, 0.15), ("tap", 40, -31, 0.1, 0.2), ("slap", 40, -27, 0.1, 0.25), ("snare", 32, -25.5, 0.1, 0.25),
                                   ("hat", 32, -35, 0.3, 0.2), ("ride", 32, -30, -0.35, 0.25), ("crash", 32, -32, 0.35, 0.35),
                                   ("tom1", 32, -23, 0.25, 0.25), ("tom2", 32, -22, -0.05, 0.25), ("tom3", 32, -21, -0.35, 0.25)):
    BAND[layer] = ("drums", db, pan, depth, lambda layer=layer, kit=kit: gm(layer, kit=kit))


def seat(layer):
    """Renders one layer and puts it in the room, as a stem of its own for now (so layers can run side by side)."""
    _, db, pan, depth, sound = BAND[layer]
    x = sound()
    stage.put(layer, x * 10 ** ((db - level(x)) / 20), pan, depth, centre=layer in ("locked", "solo_piano", "comp", "bass"))


BAND["ride"] = BAND["ride"][:4] + (cymbal,)
gm("kick", kit=32)                                     # loads the SoundFont once, before the threads need it
S.index()
with ThreadPoolExecutor(4) as pool:
    list(pool.map(seat, BAND))
for bank in (stage.dry, stage.send):                   # then the layers are added up into five stems
    for layer in BAND:
        x = bank.pop(layer)
        bank[BAND[layer][0]] = bank.get(BAND[layer][0], 0) + x

mix, stems = stage.finish(TARGET, warm=0.5, air=2.0, squeeze=1.35)
stop = int((float(stage.at(at)) - stage.PRE + 0.25 + 3.5) * SR)
fade = np.ones(stop)
fade[-int(3.0 * SR):] = np.linspace(1, 0, int(3.0 * SR)) ** 1.6
mix = mix[:stop] * fade[:, None]
print(f"{stop / SR:.1f} s, {P.lufs(mix):.1f} LUFS, true peak {P.true_peak(mix):.1f} dB", file=sys.stderr)
sf.write(sys.argv[1], mix.astype(np.float32), SR, subtype="PCM_16")
if len(sys.argv) > 2:
    os.makedirs(sys.argv[2], exist_ok=True)
    for name, x in stems.items():
        sf.write(os.path.join(sys.argv[2], name + ".wav"), (x[:stop] * fade[:, None]).astype(np.float32), SR, subtype="PCM_16")
