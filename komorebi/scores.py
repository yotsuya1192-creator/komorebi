"""Game scores on the recorded orchestra: two moving pieces, two horror loops and a set of stingers.

    python -m komorebi scores -o scores            everything (Ogg)
    python -m komorebi scores chase -o scores      one of them

Loops repeat without a seam: whatever rings past the end is folded back onto the start. Each loop also comes as stems of
the same length that add up to the full mix, so a game can start them together and fade layers in as things get worse.
"""
import itertools
import os

import numpy as np

from . import dread as D
from . import engine, samples as S, space as P
from .samples import SR

_N = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9,
      "A#": 10, "Bb": 10, "B": 11}
_Q = {"": (0, 4, 7), "m": (0, 3, 7), "add9": (0, 4, 7, 2), "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9), "m7": (0, 3, 7, 10),
      "7": (0, 4, 7, 10), "sus4": (0, 5, 7), "7sus4": (0, 5, 7, 10), "maj7": (0, 4, 7, 11), "madd9": (0, 3, 7, 2)}


def midi(name):
    pc = name[:2] if name[1] in "#b" else name[:1]
    return _N[pc] + 12 * (int(name[len(pc):]) + 1)


def chord(sym):
    """'Gm6/D' -> (bass pitch class, [chord pitch classes])."""
    top, _, low = sym.partition("/")
    root = top[:2] if top[1:2] in ("#", "b") else top[:1]
    pcs = [(_N[root] + i) % 12 for i in _Q[top[len(root):]]]
    return (_N[low] if low else pcs[0]), pcs


def tune(text, start=0.0, bar=4.0, vel=0.8, up=0):
    """'F#5:2 E5:.5 r:1.5 | ...' -> [(beat, length, midi, velocity)]; every bar must add up. '!' after a length accents."""
    out, t = [], start
    for k, b in enumerate(text.strip().split("|")):
        t0 = t
        for tok in b.split():
            name, d = tok.split(":")
            v = vel + 0.12 * d.count("!")
            d = float(d.strip("!"))
            if name != "r":
                out.append((t, d, midi(name) + up, min(1.0, v)))
            t += d
        if abs(t - t0 - bar) > 1e-6:
            raise ValueError(f"bar {k + 1} has {t - t0} beats: {b}")
    return out


def parts(chords, ranges, bar=4.0, start=0.0, vel=1.0):
    """Four-part writing: one held note per part per chord, moving as little as possible, covering the chord, never
    crossing. ranges: [(low, high), ...] from the bottom up. chords: [symbol or (symbol, beats)]. Repeated notes tie."""
    lines, prev, t = [[] for _ in ranges], None, start
    for c in chords:
        sym, beats = c if isinstance(c, tuple) else (c, bar)
        _, pcs = chord(sym)
        best, score = None, 1e9
        for v in itertools.product(*[[m for m in range(lo, hi + 1) if m % 12 in pcs] for lo, hi in ranges]):
            gaps = [b - a for a, b in zip(v, v[1:])]
            if any(g < 1 for g in gaps):
                continue
            s = 7 * (len(set(pcs[:3])) - len({m % 12 for m in v} & set(pcs[:3]))) + sum(6 for a, g in zip(v, gaps) if g < 3)
            s += sum(abs(a - b) for a, b in zip(v, prev)) if prev else sum(abs(m - (lo + hi) / 2) for m, (lo, hi) in zip(v, ranges)) * 0.5
            if prev:
                for (a, b), (x, y) in itertools.combinations(list(zip(prev, v)), 2):
                    if a != b and (x - a) % 12 in (0, 7) and (y - b) % 12 == (x - a) % 12:
                        s += 5                                 # parallel fifths and octaves
            if s < score:
                best, score = v, s
        for line, m in zip(lines, best):
            if line and line[-1][2] == m and abs(line[-1][0] + line[-1][1] - t) < 1e-6:
                line[-1] = (line[-1][0], line[-1][1] + beats, m, vel)
            else:
                line.append((t, beats, m, vel))
        prev = best
        t += beats
    return lines


def low(chords, lo, bar=4.0, start=0.0, vel=1.0):
    """The bass line: each chord's bass note, in the octave from lo up."""
    out, t = [], start
    for c in chords:
        sym, beats = c if isinstance(c, tuple) else (c, bar)
        m = lo + (chord(sym)[0] - lo) % 12
        out.append((t, beats, m, vel))
        t += beats
    return out


def _soft_top(x):
    """Takes the edge and the recording hiss off a close solo string."""
    return P.shelf(x, 6500, -7)


class Stage:
    """Collects instruments in a hall. Times are beats, through a tempo map [(beat, bpm), ...]."""
    PRE, TAIL = 5.0, 9.0
    KEEP = False        # True keeps each instrument in .report, to check the balance (a lot of memory)

    def __init__(self, beats, tempo, loop=False, hall=None, wet=0.55, seed=1):
        self.rng = np.random.default_rng(seed)
        grid = np.arange(0, beats * 1.0 + 64, 1 / 32)
        bpm = np.interp(grid, *zip(*tempo)) if len(tempo) > 1 else np.full(len(grid), float(tempo[0][1]))
        self._grid, self._sec = grid, np.concatenate([[0], np.cumsum(60 / bpm[:-1] / 32)])
        self.spb0 = 60 / bpm[0]
        self.loop, self.wet = loop, wet
        self.frames = int(round(float(np.interp(beats, grid, self._sec)) * SR))
        self.total = self.PRE + self.frames / SR + self.TAIL
        self.ir = P.hall(**(hall or {}))
        self.dry, self.send, self.report = {}, {}, {}

    def at(self, beat):
        """Beat -> seconds in the working buffer (which starts PRE seconds before the music)."""
        b = np.asarray(beat, float)
        return self.PRE + np.where(b < 0, b * self.spb0, np.interp(b, self._grid, self._sec))

    def seconds(self, notes):
        return [(float(self.at(b)), float(self.at(b + ln) - self.at(b)), k, v) for b, ln, k, v in notes]

    def curve(self, points):
        return S.curve([(float(self.at(b)), v) for b, v in points], self.total)

    def put(self, stem, x, pan=0.0, depth=0.4, db=0.0, label=None, centre=False):
        n = int(self.total * SR)
        y = np.zeros((n, 2))
        y[: min(n, len(x))] = x[:n]
        y = P.pan(P.hp(y, 30), pan, centre=centre) * 10 ** (db / 20)
        for bank, g in ((self.dry, 1 - 0.5 * depth), (self.send, 0.3 + 0.8 * depth)):
            bank[stem] = bank.get(stem, 0) + y * g
        if label and self.KEEP:
            self.report[label] = self.report.get(label, 0) + y.astype(np.float32)

    def play(self, stem, name, notes, dyn=None, db=0.0, pan=None, depth=None, fx=None, **kw):
        """Notes in beats; dyn: [(beat, 0-1), ...]."""
        p, d = S.seat(name)
        x = S.play(name, self.seconds(notes), self.total, dyn=None if dyn is None else self.curve(dyn), rng=self.rng, **kw)
        x = fx(x) if fx else x
        self.put(stem, x, p if pan is None else pan, d if depth is None else depth, db, name, centre=True)

    def hit(self, stem, name, events, db=0.0, pan=0.0, depth=0.6):
        self.put(stem, S.hits(name, [(float(self.at(b)), *rest) for b, *rest in events], self.total), pan, depth, db, name)

    def finish(self, target=-16.0, **kw):
        """-> (mix, stems)."""
        pre = int(self.PRE * SR)
        done = {}
        for stem in self.dry:
            x = self.dry[stem] + P.convolve(self.send[stem], self.ir) * self.wet
            if self.loop:
                x = np.roll(P.fold(x, self.frames), -(pre % self.frames), axis=0)
            else:
                x = x[pre - int(0.25 * SR):]        # bows start a little before the beat
            done[stem] = x
        return P.master(sum(done.values()), target, loop=self.loop, stems=done, **kw)


# ---- 「また会う日まで」: a farewell, and the promise in it -------------------------------------------

UNTIL = dict(
    intro="D Gm6/D D A7sus4".split(),
    a="D A/C# Bm F#m/A G D/F# Em7 A".split(),
    b="Bm G D/F# A G F#m Em7".split() + [("A7sus4", 2), ("A7", 2)],
    c="G A/G F#m7 Bm Em7 D/F# G".split() + [("A7sus4", 3), ("A7", 1)],
    out="D Gm6/D D/F# Gm6 D Gm6/D D D".split(),
    intro_mel="r:4 | r:2 Bb4:1 G4:1 | A4:4 | r:1 D5:1 E5:1 G5:1",
    a_mel="""F#5:2! E5:.5 D5:.5 A4:1 | E5:2 D5:.5 C#5:.5 A4:1 | D5:1.5 C#5:.5 D5:1 F#5:1 | C#5:3 A4:1 |
             B4:1.5 D5:.5 G5:1.5! F#5:.5 | F#5:1 E5:.5 D5:.5 A4:2 | B4:1 D5:1 G5:1 F#5:1 | E5:3 A4:1""",
    a2_mel="""F#5:2! E5:.5 D5:.5 A4:1 | E5:2 D5:.5 C#5:.5 A4:1 | D5:1.5 C#5:.5 D5:1 F#5:1 | A5:3! F#5:1 |
             G5:1.5 F#5:.5 E5:1 D5:1 | F#5:1 E5:.5 D5:.5 A4:2 | B4:1 D5:1 G5:1 B5:1! | A5:2 E5:1 C#5:1""",
    b_mel="""D5:3 F#5:1 | G5:1.5 F#5:.5 E5:1 D5:1 | A5:2! F#5:2 | E5:3 A4:1 |
             B4:1 D5:1 G5:1 B5:1 | A5:2! F#5:1 C#5:1 | D5:1 E5:1 G5:1 B5:1 | A5:2 G5:2""",
    c_mel="""B5:2! A5:1 G5:1 | A5:1.5 G5:.5 E5:2 | A5:2! F#5:1 E5:1 | D5:1 F#5:1 B5:2! |
             B5:1.5 A5:.5 G5:1 B5:1 | A5:2 F#5:1 A5:1 | B5:1 D6:1 G6:2! | E6:2 D6:1 C#6:1""",
    c_horn="""D4:3 B3:1 | C#4:2 E4:2 | C#4:3 A3:1 | B3:2 D4:2 | E4:2 G4:2 | F#4:2 D4:2 | D4:2 B3:2 | A3:4""",
    b_cello="""B3:2 A3:1 F#3:1 | G3:2 B3:2 | A3:3 D4:1 | C#4:2 B3:1 A3:1 | G3:2 D4:2 | C#4:3 A3:1 | B3:2 G3:2 | D4:2 E4:2""",
    out_mel="""D6:4 | Bb4:2 G4:2 | F#5:2 E5:.5 D5:.5 A4:1 | E5:2 D5:2 | A4:4 | r:2 Bb4:1 G4:1 | A4:4 | r:4""",
)


def broken(chords, start, vel, lo=38, pattern=(0, 1, 2, 3, 4, 3, 2, 1), step=0.5, bar=4.0, top=69):
    """A rolling left hand: the bass, then the chord opened wide above it, all held by the pedal to the end of the bar."""
    out, t = [], start
    for c in chords:
        sym, beats = c if isinstance(c, tuple) else (c, bar)
        b, pcs = chord(sym)
        bass = lo + (b - lo) % 12
        fifth = next(m for m in range(bass + 5, bass + 13) if m % 12 in pcs and m % 12 != b)
        ladder = [bass, fifth] + [m for m in range(fifth + 3, top) if m % 12 in pcs]
        wide = [ladder[0], ladder[1]]
        for m in ladder[2:]:
            if m - wide[-1] >= 3:
                wide.append(m)
        for i in range(int(beats / step)):
            m = wide[min(pattern[i % len(pattern)], len(wide) - 1)]
            out.append((t + i * step, beats - i * step - 0.02, m, vel * (1.15 if i == 0 else 0.95 if i % 2 == 0 else 0.86)))
        t += beats
    return out


def until_we_meet():
    u = UNTIL
    I, A, A2, B, C, O, END = 0, 16, 48, 80, 112, 144, 176
    tempo = [(0, 60), (12, 62), (15.9, 54), (16, 65), (46, 65), (48, 62), (50, 67), (78, 67), (80, 66), (82, 69), (108, 70),
             (111.9, 56), (112, 70), (138, 71), (143.9, 50), (144, 60), (160, 58), (168, 48), (176, 40)]
    s = Stage(END, tempo, hall=dict(seconds=2.9), wet=0.5, seed=5)
    # piano
    s.play("mix", "piano", tune(u["intro_mel"], I, vel=0.5) + tune(u["a_mel"], A, vel=0.62) + tune(u["out_mel"], O, vel=0.52)[1:], db=6)
    s.play("mix", "piano", broken(u["intro"], I, 0.36) + broken(u["a"], A, 0.4) + broken(u["a"], A2, 0.42) + broken(u["b"], B, 0.46)
           + broken(u["c"], C, 0.62, lo=33, top=76, step=0.5) + broken(u["out"][:4], O, 0.38)
           + broken(u["out"][4:7], O + 16, 0.32) + [(O + 28, 8, 38, 0.34), (O + 28.4, 8, 57, 0.3), (O + 28.8, 8, 66, 0.3), (O + 29.3, 8, 74, 0.32)],
           db=4)
    # the violin that takes over the tune
    s.play("mix", "solo_violin", tune(u["a2_mel"], A2, vel=0.92),
           dyn=[(A2 - 1, .45), (A2 + 2, .6), (A2 + 8, .55), (A2 + 14, .75), (A2 + 20, .6), (A2 + 27, .82), (A2 + 32, .5)], legato=True, db=3, fx=_soft_top)
    s.play("mix", "solo_violin", [(O + 16, 4, 78, .9), (O + 20, 4, 79, .9), (O + 24, 8, 78, .9)],
           dyn=[(O + 15, .2), (O + 19, .42), (O + 23, .4), (O + 28, .3), (O + 32, .05)], legato=True, db=-2, fx=_soft_top)
    # strings
    whole = u["a"][4:] + u["a"] + u["b"] + u["c"] + u["out"]
    t0 = A + 16
    quiet = [(t0 - 1, .2), (t0 + 6, .42), (A2 - 1, .4), (A2 + 14, .5), (A2 + 26, .56), (B - 1, .42), (B + 10, .5), (B + 20, .56), (B + 28, .72),
             (C - .3, .84), (C + 8, .86), (C + 16, .82), (C + 26, .97), (C + 31, .8), (O + 1, .62), (O + 6, .38), (O + 16, .26), (O + 26, .24), (END, .04)]
    cel, vla, vn2 = parts(whole, [(50, 62), (57, 69), (62, 74)], start=t0)
    s.play("mix", "bass", low(whole, 28, start=t0), dyn=quiet, legato=True, db=-1)
    s.play("mix", "cellos", low(whole, 38, start=t0), dyn=quiet, legato=True, db=-3)
    s.play("mix", "cellos", [x for x in cel if x[0] < B or x[0] >= C], dyn=quiet, legato=True, db=-4)
    s.play("mix", "violas", vla, dyn=quiet, legato=True, db=0)
    s.play("mix", "violins", [x for x in vn2 if x[0] >= A2], dyn=quiet, legato=True, db=-4)
    s.play("mix", "cellos", tune(u["b_cello"], B, vel=0.9), dyn=[(B - 1, .5), (B + 12, .68), (B + 24, .8), (C, .85)], legato=True, db=1)
    lead = [(B - 1, .42), (B + 8, .6), (B + 16, .62), (B + 28, .85), (C, .95), (C + 14, .92), (C + 25, 1), (C + 31, .85), (O + 1, .7), (O + 4, .3)]
    s.play("mix", "violins", tune(u["b_mel"], B, vel=0.95) + tune(u["c_mel"], C, vel=0.95) + [(O, 4, 86, .9)], dyn=lead, legato=True, db=0)
    s.play("mix", "violins", tune(u["c_mel"], C, vel=0.9, up=-12) + [(O, 4, 74, .9)], dyn=lead, legato=True, db=-2.5, pan=0.3)
    s.play("mix", "flute", tune(u["c_mel"], C, vel=0.8), dyn=lead, legato=True, db=-4)
    s.play("mix", "oboe", tune("r:4 | r:4 | r:2 A4:1 B4:1 | C#5:4 | r:4 | r:4 | r:2 E5:2 | E5:3 r:1", A2, vel=.8),
           dyn=[(A2, .4), (A2 + 14, .55), (A2 + 32, .4)], legato=True, db=2)
    # brass and drums, only for the last climb
    s.play("mix", "horns", tune(u["c_horn"], C, vel=0.9) + low(u["b"][4:], 45, start=B + 16, vel=.7),
           dyn=[(B + 15, .15), (B + 28, .55), (C, .72), (C + 24, .82), (C + 31, .6), (O, .2)], legato=True, db=4)
    tb = parts(u["c"], [(45, 55), (52, 62)], start=C)
    for line in tb:
        s.play("mix", "trombones", line, dyn=[(C - 1, .35), (C + 4, .6), (C + 26, .72), (C + 31, .5), (O, .2)], legato=True, db=-2)
    s.play("mix", "tuba", low(u["c"], 29, start=C), dyn=[(C - 1, .4), (C + 26, .7), (C + 31, .5), (O, .2)], legato=True, db=-5)
    s.play("mix", "timpani_roll", [(B + 28, 4, 45, .9), (C + 28, 4, 45, .9)], dyn=[(B + 28, .1), (C - .1, .7), (C, .1), (C + 28, .3), (O - .1, .75), (O, 0)], db=0)
    s.play("mix", "timpani", [(C, 3, 43, .8), (C + 8, 3, 42, .65), (C + 16, 3, 40, .7), (C + 24, 3, 43, .8), (O, 4, 50, .75)], db=2)
    s.hit("mix", "cymbal", [(C, .6), (C + 16, .35), (O, .5)], db=-15, pan=.2)
    s.hit("mix", "cymbal", [(C, .5, dict(take=0, reverse=True)), (O, .4, dict(take=1, reverse=True))], db=-15, pan=.2)
    # harp
    harp = []
    for k, sym in enumerate(u["a"] + u["b"][:7]):
        pcs = chord(sym)[1]
        up = [m for m in range(62, 90) if m % 12 in pcs][:6]
        harp += [(A2 + 4 * k + 2 + i * .25, 2, m, .5) for i, m in enumerate(up)] if k % 2 else []
    harp += [(C - 1 + i / 12, 2, m, .5 + .03 * i) for i, m in enumerate([m for m in range(57, 88) if m % 12 in (9, 2, 4, 7)][:12])]
    harp += [(O + 28 + i * .5, 6, m, .42) for i, m in enumerate([50, 57, 62, 66, 69, 74, 78, 81])]
    s.play("mix", "harp", harp, db=1)
    return s


# ---- 「灯りの残る部屋」: a room with the light still on (loop) -----------------------------------------

def room_with_a_light():
    ch = "F C/E Dm7 Bb6 F/A Bb Gm7 C7sus4 F C/E Dm7 Bb6 Bbm6 F/C Gm7 C7".split()
    s = Stage(64, [(0, 72)], loop=True, hall=dict(seconds=2.2, bright=.9), wet=.42, seed=8)
    mel = tune("""C5:1.5 A4:.5 F5:2 | E5:1 D5:.5 C5:.5 G4:2 | A4:1.5 C5:.5 F5:1 E5:1 | D5:3 r:1 |
                  C5:1.5 A4:.5 F5:1 G5:1 | A5:1.5 G5:.5 F5:1 D5:1 | Bb4:1 D5:1 G5:1 F5:1 | F5:2 G4:2 |
                  C5:1.5 A4:.5 F5:2 | E5:1 D5:.5 C5:.5 G4:2 | A4:1.5 C5:.5 F5:1 A5:1 | G5:1 F5:1 D5:2 |
                  Db5:1.5 F5:.5 G5:1 F5:1 | A5:2 F5:1 C5:1 | D5:1 Bb4:1 G4:1 F4:1 | E4:3 r:1""", vel=.55)
    s.play("piano", "piano", mel, db=2)
    s.play("piano", "piano", broken(ch, 0, .36, lo=36, pattern=(0, 1, 2, 3, 2, 3, 1, 2)), db=1)
    breath = [(0, .34), (12, .42), (28, .5), (32, .36), (44, .48), (50, .56), (60, .38), (64, .34)]
    a, b, c = parts(ch, [(48, 60), (55, 67), (60, 72)])
    s.play("strings", "bass", low(ch, 29), dyn=breath, legato=True, db=2)
    for name, line, db in (("cellos", a, 3), ("violas", b, 3), ("violins", c, 1)):
        s.play("strings", name, line, dyn=breath, legato=True, db=db)
    s.play("tune", "clarinet", [x for x in mel if x[0] >= 32 and x[0] < 63.5], dyn=[(31, .4), (46, .58), (54, .62), (64, .35)], legato=True, db=8)
    s.play("tune", "glock", [(b, 2, k + 24, .3) for b, _, k, _ in mel if b >= 32 and b % 4 == 0 and k + 24 <= 105], db=-5)
    s.play("tune", "harp", [(4 * k + 2 + i * .5, 2, m, .4) for k, sym in enumerate(ch) if k % 2
                            for i, m in enumerate([m for m in range(64, 90) if m % 12 in chord(sym)[1]][:4])], db=0)
    return s


# ---- 「誰もいない廊下」: nobody in the corridor (loop) --------------------------------------------------

def _cluster(s, stem, name, keys, at, length, top, db, slide=0.0, **kw):
    """Players a semitone apart, each wandering off pitch on their own; slide: semitones they all creep by."""
    n = int(s.total * SR)
    a, b = float(s.at(at)), float(s.at(at + length))
    creep = np.interp(np.arange(n) / SR, [a, b], [0, slide])
    for k in keys:
        wander = D._slow(n, s.rng, .4, -.25, .25)
        s.play(stem, name, [(at, length, k, .95)], dyn=[(at, .05), (at + length * .7, top), (at + length, .05)], bend=creep + wander,
               db=db, pan=float(s.rng.uniform(-.8, .8)), release=1.2, **kw)


def empty_corridor():
    s = Stage(80, [(0, 66)], loop=True, hall=dict(seconds=3.8, size=(9.0, 60.0, 5.0), bright=.7, predelay=.03), wet=.75, seed=13)
    n = s.frames
    T = lambda b: float(s.at(b))
    # base: the building itself
    bed = D.drone(36, n / SR, s.rng, loop=True) + D.drone(24, n / SR, s.rng, loop=True, partials=(1, 2, 3.0)) * .5
    s.put("base", np.concatenate([np.zeros((int(s.PRE * SR), 2)), bed]), depth=.2, db=-4, label="drone")   # periodic: folds onto itself
    s.put("base", D.boom([(T(0), .5), (T(40), .4)], s.total, 60, 32, 2.2), depth=.7, db=-7, label="boom")
    s.hit("base", "metal", [(11, .5, dict(take=3, rate=.22)), (37.5, .35, dict(take=8, rate=.18)), (62, .5, dict(take=5, rate=.25))], db=-8, pan=-.5, depth=1)
    s.hit("base", "brick", [(24, .3, dict(rate=.4)), (70, .25, dict(rate=.35))], db=-13, pan=.6, depth=1)
    low_piano = [(0, 7, 24, .5), (0, 7, 36, .42), (20, 7, 25, .42), (20.05, 7, 36, .3), (40, 7, 24, .5), (40, 7, 36, .4), (60, 7, 30, .45), (60.03, 7, 31, .34)]
    s.play("base", "piano", low_piano, db=3, depth=.8)
    # unease: a music box that remembers a lullaby, almost
    box = tune("""G5:1 Eb5:1 C5:1 r:1 | D5:1 Eb5:1 B4:2 | C5:1 Eb5:1 G5:1 Ab5:1 | F#5:3 r:1 | r:4 |
                  G5:1 Eb5:1 C5:1 r:1 | D5:1 Eb5:1 Bb4:2 | Ab4:1 C5:1 Eb5:1 D5:1 | Db5:4 | r:4""", 4, vel=.55)
    box += [(b + 40, ln, k + (1 if i in (5, 11) else 0), v) for i, (b, ln, k, v) in enumerate(box) if i not in (2, 8, 15)]
    x = engine.play([(a, max(b, 1.5), k + 12, v) for a, b, k, v in s.seconds(box)], engine.GM["musicbox"], int(s.total * SR))
    s.put("unease", D.haunt(x / (np.abs(x).max() or 1), s.rng, depth=.45, low=420, high=3600, dropouts=.07), -.35, .8, -15, "musicbox")
    s.put("unease", D.whispers([(T(17), 6, 1, -.9), (T(35), 9, .8, .9), (T(58), 5, 1, .7), (T(71), 8, .9, -.8)], s.total, s.rng), depth=.45, db=0, label="whispers")
    s.put("unease", D.bowed_metal([(T(8), 4, 77, .7), (T(29), 5, 82, .6), (T(49), 4.5, 75, .8), (T(73), 4, 85, .5)], s.total, s.rng), depth=.8, db=-6, label="bowed_metal")
    _cluster(s, "unease", "violins", (84, 85, 86, 87), 26, 14, .42, -2, slide=.8)
    _cluster(s, "unease", "violins", (79, 80, 82), 64, 13, .45, -2, slide=-1)
    # danger: it has noticed you
    beats = [(b, 1 if b % 40 < 20 else .85) for b in np.arange(0, 80, 2)]
    s.put("danger", D.heartbeat([(T(b), v) for b, v in beats], s.total), depth=.1, db=-4, label="heartbeat")
    for at, ks in ((0, (36, 37)), (20, (36, 42)), (40, (37, 38)), (60, (36, 42, 43))):
        _cluster(s, "danger", "cellos_trem", ks, at, 19, .6, 3)
        s.play("danger", "bass_trem", [(at, 19, 28 + (ks[0] - 28) % 12, .9)], dyn=[(at, .1), (at + 13, .62), (at + 19, .1)], db=4, release=1)
    for at, ks in ((8, (70, 71, 76)), (30, (72, 73, 78)), (50, (71, 72, 77, 78)), (68, (74, 75, 80, 81))):
        _cluster(s, "danger", "violins_trem", ks, at, 11, .66, -3, slide=1.5)
    s.hit("danger", "gong_scrape", [(19.5, .7, dict(rate=.5, reverse=True)), (59.5, .8, dict(take=1, rate=.45, reverse=True))], db=-9, depth=.8)
    return s


# ---- 「追ってくる」: it's coming (loop) ----------------------------------------------------------------

def chase():
    BARS = 24
    s = Stage(BARS * 4, [(0, 152)], loop=True, hall=dict(seconds=1.7, bright=.9), wet=.38, seed=21)
    C2 = 36
    pat = [[0, 0, 1, 0, 0, 3, 0, 1, 0, 0, 6, 0, 5, 3, 1, 3], [0, 0, 1, 0, 0, 3, 0, 1, 0, 0, 7, 0, 6, 5, 3, 1]]
    acc = {0, 3, 6, 10, 12}
    roots = [0, 0, 0, 0, 1, 1, 0, 0] * 2 + [3, 3, 1, 1, 0, 0, 6, 6]
    cel, bas, vla = [], [], []
    for b in range(BARS):
        for i, o in enumerate(pat[b % 2]):
            k = C2 + roots[b] + o
            v = .92 if i in acc else .58
            cel.append((b * 4 + i / 4, .22, k, v))
            if i in acc or i % 4 == 0:
                bas.append((b * 4 + i / 4, .24, k if k < 48 else k - 12, v))
            if b >= 8 and i % 2 == 0:
                vla.append((b * 4 + i / 4, .22, k + 24, v * .85))
    s.play("base", "cellos_spic", cel, db=0, pan=.18, vibe=.6)
    s.play("base", "bass_spic", bas, db=-1, pan=0, vibe=.6)
    s.hit("base", "bassdrum", [(b * 4 + q, .9 if q == 0 else .6) for b in range(BARS) for q in (0, .75, 1.5, 2.5)], db=-6, depth=.45)
    s.put("base", D.heartbeat([(float(s.at(b * 2)), .8) for b in range(BARS * 2)], s.total, tune=50), depth=.05, db=-5, label="heartbeat")
    # tension
    s.play("tension", "violas_spic", vla, db=1, vibe=.6)
    for b0, base in ((0, 72), (8, 74), (16, 78)):
        for j, k in enumerate((0, 1, 6)):
            line = [(b0 * 4 + 4 * i, 4, base + k + i // 2, .95) for i in range(8)]
            s.play("tension", "violins_trem", line, dyn=[(b0 * 4, .35), (b0 * 4 + 28, .85), (b0 * 4 + 31.5, .9), (b0 * 4 + 32, .3)], db=0, pan=-.6 + .3 * j)
    s.hit("tension", "metal", [(b * 4 + q, .6, dict(take=(b * 3 + int(q)) % 13, rate=.7)) for b in range(BARS) for q in ((3,) if b % 2 else (1, 3.5))], db=-13, pan=.55, depth=.5)
    # danger
    stab, high = [], []
    for b in range(BARS):
        if b % 4 in (0, 3) or b >= 16:
            for q, ln in ((0, .6), (1.5, .4)) if b % 4 != 3 else ((0, .4), (.75, .4), (1.5, .4), (2.5, 1.2)):
                r = 36 + roots[b]
                stab += [(b * 4 + q, ln, r, .95), (b * 4 + q, ln, r + 6, .9), (b * 4 + q, ln, r + 12, .9)]
                high += [(b * 4 + q, ln, r + 18, .95), (b * 4 + q, ln, r + 23, .9)]
    s.play("danger", "trombones", stab, punch=True, dyn=[(0, .95), (96, .95)], release=.15, db=4, pan=.3)
    s.play("danger", "horns", high, punch=True, dyn=[(0, .95), (96, .95)], release=.15, db=5)
    s.play("danger", "tuba", [x for x in stab if x[2] < 43], punch=True, dyn=[(0, .85), (96, .85)], release=.15, db=1, pan=.2)
    tim = []
    for b in range(BARS):
        for q, v in ((0, .95), (1.5, .8), (2.5, .85)) if b % 4 != 3 else ((0, .9), (.75, .7), (1.5, .8), (2, .7), (2.5, .8), (3, .85), (3.25, .8), (3.5, .9), (3.75, .95)):
            tim.append((b * 4 + q, .6, 48 + (roots[b] if roots[b] < 7 else 0) if q < 2.5 else 42, v))
    s.play("danger", "timpani", tim, db=0, pan=0, release=.4)
    s.hit("danger", "cymbal", [(0, .8), (32, .8), (64, 1.0)], db=-12, pan=.2)
    s.hit("danger", "gong", [(64, .8)], db=-12)
    s.hit("danger", "cymbal", [(b, .7, dict(take=i, reverse=True)) for i, b in enumerate((32, 64, 96))], db=-12, pan=-.2)
    return s


# ---- stingers -----------------------------------------------------------------------------------------

def _sting(length, seed, **hall):
    return Stage(length, [(0, 60)], hall=dict(dict(seconds=2.8), **hall), wet=.6, seed=seed)      # one beat = one second


def jumpscare():
    s = _sting(3.2, 31)
    for k in (83, 84, 85, 89, 90, 91):
        s.play("mix", "violins_trem", [(0, 1.5, k, 1)], punch=True, bend=S.curve([(s.PRE, -1.5), (s.PRE + .12, 0), (s.PRE + 1.6, 1)], s.total), db=0, pan=float(s.rng.uniform(-.7, .7)), release=.7)
    for k in (36, 42, 43):
        s.play("mix", "trombones", [(0, 1.1, k, 1)], punch=True, db=0, release=.5)
    for k in (59, 60, 65, 66):
        s.play("mix", "horns", [(0, 1.0, k, 1)], punch=True, db=-1, release=.5)
    s.hit("mix", "cymbal_gong", [(0, 1, dict(take=1))], db=-6)
    s.hit("mix", "bassdrum", [(0, 1), (.09, .8)], db=-2)
    s.hit("mix", "glass", [(0.02, .8), (.07, .6)], db=-9)
    s.put("mix", D.boom([(s.PRE, 1)], s.total), depth=.2, db=-3)
    return s, dict(target=-11.5)


def reveal():
    s = _sting(8, 32)
    s.hit("mix", "gong_soft", [(2.5, .8, dict(reverse=True))], db=-8)
    s.hit("mix", "gong", [(2.5, .8)], db=-10)
    s.put("mix", D.boom([(s.PRE + 2.5, 1)], s.total, 70, 30, 2), depth=.3, db=-5)
    for name, ks in (("cellos", (36, 43, 49)), ("trombones", (42, 49)), ("violas", (54, 60)), ("violins", (73, 78))):
        for k in ks:
            s.play("mix", name, [(2.5, 3.6, k, 1)], dyn=[(2.4, .9), (3.2, .5), (6, .75), (6.6, .2)], db=-3, release=1.2)
    return s, dict(target=-15)


def behind_you():
    s = _sting(6, 33, size=(9.0, 40.0, 5.0))
    for k in (76, 77, 83):
        s.play("mix", "violins", [(.3, 3, k, 1)], dyn=[(.3, .05), (3, .75), (3.3, .1)], bend=S.curve([(s.PRE, 0), (s.PRE + 3.3, 3.5)], s.total), db=-2, pan=float(s.rng.uniform(-.6, .6)))
    s.put("mix", D.whispers([(s.PRE + 1.6, 7, 1, .95), (s.PRE + 2.2, 5, .8, -.95)], s.total, s.rng), depth=.2, db=8)
    s.put("mix", D.bowed_metal([(s.PRE + .2, 3, 81, .8)], s.total, s.rng), depth=.7, db=-3)
    s.put("mix", D.heartbeat([(s.PRE + 3.6, 1), (s.PRE + 4.6, .7)], s.total), db=0)
    return s, dict(target=-18)


def door():
    s = _sting(6, 34, size=(9.0, 50.0, 6.0), seconds=3.6)
    s.hit("mix", "metal", [(0, .9, dict(take=9, rate=.2)), (.05, .6, dict(take=2, rate=.3))], db=0, depth=.9)
    s.hit("mix", "chain", [(.5, .4, dict(rate=.5))], db=-10, depth=.8)
    s.hit("mix", "bassdrum_soft", [(1.9, 1, dict(take=1, rate=.7))], db=-3)
    s.put("mix", D.boom([(s.PRE + 1.9, .8)], s.total, 65, 34, 1.2), depth=.4, db=-6)
    return s, dict(target=-17)


def game_over():
    s = _sting(9, 35)
    fall = S.curve([(s.PRE + .5, 0), (s.PRE + 5, -5)], s.total)
    for name, ks in (("cellos", (48, 49, 54)), ("violas", (60, 61, 66))):
        for k in ks:
            s.play("mix", name, [(0, 5, k, 1)], dyn=[(0, .85), (1.5, .5), (5, .2)], bend=fall, db=-3, release=1.5)
    s.play("mix", "piano", [(0, 6, 24, .85), (0, 6, 25, .7), (0, 6, 36, .8), (4.6, 5, 63, .35), (5.6, 5, 60, .3), (6.8, 5, 59, .28)], db=4)
    s.hit("mix", "bassdrum", [(0, .9)], db=-6)
    return s, dict(target=-17)


def safe_room():
    s = _sting(9, 36, bright=.9)
    s.play("mix", "harp", [(i * .22, 6, k, .45) for i, k in enumerate((41, 48, 53, 57, 60, 64, 69, 72))], db=3)
    for name, ks in (("cellos", (41, 48)), ("violas", (57, 60)), ("violins", (64, 69))):
        for k in ks:
            s.play("mix", name, [(.8, 5.5, k, 1)], dyn=[(.8, .15), (3, .5), (6.3, .12)], db=-3, release=1.8)
    s.play("mix", "piano", [(1.8, 6, 72, .42), (2.5, 6, 76, .4), (3.2, 6, 81, .42), (4.6, 5, 79, .36)], db=3)
    return s, dict(target=-18)


def memory():
    s = _sting(8, 37)
    s.play("mix", "glock", [(i * .28, 3, k, .4 - .02 * i) for i, k in enumerate((98, 93, 90, 86, 90, 93))], db=0)
    s.play("mix", "harp", [(i * .14, 5, k, .45) for i, k in enumerate((50, 57, 62, 66, 69, 74, 78, 81))], db=2)
    for k in (62, 69, 78):
        s.play("mix", "violins", [(.6, 4.6, k, 1)], dyn=[(.6, .1), (3, .5), (5.2, .1)], db=-4, release=1.6)
    s.play("mix", "flute", [(1.2, 1.2, 81, .9), (2.4, .6, 78, .9), (3, 2.4, 76, .9)], dyn=[(1, .45), (3, .5), (5.4, .2)], legato=True, db=-2)
    return s, dict(target=-18)


def reunion():
    s = _sting(11, 38)
    top = [(0, 1.4, 69, .9), (1.4, .7, 74, .95), (2.1, 1.4, 78, 1), (3.5, .7, 76, .95), (4.2, .7, 79, 1), (4.9, 4, 78, 1)]
    d = [(0, .5), (2, .7), (4.4, .92), (6, .75), (9, .15)]
    s.play("mix", "violins", top, dyn=d, legato=True, db=3)
    s.play("mix", "violins", [(a, b, k - 12, v) for a, b, k, v in top if k - 12 >= 55], dyn=d, legato=True, db=-1, pan=.2)
    prog = [("D/F#", 2.1), ("G", 1.4), ("A7sus4", 1.4), ("D", 4)]
    for (name, db), line in zip((("cellos", -3), ("violas", -2), ("horns", -4)), parts(prog, [(45, 57), (54, 66), (50 + 9, 69)])):
        s.play("mix", name, line, dyn=d, legato=True, db=db)
    s.play("mix", "bass", low(prog, 28), dyn=d, legato=True, db=-1)
    s.play("mix", "harp", [(4.9 + i * .09, 5, k, .5) for i, k in enumerate((50, 57, 62, 66, 69, 74, 78, 81, 86))], db=2)
    s.play("mix", "timpani_roll", [(3.5, 1.4, 45, .9)], dyn=[(3.5, .1), (4.8, .6)], db=-1, release=.3)
    s.play("mix", "timpani", [(4.9, 3, 50, .65)], db=0)
    return s, dict(target=-16)


# name -> (title, group, function)
SCORES = {
    "until-we-meet": ("また会う日まで", "emotional", until_we_meet),
    "room-with-a-light": ("灯りの残る部屋", "emotional", room_with_a_light),
    "empty-corridor": ("誰もいない廊下", "horror", empty_corridor),
    "chase": ("追ってくる", "horror", chase),
}
STINGERS = {"jumpscare": ("horror", jumpscare), "reveal": ("horror", reveal), "behind-you": ("horror", behind_you), "door": ("horror", door),
            "game-over": ("horror", game_over), "safe-room": ("emotional", safe_room), "memory": ("emotional", memory),
            "reunion": ("emotional", reunion)}
PIANO = {"until-we-meet", "room-with-a-light", "empty-corridor", "game-over", "safe-room"}      # these need a credit
LEVEL = {"until-we-meet": -16, "room-with-a-light": -19, "empty-corridor": -21, "chase": -14}


def score(name):
    """-> (mix, stems, stage). stems is empty for pieces that aren't loops."""
    if name in SCORES:
        s = SCORES[name][2]()
        opt = dict(target=LEVEL[name], squeeze=1.9 if name == "until-we-meet" else 1.6)
    else:
        s, opt = STINGERS[name][1]()
    mix, stems = s.finish(**opt)
    if not s.loop:
        e = np.abs(mix).max(1)                               # start at the first sound, end when the hall is quiet
        heard = np.nonzero(e > e.max() * 10 ** (-50 / 20))[0]
        a, b = max(0, int(heard[0]) - 64), int(heard[-1]) + int(.1 * SR)
        mix = mix[a:min(len(mix), b, a + s.frames + int(2.5 * SR))].copy()
        mix[:64] *= np.linspace(0, 1, 64)[:, None]
        f = min(len(mix) // 4, int(2 * SR))
        mix[-f:] *= (np.linspace(1, 0, f) ** 1.5)[:, None]
        stems = {}
    return mix, stems, s


CREDITS = """Sounds used in this music
=========================

Salamander Grand Piano v3 by Alexander Holm, CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/).
  Credit is REQUIRED wherever these are published (they have been arranged, mixed and re-pitched):
  %s
  For example: "Piano: Salamander Grand Piano by Alexander Holm (CC BY 3.0)"

VSCO 2 Community Edition by Versilian Studios / Sam Gossner, CC0 (https://versilian-studios.com/vsco-community/).
  Used in all of them. No credit required; its authors ask for one.

GeneralUser GS by S. Christian Collins: the music box in empty-corridor. No credit required.
"""


def export(out, names=None, wav=False):
    """Writes horror/ and emotional/ under out: the pieces, their stems, stingers/ and CREDITS.txt. Returns rows for a
    table."""
    import soundfile
    rows = []
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "CREDITS.txt"), "w", encoding="utf-8") as f:
        f.write(CREDITS % ", ".join(sorted(PIANO)))

    def write(path, x):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if wav:
            soundfile.write(path + ".wav", x, SR, subtype="PCM_24")
            return path + ".wav"
        with soundfile.SoundFile(path + ".ogg", "w", SR, 2, format="OGG", subtype="VORBIS", compression_level=.35) as f:
            for i in range(0, len(x), 65536):                # libsndfile overflows its stack on long single writes
                f.write(x[i:i + 65536])
        return path + ".ogg"

    for name in names or [*SCORES, *STINGERS]:
        mix, stems, s = score(name)
        group = SCORES[name][1] if name in SCORES else STINGERS[name][0]
        path = write(os.path.join(out, group, name if name in SCORES else f"stingers/{name}"), mix)
        for stem, x in stems.items():
            write(os.path.join(out, group, f"{name}-stems", stem), x)
        rows.append((name, len(mix) / SR, "loop" if s.loop else "one-shot", P.lufs(mix), P.true_peak(mix), os.path.getsize(path), path))
    return rows
