"""Arranged songs: the same styles as engine.song, but with a form, and finished like the game scores.

engine.song loops one four-bar progression with every instrument playing from start to end. Here a piece has an
introduction, a tune (A), a contrasting part (B), the tune coming back varied, and a real ending on the home chord:
  - A and B have their own chords and their own melody; when A returns it is recognisably the same tune
  - instruments enter and leave by section, and the dynamics follow
  - the tempo is fitted so that the last chord has time to ring out inside the requested length
  - it is played in the concert hall of space.py and mastered to a loudness (LUFS), not to a peak

    music = arrange.song(30, "nukumori", np.random.default_rng(115))      # (n, 2), -16 LUFS
    arrange.render("out.wav", music)

See STYLES for the ones that have an arrangement so far; a new one is an entry there, and a writer for its accompaniment
(WRITERS) if none of the others fits. The instruments are the SoundFont's, as in engine.song.
"""
import numpy as np

from . import engine as E, space as P
from .engine import SR
from .scores import Stage

TARGET = -16.0      # LUFS
LEAD_IN = 0.02      # seconds before the first beat

# ---- the styles -----------------------------------------------------------------------------------
# chords: four bars each for a, b; two bars for the cadence that leads to the final chord (home).
# parts: layer -> (GM program, level in dB, pan, depth in the hall, stereo width, high-pass Hz, low-pass Hz)
# who: the layers that play in each section. energy: how loud and bright each section is, 0-1.
# lead: (lowest note, centre, highest note). rit: how much the last bar slows down.

STYLES = {
    "nukumori": dict(
        play="broken", figure=("r 0 1 2 t 2 1 2", "r 1 2 t T t 2 1"), double=(-12, 0),
        a=[("C", "add9"), ("A", "m7"), ("F", "6"), ("F", "m6")],
        b=[("F", "6"), ("E", "m7"), ("D", "m7"), ("G", "7sus4")],
        cadence=[("F", "6"), ("F", "m6")], home=("C", "add9"),
        lead=(69, 77, 89), bright=2, rit=0.2, wow=0.5, air=0.5, hall=dict(seconds=1.9, bright=0.8), wet=0.5,
        rhythms=dict(a=[[(0, 1.5), (1.5, .5), (2, 2), (4, 1), (5, 1), (6, 2)], [(0, 1), (1, 1), (2, 1.5), (3.5, .5), (4, 3)],
                        [(1, 1), (2, 1), (3, 1), (4, 2), (6, 1)]],
                     b=[[(0, 3), (3, .5), (3.5, .5), (4, 3)], [(0, 2), (2, 1), (3, 1), (4, 2), (6, 2)]]),
        parts=dict(chords=("piano", 0, -.12, .35, .8, 60, 8500), lead=("musicbox", 0, .1, .4, .8, 200, 9000),
                   double=("flute", -6, .25, .6, .7, 200, 8000), pad=("slowstrings", -8, 0, .75, 1.2, 160, 6000),
                   counter=("clarinet", -8, -.35, .5, .7, 120, 6000), bass=("cello", -6, .05, .35, .5, 40, 2500)),
        who=dict(intro="chords", a="chords lead bass", a2="chords lead bass pad", b="chords lead bass pad counter",
                 rest="chords lead", b2="chords lead bass pad counter double", last="chords lead bass pad counter double",
                 end="chords bass pad lead"),
        energy=dict(intro=.5, a=.5, a2=.62, b=.8, rest=.4, b2=.95, last=.75, end=.5)),
    "citypop": dict(
        play="citypop", double=(12, 1), rootless=True, duck=.22,
        a=[("E", "maj7"), ("C#", "m7"), ("F#", "m7"), ("B", "7sus4")],
        b=[("A", "maj7"), ("B", "7"), ("G#", "m7"), ("C#", "m7")],
        cadence=[("F#", "m7"), ("B", "7sus4")], home=("E", "maj7"),
        lead=(61, 69, 81), bright=2, rit=0.0, wow=0, air=1.5, hall=dict(seconds=1.3, bright=0.9), wet=0.32,
        rhythms=dict(a=[[(.5, .5), (1, .5), (1.5, 1), (2.5, 1.5), (4.5, .5), (5, .5), (5.5, 1.5)],
                        [(0, .75), (.75, .75), (1.5, 1), (3, .5), (3.5, 1.5), (5.5, .5), (6, 1.5)],
                        [(.5, 1), (1.5, .5), (2, .5), (2.5, 1), (4, .75), (4.75, .75), (5.5, 1.5)]],
                     b=[[(0, 1.5), (1.5, 1.5), (3, .5), (3.5, 2), (5.5, .5), (6, 1.5)],
                        [(0, 1.5), (1.5, .5), (2, 1.5), (3.5, 2.5), (6.5, .5), (7, .5)]]),
        parts=dict(chords=("fmep", -4, -.25, .15, 1, 140, 11000), lead=("sax", 0, .05, .3, .6, 180, 11000),
                   double=("glock", -13, .3, .5, .8, 400, 13000), pad=("strings", -7, 0, .6, 1.5, 250, 10000),
                   guitar=(28, -9, .6, .15, .8, 250, 9000), brass=("brass", -7, -.45, .4, 1, 200, 10000),
                   bass=("slap", -2, 0, .03, .3, 35, 5000), drums=("standard", -1, 0, .12, 1.1, 30, 15000)),
        who=dict(intro="chords guitar bass drums", a="chords lead bass drums", a2="chords lead bass drums guitar pad",
                 b="chords lead bass drums guitar pad brass", rest="chords lead guitar pad drums", last="chords lead bass drums guitar pad brass",
                 b2="chords lead bass drums guitar pad brass double", end="chords bass drums pad brass lead"),
        energy=dict(intro=.45, a=.6, a2=.7, b=.9, rest=.4, b2=1, last=.95, end=.9)),
    "cinematic": dict(
        play="cinematic",
        a=[("C", "add9"), ("E", "m7"), ("A", "m7"), ("F", "add9")],
        b=[("A", "m7"), ("F", "add9"), ("C", "add9"), ("G", "7sus4")],
        cadence=[("F", "add9"), ("G", "7sus4")], home=("C", "add9"),
        lead=(67, 76, 91), bright=3, rit=0.22, wow=0, air=1.5, hall=dict(seconds=2.9), wet=0.6,
        rhythms=dict(a=[[(0, 3), (3, 1), (4, 3), (7, 1)], [(0, 2), (2, 1), (3, 1), (4, 4)], [(1, 1), (2, 1), (3, 1), (4, 3)]],
                     b=[[(0, 1.5), (1.5, .5), (2, 2), (4, 1.5), (5.5, .5), (6, 2)], [(0, 3), (3, .5), (3.5, .5), (4, 2), (6, 1), (7, 1)]]),
        parts=dict(chords=("piano", -1, -.1, .4, 1, 50, 14000), lead=("piano", 0, .12, .4, .8, 150, 14000),
                   double=("strings", -3, -.2, .6, 1.2, 200, 11000), pad=("slowstrings", -5, 0, .75, 1.5, 140, 9000),
                   counter=(60, -7, .3, .8, .8, 100, 6000), arp=("harp", -9, .45, .55, 1, 150, 12000),
                   bass=("cello", -4, .1, .45, .6, 35, 3500), low=(43, -8, 0, .5, .5, 28, 900)),
        who=dict(intro="chords", a="chords lead", a2="chords lead pad bass", b="chords lead pad bass low arp counter double",
                 rest="chords lead", b2="chords lead pad bass low arp counter double", last="chords lead pad bass low counter double",
                 end="chords bass low pad lead"),
        energy=dict(intro=.6, a=.5, a2=.6, b=.8, rest=.4, b2=1, last=.7, end=.4)),
    "hearth": dict(                                          # by the fire: two hands on one piano, strings behind
        play="broken", figure=("r 1 t 2 1 2 t 2", "r 1 2 T t 2 T t"), double=(-12, 1), crackle=.5, intro=2,
        a=[("G", ""), ("B", "m7"), ("C", "6"), ("C", "m6")],
        b=[("E", "m7"), ("C", "add9"), ("G", "add9"), ("D", "7sus4")],
        cadence=[("C", "6"), ("C", "m6")], home=("G", "add9"),
        lead=(67, 76, 88), bright=2, rit=0.22, wow=0.4, air=0.5, hall=dict(seconds=2.2, bright=0.75), wet=0.5,
        rhythms=dict(a=[[(0, 2), (2, 1), (3, 1), (4, 3), (7, 1)], [(1, 1), (2, 1.5), (3.5, .5), (4, 2), (6, 1)],
                        [(0, 1.5), (1.5, .5), (2, 1), (3, 1), (4, 3)]],
                     b=[[(0, 2), (2, 2), (4, 1.5), (5.5, .5), (6, 2)], [(0, 3), (3, 1), (4, 2), (6, 1), (7, 1)]]),
        parts=dict(chords=("piano", -2, -.15, .35, .9, 55, 7500), lead=("piano", 0, .12, .35, .7, 160, 9000),
                   double=("cello", -7, -.3, .5, .6, 90, 5000), pad=("slowstrings", -7, 0, .75, 1.3, 150, 6500),
                   counter=(68, -9, .35, .6, .6, 150, 6500), bass=("cello", -6, .05, .4, .5, 40, 2500)),
        who=dict(intro="chords", a="chords lead", a2="chords lead bass pad", b="chords lead bass pad counter",
                 rest="chords lead", b2="chords lead bass pad counter double", last="chords lead bass pad double",
                 end="chords bass pad lead"),
        energy=dict(intro=.5, a=.48, a2=.62, b=.82, rest=.4, b2=.95, last=.72, end=.45)),
    "ocarina": dict(                                         # a harp and an ocarina on a hill
        play="broken", figure=("r 0 1 2 t T t 2", "r 1 t T U T t 1"), double=(-12, 1), intro=2, flowing=True,
        a=[("G", ""), ("B", "m7"), ("C", "6"), ("C", "m6")],
        b=[("C", "add9"), ("D", ""), ("B", "m7"), ("E", "m7")],
        cadence=[("A", "m7"), ("D", "7sus4")], home=("G", "add9"),
        lead=(67, 76, 88), bright=2, rit=0.15, wow=0.3, air=0.8, hall=dict(seconds=2.4, bright=0.85), wet=0.55,
        rhythms=dict(a=[[(0, 1.5), (1.5, .5), (2, 1), (3, 1), (4, 1), (5, .5), (5.5, .5), (6, 2)],
                        [(0, 1), (1, .5), (1.5, .5), (2, 2), (4, 1), (5, 1), (6, 2)], [(0, 2), (2, .5), (2.5, .5), (3, 1), (4, 3)]],
                     b=[[(0, 3), (3, .5), (3.5, .5), (4, 2), (6, 2)], [(0, 1.5), (1.5, .5), (2, 2), (4, 3), (7, 1)]]),
        parts=dict(chords=("harp", -1, -.2, .4, 1, 60, 10000), lead=("ocarina", 0, .08, .45, .6, 250, 9000),
                   double=("clarinet", -8, .35, .55, .6, 120, 6000), pad=("slowstrings", -7, 0, .8, 1.4, 150, 7500),
                   counter=("flute", -10, -.4, .65, .6, 180, 7000), bass=("cello", -5, .05, .4, .5, 40, 2800)),
        who=dict(intro="chords bass pad", a="chords lead", a2="chords lead bass pad", b="chords lead bass pad counter",
                 rest="chords lead", b2="chords lead bass pad counter double", last="chords lead bass pad double",
                 end="chords bass pad lead"),
        energy=dict(intro=.6, a=.5, a2=.62, b=.85, rest=.4, b2=.95, last=.78, end=.5)),
    "lullaby": dict(                                         # 3/4: a cradle rocking
        play="broken", figure=("r 1 2 t 2 1", "r 1 t T t 1"), double=(-12, 1), intro=4, flowing=True,
        a=[("F", "6"), ("D", "m7"), ("A#", "6"), ("A#", "m6")],
        b=[("G", "m7"), ("C", "7sus4"), ("A", "m7"), ("D", "m7")],
        cadence=[("G", "m7"), ("C", "7sus4")], home=("F", "add9"),
        lead=(69, 77, 89), bright=2, rit=0.25, wow=0.4, air=0.5, hall=dict(seconds=2.1, bright=0.75), wet=0.52,
        rhythms=dict(a=[[(0, 2), (2, 1), (3, 1), (4, 1), (5, 1)], [(0, 1.5), (1.5, .5), (2, 1), (3, 3)], [(0, 1), (1, 1), (2, 1), (3, 2), (5, 1)]],
                     b=[[(0, 3), (3, 2), (5, 1)], [(0, 2), (2, 1), (3, 1.5), (4.5, .5), (5, 1)]]),
        parts=dict(chords=("piano", -2, -.12, .4, .8, 60, 7000), lead=("celeste", 0, .1, .4, .8, 200, 9000),
                   double=("flute", -8, .3, .65, .6, 200, 7000), pad=("slowstrings", -7, 0, .8, 1.3, 150, 6000),
                   counter=("clarinet", -10, -.35, .55, .6, 120, 5500), bass=("cello", -7, .05, .4, .5, 40, 2400)),
        who=dict(intro="chords bass pad", a="chords lead bass", a2="chords lead bass pad", b="chords lead bass pad counter",
                 rest="chords lead", b2="chords lead bass pad counter double", last="chords lead bass pad double",
                 end="chords bass pad lead"),
        energy=dict(intro=.6, a=.52, a2=.62, b=.78, rest=.42, b2=.88, last=.65, end=.4)),
    "toybox": dict(                                          # tiptoe pizzicato with a little bounce
        play="toybox", double=(12, 1), swing=.58, intro=2,
        a=[("C", "add9"), ("A", "m7"), ("D", "m7"), ("G", "7")],
        b=[("F", "6"), ("G", ""), ("E", "m7"), ("A", "m7")],
        cadence=[("D", "m7"), ("G", "7sus4")], home=("C", "add9"),
        lead=(67, 77, 89), bright=2, rit=0.0, wow=0, air=1.2, hall=dict(seconds=1.4, bright=0.9), wet=0.35,
        rhythms=dict(a=[[(0, .5), (.5, .5), (1, 1), (2, .5), (2.5, .5), (3, 1), (4, 1), (5, 1), (6, 1.5)],
                        [(0, 1), (1, .5), (1.5, .5), (2, 1), (3, 1), (4, .5), (4.5, .5), (5, 1), (6, 1)],
                        [(0, .5), (.5, .5), (1, .5), (1.5, .5), (2, 2), (4, 1), (5, 1), (6, 1)]],
                     b=[[(0, 1.5), (1.5, .5), (2, 2), (4, 1.5), (5.5, .5), (6, 2)], [(0, 2), (2, 1), (3, 1), (4, 1), (5, 1), (6, 2)]]),
        parts=dict(chords=("pizz", -2, -.2, .3, 1.1, 120, 10000), lead=("musicbox", 0, .1, .3, .8, 250, 12000),
                   double=("glock", -13, .35, .45, .8, 500, 13000), arp=("celeste", -9, .45, .4, .8, 250, 11000),
                   counter=(70, -7, -.4, .35, .6, 90, 6000), pad=("strings", -11, 0, .7, 1.4, 200, 8000),
                   bass=("upright", -3, 0, .1, .4, 40, 4000), drums=("brush", -8, 0, .25, 1, 60, 12000)),
        who=dict(intro="chords bass", a="chords lead bass drums", a2="chords lead bass drums arp",
                 b="chords lead bass drums arp counter pad", rest="chords lead", b2="chords lead bass drums arp counter pad double",
                 last="chords lead bass drums arp counter double", end="chords bass drums lead arp"),
        energy=dict(intro=.5, a=.58, a2=.68, b=.85, rest=.42, b2=1, last=.92, end=.8)),
}
E.SHAPES.setdefault("7sus4", [0, 5, 7, 10])


# ---- the form -------------------------------------------------------------------------------------

def form(bars, longest=5):
    """Bars before the final chord -> [(section, bars)]. Whole four-bar phrases, the odd bars as an introduction
    (longest: how many bars it may take)."""
    units, intro = divmod(bars, 4)
    if units == 0:
        return [("last", bars)]
    if bars in (6, 7):                                      # too short for two phrases: a shortened B
        return [("a", 4), ("b", bars - 4)]
    if units >= 4 and intro < 2 and intro + 4 <= longest:
        units, intro = units - 1, intro + 4
    body = {1: ["last"], 2: ["a", "b"], 3: ["a", "b", "last"], 4: ["a", "a2", "b", "last"],
            5: ["a", "a2", "b", "rest", "last"]}.get(units)
    if body is None:
        body = ["a", "a2", "b"]
        while len(body) < units - 1:
            body += ["rest", "a2", "b2"][: units - 1 - len(body)]
        body.append("last")
    return ([("intro", intro)] if intro else []) + [(k, 4) for k in body]


def beats_per_bar(name):
    return E.SONGS[name].get("bpb", 4)


def fit(seconds, name, rng):
    """-> (bpm, bars before the final chord). The final chord rings for about 3 to 5.5 s, up to `seconds`."""
    lo, hi = E.SONGS[name]["bpm"]
    bpb = beats_per_bar(name)
    want, rit = rng.uniform(lo, hi), STYLES[name]["rit"]
    extra = bpb * np.log(1 / (1 - rit)) / rit - bpb if rit else 0.0
    best, score = None, 1e9
    for bars in range(2, 2 + int(seconds)):
        for bpm in np.arange(lo * 0.97, hi * 1.03, 0.25):
            ring = seconds - LEAD_IN - (bars * bpb + extra) * 60 / bpm
            if ring < 2.8:
                continue
            s = abs(bpm - want) * 0.25 + abs(ring - 4) * 1.5 + max(0, ring - 5.5) * 20 + (0 if bars == 7 else (0, 1, 0, 3)[bars % 4])
            if s < score:
                best, score = (float(bpm), bars), s
    if best is None:
        raise ValueError(f"{name} needs at least {(2 * bpb + extra) * 60 / hi + 2.9:.0f} seconds")
    return best


# ---- the tune -------------------------------------------------------------------------------------

def _pcs(chord, shift):
    root, kind = chord
    return [(E.NOTE[root] + shift + i) % 12 for i in E.SHAPES[kind]]


def _realise(rhythm, contour, chords, shift, scale, centre, landing, bpb=4):
    """A rhythm and a contour (scale steps from the centre) -> notes that fit the chords: long and strong notes are chord
    tones, short weak ones may pass. landing: pitch classes the phrase may end on."""
    mid = min(range(len(scale)), key=lambda i: abs(scale[i] - centre))
    out = []
    for k, ((at, ln), c) in enumerate(zip(rhythm, contour)):
        pcs = _pcs(chords[min(int((at + ln / 2) // bpb), len(chords) - 1)], shift)      # a note pushed over the bar line belongs to the next
        end = k == len(rhythm) - 1
        target = scale[int(np.clip(mid + c, 0, len(scale) - 1))]
        rubs = (target - 1) % 12 in pcs
        if end:
            pool = [m for m in scale if m % 12 in landing and (m - 1) % 12 not in pcs]
        elif ln >= 1 or at % bpb % 2 == 0 or rubs:
            pool = [m for m in scale if m % 12 in pcs and (m - 1) % 12 not in pcs] or [target]
        else:
            pool = [target]
        out.append((at, ln, min(pool, key=lambda m: (abs(m - target), m))))
    return out


def _grade(notes, centre, climb, bpb=4):
    """How singable: mostly steps, leaps answered by a turn back, one high point, no droning on a note. Higher is better."""
    k = np.array([m for _, _, m in notes])
    d = np.diff(k)
    s = -1.5 * np.sum(np.abs(d) > 7) - 4 * np.sum(np.abs(d) > 9) - 1.2 * np.sum(d == 0)
    s -= 2.0 * sum(d[i] == 0 and d[i + 1] == 0 for i in range(len(d) - 1))
    s -= 1.0 * sum(abs(a) > 4 and a * b > 0 for a, b in zip(d, d[1:]))
    s += 2.0 * np.mean((np.abs(d) <= 2) & (d != 0)) + 1.5 * np.mean((np.abs(d) >= 3) & (np.abs(d) <= 7))
    s -= 0.35 * abs(np.ptp(k) - 11) + 0.25 * abs(k.mean() - centre) + 0.8 * (np.sum(k == k.max()) - 1)
    peak = notes[int(k.argmax())][0] / (4 * bpb)
    return s - 3 * abs(peak - (0.6 if climb else 0.4))


def _whole(motif, bpb=4):
    """Two bars of rhythm -> a four-bar phrase: said, said again, and landing on a long note."""
    second = [(at + 2 * bpb, ln) for at, ln in motif if at < bpb and at + ln <= bpb + .01]
    return list(motif) + second + [(3 * bpb, bpb - 1.0)]


def find_tune(rng, rhythm, chords, shift, scale, centre, landing, climb=False, bpb=4, tries=400):
    """Writes many contours and keeps the most singable. The second half starts like the first, a step or so away."""
    whole = _whole(rhythm, bpb)
    m, rest = len(rhythm), len(whole) - len(rhythm)
    best, top = None, -1e9
    for _ in range(tries):
        line = np.cumsum(np.r_[rng.integers(-2, 3), rng.choice([-3, -2, -1, -1, 0, 1, 1, 2, 3], m - 1)])
        contour = np.r_[line, line[: rest - 1] + rng.integers(-1, 3), rng.integers(-2, 3)]
        g = _grade(_realise(whole, contour, chords, shift, scale, centre, landing, bpb), centre, climb, bpb)
        if g > top:
            best, top = contour, g
    return whole, best


def ornament(notes, scale, rng, amount=0.6):
    """The same tune, a little decorated: long notes give their last half beat to a step toward the next note."""
    out = []
    for i, (at, ln, m) in enumerate(notes):
        nxt = notes[i + 1][2] if i + 1 < len(notes) else None
        if nxt is not None and ln >= 1 and abs(nxt - m) > 2 and rng.random() < amount and notes[i + 1][0] - at - ln < 0.01:
            between = [s for s in scale if min(m, nxt) < s < max(m, nxt)]
            if between:
                out += [(at, ln - .5, m), (at + ln - .5, .5, min(between, key=lambda s: abs(s - nxt)))]
                continue
        out.append((at, ln, m))
    return out


# ---- writing the parts ----------------------------------------------------------------------------

def _swing(beat, amount):
    """The off-beat eighth moves from .5 to `amount` of the beat (.67: triplets), and the sixteenths with it."""
    b, f = divmod(beat, 1.0)
    return b + (f * 2 * amount if f < .5 else amount + (f - .5) * 2 * (1 - amount))


KICK, RIM, SNARE, CLAP, HAT, OPEN, CRASH, TAMB = 36, 37, 38, 39, 42, 46, 49, 54


def compose(seconds, name, rng):
    """-> dict(score={layer: [(beat, beats, midi, velocity)]}, sections=[(kind, first beat, beats, energy)], bpm, end, chords)."""
    st, bpb = STYLES[name], beats_per_bar(name)
    bpm, bars = fit(seconds, name, rng)
    shift = int(rng.integers(-2, 3))
    key, mode, _ = E.PROGRESSIONS[E.SONGS[name]["prog"]]
    lo, centre, hi = st["lead"]
    scale = E.scale_notes(key, mode, shift, lo, hi)
    tonic = (E.NOTE[key] + shift) % 12
    score = {k: [] for k in st["parts"]}
    plan = form(bars, st.get("intro", 5))

    # the two tunes
    ra, rb = (st["rhythms"][k][int(rng.integers(len(st["rhythms"][k])))] for k in "ab")
    tunes = {"a": find_tune(rng, ra, st["a"], shift, scale, centre, _pcs(st["a"][3], shift), bpb=bpb),
             "b": find_tune(rng, rb, st["b"], shift, scale, centre + 2 * st["bright"], _pcs(st["b"][3], shift), climb=True, bpb=bpb)}

    # chords, bar by bar
    bars_of, sections, t = [], [], 0
    for i, (kind, n) in enumerate(plan):
        base = st["b"] if kind in ("b", "b2") else st["a"]
        ch = [base[j % 4] for j in range(n)]
        if kind == "intro":
            ch = (st["a"] * 2)[-n:] if n != 4 else list(st["a"])
        if i == len(plan) - 1:
            ch = (ch[: n - 2] + st["cadence"])[-n:]
        sections.append((kind, t * float(bpb), n * float(bpb), st["energy"][kind]))
        bars_of += [(kind, j, n, c) for j, c in enumerate(ch)]
        t += n
    end = bars * float(bpb)
    sections.append(("end", end, 16.0, st["energy"]["end"]))
    bars_of.append(("end", 0, 1, st["home"]))

    def add(layer, at, ln, m, v, kind):
        if layer in score and layer in st["who"][kind].split():
            e = st["energy"][kind]
            if "swing" in st:
                at, ln = _swing(at, st["swing"]), _swing(at + ln, st["swing"]) - _swing(at, st["swing"])
            score[layer].append((max(0.0, at), ln, int(m), float(np.clip(v * (.85 + .25 * e), .05, 1))))

    # the lead
    for i, (kind, at, n, _) in enumerate(sections[:-1]):
        if kind == "intro" or n < 2 * bpb:
            continue
        which = "b" if kind in ("b", "b2") else "a"
        rhythm, contour = tunes[which]
        if n < 4 * bpb:                                          # a short phrase: its beginning, then the landing
            keep = [j for j, (b, ln) in enumerate(rhythm) if b + ln <= n - bpb + .01]
            rhythm, contour = [rhythm[j] for j in keep] + [(n - bpb, bpb - 1.0)], np.r_[contour[keep], contour[-1]]
        ch = [c for k, _, _, c in bars_of[int(at // bpb): int((at + n) // bpb)]]
        landing = _pcs(ch[-1], shift)
        c = centre + (2 * st["bright"] if which == "b" else 0)
        notes = _realise(rhythm, contour, ch, shift, scale, c, landing, bpb)
        if kind in ("a2", "b2", "last"):
            notes = ornament(notes, scale, rng)
        if kind == "rest":                                  # only a memory of the tune
            notes = [x for x in notes if x[1] >= 1]
        for j, (b, ln, m) in enumerate(notes):
            v = .62 + .16 * np.sin(np.pi * min(1, b / (3.5 * bpb))) + (.05 if b % bpb == 0 else 0) + rng.normal(0, .02)
            add("lead", at + b + rng.normal(0, .008), ln * .96, m, v, kind)
            if "double" in st["parts"]:
                up, shortest = st.get("double", (0, 0))       # semitones away, and the shortest note it joins in on
                if ln >= shortest:
                    add("double", at + b + .01, ln * .98, m + up if m + up < 90 else m, v * .85, kind)
    home = _pcs(st["home"], shift)                          # the tonic, or the third when a major seventh would rub it
    final = [m for m in scale if m % 12 == (tonic if (tonic - 1) % 12 not in home else (tonic + 4) % 12)]
    last = score["lead"][-1][2] if score["lead"] else centre
    add("lead", end, 6, min(final, key=lambda m: abs(m - last)), .6, "end")

    prev, tenor = None, 55
    for b, (kind, j, n, chord) in enumerate(bars_of):
        t0, lastbar = b * float(bpb), j == n - 1
        v = E.voicing(chord[0], chord[1], shift, prev)
        prev = v
        root = 36 + (E.NOTE[chord[0]] + shift) % 12
        following = bars_of[b + 1][3] if b + 1 < len(bars_of) else chord
        nroot = 36 + (E.NOTE[following[0]] + shift) % 12
        pcs = _pcs(chord, shift)
        tenor = min((m for m in range(50, 65) if m % 12 in pcs[1:]), key=lambda m: (abs(m - tenor), m))
        WRITERS[st["play"]](add, rng, kind, t0, lastbar, v, root, nroot, st, bpb)
        # sustained layers are the same everywhere
        if "pad" in score:
            top = [v[-1] + 12] if kind in ("b", "b2", "last") and v[-1] + 12 <= 88 else []
            for m in (v[1:] + top if st.get("rootless") else v + top):
                add("pad", t0, 14 if kind == "end" else bpb + .02, m, .55, kind)
        if "counter" in score:
            near = [m for m in range(tenor - 5, tenor + 6) if m % 12 in pcs and m != tenor]
            turn = 2.5 if bpb == 4 else 2
            add("counter", t0, turn, tenor, .6, kind)
            if near and not lastbar:
                add("counter", t0 + turn, bpb - turn, min(near, key=lambda m: abs(m - tenor)), .5, kind)
            elif lastbar:
                add("counter", t0 + turn, bpb - turn, tenor, .5, kind)
    return dict(score={k: x for k, x in score.items() if x}, sections=sections, bpm=bpm, end=end, shift=shift,
                chords=[c for *_, c in bars_of])


# Broken-chord figures in eighths: r the bass note, 0 1 2 the chord from below, t its top, T U the two notes an octave up.
def _figure(text, v, root):
    top = {"r": root + 12, "t": v[-1], "T": v[0] + 12, "U": v[1] + 12}
    return [top[c] if c in top else v[int(c)] for c in text.split()]


def _broken(add, rng, kind, t0, lastbar, v, root, nroot, st, bpb):
    """A rocking broken chord over a held bass, in 4/4 or 3/4. st["figure"]: the verse's and the B part's."""
    hum = lambda: rng.normal(0, .012)
    if kind == "end":
        for i, m in enumerate([root + 12, *v, v[0] + 12 if v[0] + 12 > v[-1] + 2 else v[1] + 12]):
            add("chords", t0 + i * .12, 14, m, .5 - .02 * i, kind)
        add("bass", t0, 8, root, .55, kind)
        return
    if kind == "rest" or kind == "intro" and not st.get("flowing"):      # half as many notes
        for i, m in enumerate([root + 12, v[1], v[-1], v[2]][:bpb]):
            add("chords", t0 + i + hum(), bpb - i, m, .42 if i else .5, kind)
        return
    full = kind in ("b", "b2")
    for i, m in enumerate(_figure(st["figure"][full], v, root)):
        add("chords", t0 + i * .5 + hum(), min(1.6, bpb - i * .5), m, (.5 if i == 0 else .4 if i % 2 == 0 else .35) + rng.normal(0, .015), kind)
    add("bass", t0, bpb - .1 if not full else bpb - 1.1, root, .6, kind)
    if full:
        add("bass", t0 + bpb - 1, .95, root + 7 if root < 43 else root - 5, .5, kind)


def _citypop(add, rng, kind, t0, lastbar, v, root, nroot, *_):
    g = lambda s=.03: rng.normal(0, s)
    if kind == "end":                                          # the stop
        for i, m in enumerate(v):
            add("chords", t0 + i * .02, 9, m, .75, kind)
        for m in v[-3:]:
            add("brass", t0, 1.2, m, .75, kind)
        add("bass", t0, 6, root, .85, kind)
        for k, x in ((KICK, .95), (CRASH, .8), (SNARE, .6)):
            add("drums", t0, .3, k, x, kind)
        return
    chorus = kind in ("b", "b2", "last")
    for q, ln in (((0, .9), (1.5, .4), (2.5, .9), (3.75, .25)) if chorus else ((0, 1.3), (1.75, .5), (3.5, .45))):
        for i, m in enumerate(v):
            add("chords", t0 + q + i * .008, ln, m, (.72 if q == 0 else .62) + g(), kind)
    for q in range(16):                                        # muted sixteenths, accents that push
        if q % 4 == 2 or q in (3, 7, 11, 15) and rng.random() < .6:
            for m in v[-2:]:
                add("guitar", t0 + q / 4, .16, m + 12 if m < 66 else m, (.75 if q % 4 == 2 else .5) + g(), kind)
    fifth = root + 7 if root < 42 else root - 5
    line = ([(0, .7, root, .9), (.75, .2, root + 12, .6), (1.5, .45, root + 12, .8), (2, .4, root, .8), (2.5, .45, fifth, .75), (3, .4, root + 12, .75)]
            if chorus else [(0, 1.2, root, .9), (1.5, .4, root + 12, .7), (2, .9, root, .8), (3, .4, fifth, .7)])
    for q, ln, m, x in line:
        add("bass", t0 + q, ln, m, x + g(), kind)
    add("bass", t0 + 3.5, .45, nroot + (1 if nroot < root else -1 if nroot > root else 12), .75, kind)     # a step into the next root
    if chorus and lastbar:
        for q in (2.5, 3, 3.5):
            for m in v[-3:]:
                add("brass", t0 + q, .3 if q < 3.5 else .45, m, .7 + .08 * (q - 2.5), kind)
    elif chorus:
        for m in v[-3:]:
            add("brass", t0 + 1.5, .3, m, .7, kind)
    if kind == "rest":                                         # the band stops; only the fill brings it back
        if lastbar:
            for q, k, x in ((3, SNARE, .6), (3.25, SNARE, .5), (3.5, 48, .8), (3.75, 45, .85)):
                add("drums", t0 + q, .2, k, x, kind)
        return
    # drums: a verse beat, an open chorus beat, and a fill into every new section
    for q in ((0, 1.75, 2.5) if chorus else (0, 2.5)):
        add("drums", t0 + q, .2, KICK, .92 + g(.02), kind)
    for q in range(16):
        at = q / 4
        if lastbar and at >= 3:
            continue
        if chorus and q % 4 == 2:
            add("drums", t0 + at, .2, OPEN, .55 + g(), kind)
        else:
            add("drums", t0 + at, .1, HAT, (.62 if q % 4 == 0 else .48 if q % 2 == 0 else .3) + g(), kind)
    if kind == "intro" and not lastbar:
        add("drums", t0 + 3, .2, RIM, .6, kind)
    elif kind != "intro":
        for q in (1, 3):
            if not (lastbar and q == 3):
                add("drums", t0 + q, .2, SNARE, .85 + g(.02), kind)
                if chorus:
                    add("drums", t0 + q, .2, CLAP, .5, kind)
        for q in (1.75, 2.25):
            if rng.random() < .55:
                add("drums", t0 + q, .1, SNARE, .22 + g(), kind)
    if lastbar:
        for q, k, x in ((3, SNARE, .7), (3.25, SNARE, .55), (3.5, 48, .8), (3.75, 45, .85)):
            add("drums", t0 + q, .2, k, x, kind)


def _cinematic(add, rng, kind, t0, lastbar, v, root, nroot, *_):
    hum = lambda: rng.normal(0, .015)
    if kind == "end":
        for i, m in enumerate([root, root + 12, *v]):
            add("chords", t0 + i * .1, 14, m, .5 - .02 * i, kind)
        add("bass", t0, 12, root, .5, kind)
        add("low", t0, 12, root - 12 if root >= 40 else root, .5, kind)
        return
    if kind in ("intro", "rest"):
        add("chords", t0, 4, root + 12, .45, kind)
        for i, m in enumerate(v):
            add("chords", t0 + 1 + i * .06 + hum(), 3, m, .42, kind)
        return
    full = kind in ("b", "b2")
    add("chords", t0, 4, root if full else root + 12, .58, kind)
    if full:
        add("chords", t0, 4, root + 12, .5, kind)
    for i, m in enumerate([v[0], v[1], v[2], v[-1], v[2], v[1], v[2]]):      # the hand never stops, the pedal is down
        add("chords", t0 + .5 + i * .5 + hum(), 3.5 - i * .5, m, .4 + (.05 if i % 2 else 0) + rng.normal(0, .015), kind)
    add("bass", t0, 4, root, .6, kind)
    add("low", t0, 4, root - 12 if root >= 40 else root, .6, kind)
    ladder = sorted({m for m in range(60, 92) if m % 12 in {x % 12 for x in v}})
    for i in range(8):
        add("arp", t0 + i * .5 + .25, 1.5, ladder[min(i, len(ladder) - 1)], .45 + .03 * i, kind)


def _toybox(add, rng, kind, t0, lastbar, v, root, nroot, *_):
    g = lambda s=.03: rng.normal(0, s)
    fifth = root + 7 if root < 41 else root - 5
    if kind == "end":                                          # two notes on tiptoe, and done
        for q, m, x in ((0, root, .8), (1, fifth, .55), (2, root, .75)):
            add("bass", t0 + q, .9, m, x, kind)
        for q, x in ((0, .75), (2, .6)):
            for i, m in enumerate(v):
                add("chords", t0 + q + i * .01, .8, m + (12 if q else 0), x, kind)
        add("arp", t0 + 2, 3, v[-1] + 12, .5, kind)
        add("drums", t0 + 2, .3, 81, .5, kind)                 # triangle
        return
    if kind in ("intro", "rest"):
        for q, m in enumerate([root + 12, v[1], v[-1], v[1]]):
            add("chords", t0 + q, .6, m, .62 + g(), kind)
        add("bass", t0, .9, root, .7, kind)
        if lastbar:
            for i, m in enumerate(v[:3]):
                add("chords", t0 + 3.5 + i * .01, .4, m, .6, kind)
        return
    full = kind in ("b", "b2")
    if full:                                                   # the pizzicato runs up and down
        for i, m in enumerate(_figure("r 0 1 2 t 2 1 0", v, root)):
            add("chords", t0 + i * .5, .5, m, (.68 if i % 4 == 0 else .52) + g(), kind)
    else:                                                      # oom-pah, with a skip
        for q in (1, 3) if not lastbar else (1, 2.5, 3):
            for i, m in enumerate(v):
                add("chords", t0 + q + i * .006, .5, m, .62 + g(), kind)
    add("bass", t0, .9, root, .82, kind)
    add("bass", t0 + 2, .9, fifth, .7, kind)
    if lastbar:
        add("bass", t0 + 3.5, .4, nroot + (1 if nroot < root else -1), .65, kind)
    for i, m in enumerate([v[-1], v[1], v[2], v[1]] if not full else [v[1], v[2], v[-1], v[2]]):
        add("arp", t0 + i + .5, .5, m + 12, .5 + g(), kind)
    for q in (0, 2):
        add("drums", t0 + q, .2, KICK, .55 + g(), kind)
    for q in range(8):
        add("drums", t0 + q / 2, .1, 70, (.5 if q % 2 else .34) + g(), kind)      # shaker
    if lastbar:                                                # wood blocks knock on the next door
        for q, k, x in ((2.5, 76, .5), (3, 76, .55), (3.5, 77, .65)):
            add("drums", t0 + q, .2, k, x, kind)
    else:
        for q in (1, 3):
            add("drums", t0 + q, .1, RIM, .5 + g(), kind)
    if full and t0 % 8 == 0:
        add("drums", t0, .5, 81, .4, kind)


WRITERS = {"toybox": _toybox, "broken": _broken, "citypop": _citypop, "cinematic": _cinematic}


# ---- playing and mixing ---------------------------------------------------------------------------

def _wow(x, amount):
    n = len(x)
    t = np.arange(n) / SR
    warp = np.arange(n) + amount * SR * (0.0007 * np.sin(2 * np.pi * .4 * t) + 0.00004 * np.sin(2 * np.pi * 6 * t))
    return np.stack([np.interp(warp, np.arange(n), x[:, c]) for c in (0, 1)], 1)


def song(seconds, name, rng, notes=None):
    """Composes (or takes notes=compose(...)), plays, mixes and masters one song: (n, 2) at TARGET LUFS, ending included."""
    if name not in STYLES:
        raise ValueError(f"{name} has no arrangement yet (choose from {', '.join(STYLES)})")
    st = STYLES[name]
    c = notes or compose(seconds, name, rng)
    bpm, end = c["bpm"], c["end"]
    tempo = [(0, bpm), (end - beats_per_bar(name), bpm), (end, bpm * (1 - st["rit"]))] if st["rit"] else [(0, bpm)]
    s = Stage(end + 32, tempo, hall=st["hall"], wet=st["wet"])
    s.total = s.PRE + seconds + 0.5
    n = int(s.total * SR)

    # section dynamics: level, then a bar of leaning into what comes next
    points = []
    db = lambda e: -4.0 * (1 - e)
    for (kind, at, ln, e), nxt in zip(c["sections"], c["sections"][1:] + [None]):
        points += [(at + .01, db(e))]
        if nxt:
            points += [(at + ln - 4, db(e)), (at + ln - .01, db(e) + .5 * (db(nxt[3]) - db(e)))]
    dyn = 10 ** (s.curve(points) / 20)[:n]

    duck = np.ones(n)
    for at, _, k, _ in c["score"].get("drums", []):
        if k == KICK and "duck" in st:                                        # makes room for the kick, smoothly
            i, m = int(float(s.at(at)) * SR), int(.22 * SR)
            t = np.arange(m) / SR
            seg = 1 - st["duck"] * np.minimum(1, t / .008) * np.exp(-t / .07)
            duck[i:i + m] = np.minimum(duck[i:i + m], seg[: max(0, n - i)])

    for layer, notes_ in c["score"].items():
        prog, level, pan, depth, width, lo, hi = st["parts"][layer]
        played = s.seconds(notes_)
        if layer == "drums":
            x = E.play(played, 0, n, kit=E.KITS[prog])
        else:
            x = E.play(played, E.GM.get(prog, prog), n)
        x = P.lp(P.hp(x, lo), hi)
        x *= 10 ** ((level - 24 - P.lufs(x)) / 20) * dyn[:, None]      # LUFS ignores the bars where a layer rests
        if layer != "drums":
            x *= duck[:, None]
        if st["wow"] and layer in ("chords", "lead"):
            x = _wow(x, st["wow"])
        mid, side = x.mean(1, keepdims=True), (x[:, :1] - x[:, 1:]) / 2 * width / .6      # Stage.put scales the side by .6
        s.put("mix", np.hstack([mid + side, mid - side]), pan, depth)
    # the whole file, tail included, is what gets measured and mastered
    dry, wet = s.dry["mix"], P.convolve(s.send["mix"], s.ir) * s.wet
    first = int((s.PRE - LEAD_IN) * SR)
    x = (dry + wet)[first: first + int(seconds * SR)]
    if "crackle" in st:                                      # the fire: a few soft snaps a second, never a hiss
        r = np.random.default_rng(len(x))
        snaps = np.zeros((len(x), 2))
        for at, p, g in zip(r.uniform(0, seconds, int(seconds * 4)), r.uniform(.2, .8, int(seconds * 4)), r.exponential(.4, int(seconds * 4))):
            E.place(snaps, r.standard_normal(40)[:, None] * E.env(40, .0001, .0005)[:, None] * [1 - p, p] * min(g, 1.5), at)
        x = x + P.lp(P.hp(snaps, 1200), 6000) * .05 * st["crackle"]
    fade = np.minimum(1, np.arange(len(x)) / (.005 * SR))
    k = int(min(1.8, seconds / 8) * SR)
    fade[-k:] = np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    x = x * fade[:, None]
    return P.master(x, TARGET, warm=.5, air=st["air"])


def render(path, music, ambience=None):
    """Writes a 16-bit WAV at the music's own level: engine.render would normalise its loudness away."""
    x = np.array(music)
    if ambience is not None:
        k = int(.4 * SR)
        a = ambience * np.minimum(1, np.minimum(np.arange(len(x)), np.arange(len(x))[::-1]) / k)
        x = x + np.stack([a, np.roll(a, 220)], 1)
    return E.write_pcm(path, x * min(1, .89 / (np.abs(x).max() or 1)))
