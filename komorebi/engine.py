"""komorebi: a small composer for short, warm background music, played on recorded instruments.

Twenty song styles (lo-fi, city pop, dream, rainy, nostalgic, jazz-hop, bossa, cyber, kalimba, cinematic,
lo-fi piano, folk, future funk, ambient, waltz, and the warm, simple ones: nukumori, ocarina, lullaby,
hearth, toybox). For each piece the notes are written fresh from a seed: voice-led chords, a pad or
strings, an arpeggio, a four-bar lead phrase (call, answer, call, landing) that walks the key's scale,
bass and drums. Harmony is kept clean: open voicings, no seconds low down, rootless or sixth chords
instead of a root rubbing against its major seventh, nothing ringing over a chord change.
The notes are played on a General MIDI SoundFont (GeneralUser GS by default, see scripts/fetch_soundfont.sh)
and mixed: stereo placement, a hall/room reverb, kick side-chain, a little tape wow, compression and
a limiter. Optional quiet ambiences (birds, rain drops, waves, wind, chimes, a train, the city, a
kitchen) use only sounds with a shape, never a steady buzz or hiss.

Everything is synthesised or played from the SoundFont here: the compositions are original.
"""
import glob
import importlib.util
import os
import sys
import wave

import numpy as np
from scipy.signal import fftconvolve, lfilter

SR = 44100
SOUNDFONT = os.environ.get("KOMOREBI_SOUNDFONT") or next(
    (p for p in (os.path.expanduser("~/.komorebi/soundfonts/GeneralUser-GS.sf2"),
                 os.path.expanduser("~/.wakeframe-tools/soundfonts/GeneralUser-GS.sf2")) if os.path.exists(p)),
    os.path.expanduser("~/.komorebi/soundfonts/GeneralUser-GS.sf2"))

# ---- building blocks --------------------------------------------------------------------------


def band(x, lo=None, hi=None):
    """FFT band-pass with soft edges (lo/hi in Hz)."""
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    mask = np.ones_like(f)
    if lo:
        mask *= 1 / (1 + (lo / np.maximum(f, 1)) ** 4)
    if hi:
        mask *= 1 / (1 + (f / hi) ** 4)
    return np.fft.irfft(spec * mask, len(x))


def lp(x, fc):
    a = np.exp(-2 * np.pi * fc / SR)
    return lfilter([1 - a], [1, -a], x, axis=0)


def hp(x, fc):
    return x - lp(x, fc)


def norm(x, rms):
    r = np.sqrt(np.mean(x ** 2)) or 1
    return x * (rms / r)


def env(n, attack, decay):
    t = np.arange(n) / SR
    return np.minimum(1, t / max(attack, 1e-4)) * np.exp(-t / decay)


def adsr(n, attack, release):
    e = np.ones(n)
    a, r = min(n, int(attack * SR)), min(n, int(release * SR))
    e[:a] = np.linspace(0, 1, a)
    e[n - r:] *= np.linspace(1, 0, r)
    return e


def place(out, sound, at):
    i = int(at * SR)
    if i >= len(out) or i < 0:
        return
    j = min(len(out), i + len(sound))
    out[i:j] += sound[: j - i]


def hz(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def tsec(n):
    return np.arange(n) / SR


def musicbox(f, n, rng, vel=0.7):
    """A small synthetic music-box ping, used by the wind-chime and kitchen ambiences."""
    t = tsec(n)
    out = sum(a * np.sin(2 * np.pi * min(f * r, 16000) * t) * np.exp(-t * d)
              for r, a, d in ((1, 1, 1.4), (2.756, 0.4, 4), (5.404, 0.18, 8), (8.933, 0.07, 14)))
    return out * adsr(n, 0.001, 0.05) * vel


bell = musicbox

# ---- the sampler --------------------------------------------------------------------------------

_TSF = None
_FONT = None


FONT_URL = "https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main"


def fetch_soundfont(path=None):
    """Downloads GeneralUser GS (~32 MB) and its licence from the author's repository, if missing."""
    import urllib.request
    path = path or SOUNDFONT
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"komorebi: downloading the GeneralUser GS SoundFont (~32 MB) to {os.path.dirname(path)} ...", file=sys.stderr)
    urllib.request.urlretrieve(f"{FONT_URL}/documentation/LICENSE.txt", os.path.join(os.path.dirname(path), "GeneralUser-GS-LICENSE.txt"))
    urllib.request.urlretrieve(f"{FONT_URL}/GeneralUser-GS.sf2", path + ".part")
    os.replace(path + ".part", path)
    return path


def _load():
    global _TSF, _FONT
    if _TSF is None:
        # Load the C extension directly: the package's Python wrapper needs Python 3.10+.
        spec_paths = [p for d in sys.path for p in glob.glob(os.path.join(d, "tinysoundfont", "_tinysoundfont*.*"))
                      if p.endswith((".so", ".pyd"))]
        if not spec_paths:
            raise RuntimeError("komorebi needs tinysoundfont: pip install --no-deps tinysoundfont (or run scripts/setup.sh)")
        spec = importlib.util.spec_from_file_location("tinysoundfont._tinysoundfont", spec_paths[0])
        _TSF = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_TSF)
        with open(fetch_soundfont(), "rb") as f:
            _FONT = f.read()
    return _TSF, _FONT


def play(notes, program, n, kit=None):
    """Renders [(start s, length s, midi key, velocity 0-1)] on one GM program (or drum kit). Returns (n, 2)."""
    tsf, font = _load()
    sf = tsf.SoundFont(font)
    sf.set_output(tsf.OutputMode.StereoInterleaved, SR, 0.0)
    sf.set_max_voices(96)
    sf.channel_set_preset_number(0, kit if kit is not None else program, kit is not None)
    events = []
    for i, (start, length, key, vel) in enumerate(notes):
        events.append((start, 1, key, vel))
        end = start + length
        # A later note on the same key takes over: don't let this one's release cut it short.
        if not any(k == key and start < s <= end for j, (s, _, k, _) in enumerate(notes) if j != i):
            events.append((end, 0, key, 0))
    events.sort(key=lambda e: (e[0], e[1]))
    out = np.zeros((n, 2), dtype=np.float32)
    pos = 0

    def render(upto):
        nonlocal pos
        if upto > pos:
            buf = bytearray((upto - pos) * 8)
            sf.render(memoryview(buf))
            out[pos:upto] = np.frombuffer(buf, dtype=np.float32).reshape(-1, 2)
            pos = upto

    for t, on, key, vel in events:
        render(min(n, max(0, int(t * SR))))
        if on:
            sf.channel_note_on(0, int(key), float(np.clip(vel, 0.05, 1)))
        else:
            sf.channel_note_off(0, int(key))
    render(n)
    return out.astype(float)


# GM programs in GeneralUser GS
GM = {"piano": 0, "tine": 4, "fmep": 5, "celeste": 8, "glock": 9, "musicbox": 10, "vibes": 11, "nylon": 24, "steel": 25,
      "jazzgtr": 26, "upright": 32, "finger": 33, "fretless": 35, "slap": 36, "synthbass": 38, "pizz": 45, "harp": 46,
      "strings": 48, "slowstrings": 49, "brass": 61, "synthbrass": 62, "sax": 65, "flute": 73, "whistle": 78,
      "square": 80, "saw": 81, "fantasia": 88, "warmpad": 89, "halo": 94, "kalimba": 108, "cello": 42, "clarinet": 71, "ocarina": 79}
KITS = {"standard": 0, "room": 8, "808": 25, "jazz": 32, "brush": 40}
KICK, RIM, SNARE, CLAP, HAT, PEDAL, OPENHAT, RIDE, TAMB, SHAKER = 36, 37, 38, 39, 42, 44, 46, 51, 54, 70

# ---- harmony ------------------------------------------------------------------------------------

NOTE = {n: i for i, n in enumerate(["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"])}
SHAPES = {"maj7": [0, 4, 7, 11], "m7": [0, 3, 7, 10], "7": [0, 4, 7, 10], "m9": [0, 3, 7, 10, 14], "maj9": [0, 4, 7, 11, 14],
          "6": [0, 4, 7, 9], "m6": [0, 3, 7, 9], "add9": [0, 4, 7, 14], "m": [0, 3, 7], "": [0, 4, 7], "sus2": [0, 2, 7]}
SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10], "dorian": [0, 2, 3, 5, 7, 9, 10]}
PROGRESSIONS = {
    "soft": ("C", "major", [("F", "maj7"), ("E", "m7"), ("D", "m7"), ("C", "maj7")]),
    "sunny": ("C", "major", [("C", "maj9"), ("A", "m7"), ("D", "m7"), ("G", "7")]),
    "nostalgic": ("A", "major", [("D", "maj7"), ("C#", "m7"), ("B", "m7"), ("A", "maj7")]),
    "blue": ("A", "minor", [("A", "m9"), ("F", "maj7"), ("D", "m9"), ("E", "m7")]),
    "glossy": ("E", "major", [("E", "maj7"), ("C#", "m7"), ("F#", "m7"), ("B", "7")]),
    "float": ("D", "major", [("D", "maj9"), ("G", "maj7"), ("B", "m9"), ("G", "maj9")]),
    "jazzy": ("C", "major", [("D", "m9"), ("G", "7"), ("C", "maj9"), ("A", "7")]),
    "bossa": ("F", "major", [("F", "maj7"), ("G", "m7"), ("A", "m7"), ("D", "7")]),
    "neon": ("A", "minor", [("A", "m7"), ("F", "maj7"), ("C", "maj7"), ("G", "")]),
    "meadow": ("G", "major", [("G", "maj7"), ("C", "maj9"), ("E", "m7"), ("D", "")]),
    "cinematic": ("C", "major", [("C", "add9"), ("E", "m7"), ("A", "m9"), ("F", "maj9")]),
    "folk": ("G", "major", [("G", ""), ("D", ""), ("E", "m"), ("C", "add9")]),
    "funk": ("D", "dorian", [("D", "m9"), ("G", "7"), ("D", "m9"), ("A", "m7")]),
    "ambient": ("E", "major", [("E", "add9"), ("C#", "m7"), ("A", "maj9"), ("B", "sus2")]),
    "waltz": ("D", "major", [("D", ""), ("B", "m"), ("G", "maj7"), ("A", "7")]),
    # the warm ones: a bright progression that turns wistful on the borrowed minor four
    "nukumori": ("C", "major", [("C", "add9"), ("A", "m7"), ("F", "maj7"), ("F", "m6")]),
    "hearth": ("G", "major", [("G", ""), ("B", "m"), ("C", "maj7"), ("C", "m6")]),
    "lullaby": ("F", "major", [("F", "maj7"), ("D", "m7"), ("A#", "maj7"), ("A#", "m6")]),
}

# One entry per song: tempo, chords and how they are played, which instruments, bass and drum style, mix.
SONGS = {
    "sunrise":    dict(plain=True, bpm=(80, 86), prog="soft", comp="block", chord="tine", lead="celeste", arp="steel", arp_rate=2, pad="warmpad", bass="root", bass_i="finger", drums="lofi", kit="room", rev=(1.6, 0.22), tone=9000, wow=1, crackle=1),
    "citypop":    dict(bpm=(94, 100), prog="glossy", comp="stab", chord="fmep", lead="sax", arp="glock", arp_rate=2, pad="strings", bass="octave", bass_i="slap", drums="bright", kit="standard", rev=(1.4, 0.2), tone=14000, wow=0, crackle=0),
    "dream":      dict(bpm=(66, 72), prog="float", comp="pad", chord="halo", lead="flute", arp="harp", arp_rate=4, pad="fantasia", bass="sustain", bass_i="fretless", drums="soft", kit="brush", rev=(3.2, 0.36), tone=12000, wow=1, crackle=0),
    "rainy":      dict(bpm=(72, 78), prog="blue", comp="block", chord="tine", lead="flute", arp="nylon", arp_rate=1, pad="slowstrings", bass="root", bass_i="fretless", drums="lofi", kit="room", rev=(2.4, 0.3), tone=8000, wow=1, crackle=1),
    "nostalgic":  dict(plain=True, bpm=(82, 88), prog="nostalgic", comp="strum", chord="steel", lead="whistle", arp="glock", arp_rate=1, pad="warmpad", bass="root", bass_i="upright", drums="lofi", kit="room", rev=(1.6, 0.22), tone=10000, wow=1, crackle=1),
    "jazzhop":    dict(bpm=(84, 90), prog="jazzy", comp="block", chord="tine", lead="vibes", arp="jazzgtr", arp_rate=1, pad=None, bass="walk", bass_i="upright", drums="jazz", kit="jazz", rev=(1.5, 0.24), tone=9000, wow=1, crackle=1, swing=0.64),
    "bossa":      dict(bpm=(112, 124), prog="bossa", comp="bossa", chord="nylon", lead="flute", arp=None, arp_rate=1, pad="slowstrings", bass="bossa", bass_i="upright", drums="bossa", kit="brush", rev=(1.3, 0.2), tone=12000, wow=0, crackle=0),
    "cyber":      dict(bpm=(88, 94), prog="neon", comp="pad", chord="warmpad", lead="square", arp="saw", arp_rate=4, pad="halo", bass="octave", bass_i="synthbass", drums="bright", kit="808", rev=(2.2, 0.28), tone=13000, wow=0, crackle=0),
    "kalimba":    dict(plain=True, bpm=(74, 80), prog="meadow", comp="pad", chord="warmpad", lead="kalimba", arp="kalimba", arp_rate=2, pad=None, bass="root", bass_i="upright", drums="soft", kit="brush", rev=(1.8, 0.25), tone=12000, wow=0, crackle=0),
    "cinematic":  dict(plain=True, bpm=(62, 68), prog="cinematic", comp="piano", chord="piano", lead="piano", arp="harp", arp_rate=2, pad="slowstrings", bass="sustain", bass_i="cello", drums="none", kit=None, rev=(3.5, 0.34), tone=14000, wow=0, crackle=0),
    "lofipiano":  dict(plain=True, bpm=(72, 78), prog="soft", comp="piano", chord="piano", lead="piano", arp=None, arp_rate=1, pad="warmpad", bass="root", bass_i="upright", drums="lofi", kit="room", rev=(2.0, 0.26), tone=7000, wow=2, crackle=2),
    "folk":       dict(plain=True, bpm=(92, 100), prog="folk", comp="pick", chord="steel", lead="glock", arp=None, arp_rate=1, pad=None, bass="folk", bass_i="upright", drums="folk", kit="brush", rev=(1.4, 0.2), tone=13000, wow=0, crackle=0),
    "futurefunk": dict(bpm=(114, 120), prog="funk", comp="chop", chord="fmep", lead="synthbrass", arp="glock", arp_rate=2, pad="strings", bass="octave", bass_i="slap", drums="four", kit="standard", rev=(1.3, 0.18), tone=15000, wow=0, crackle=0),
    "ambient":    dict(plain=True, bpm=(56, 62), prog="ambient", comp="sparse", chord="piano", lead="celeste", arp=None, arp_rate=1, pad="halo", bass="sustain", bass_i="cello", drums="none", kit=None, rev=(4.5, 0.42), tone=13000, wow=0, crackle=0),
    "nukumori":       dict(plain=True, bpm=(76, 82), prog="nukumori", comp="broken", chord="piano", lead="musicbox", arp=None, arp_rate=1, pad="warmpad", bass="sustain", bass_i="cello", drums="none", kit=None, rev=(1.9, 0.27), tone=8500, wow=1, crackle=0, counter=False),
    "ocarina":    dict(plain=True, bpm=(84, 90), prog="hearth", comp="broken", chord="harp", lead="ocarina", arp=None, arp_rate=1, pad="slowstrings", bass="sustain", bass_i="cello", drums="none", kit=None, rev=(2.2, 0.3), tone=9000, wow=1, crackle=0, counter=False),
    "lullaby":    dict(plain=True, bpm=(96, 104), prog="lullaby", comp="broken", chord="piano", lead="celeste", arp=None, arp_rate=1, pad="slowstrings", bass="waltz", bass_i="cello", drums="none", kit=None, rev=(2.0, 0.3), tone=8500, wow=1, crackle=0, bpb=3, counter=False),
    "hearth":     dict(plain=True, bpm=(68, 74), prog="hearth", comp="broken", chord="piano", lead="piano", arp=None, arp_rate=1, pad="slowstrings", bass="sustain", bass_i="cello", drums="none", kit=None, rev=(2.2, 0.28), tone=8000, wow=1, crackle=1, counter=False),
    "toybox":     dict(plain=True, bpm=(100, 108), prog="sunny", comp="stab", chord="pizz", lead="musicbox", arp="celeste", arp_rate=2, pad=None, bass="folk", bass_i="upright", drums="folk", kit="brush", rev=(1.6, 0.22), tone=11000, wow=0, crackle=0, counter=False),
    "waltz":      dict(plain=True, bpm=(132, 144), prog="waltz", comp="waltz", chord="pizz", lead="musicbox", arp=None, arp_rate=1, pad="slowstrings", bass="waltz", bass_i="cello", drums="waltz", kit="brush", rev=(2.2, 0.3), tone=13000, wow=1, crackle=1, bpb=3),
}
RHYTHMS4 = [[(0, 1.5), (1.5, 0.5), (2, 1), (3, 1)], [(0.5, 0.5), (1, 1), (2, 0.5), (2.5, 1.5)], [(0, 1), (1, 0.5), (1.5, 0.5), (2, 2)],
            [(0, 2), (2.5, 0.5), (3, 1)], [(0, 0.5), (0.5, 0.5), (1, 1), (2.5, 1.5)]]
RHYTHMS3 = [[(0, 2), (2, 1)], [(0, 1), (1, 1), (2, 1)], [(0, 1.5), (1.5, 0.5), (2, 1)]]
# layer: (pan -1..1, reverb send, ducked by the kick, level)
LAYERS = {"chords": (-0.2, 0.25, True, 0.22), "pad": (0.0, 0.45, True, 0.08), "arp": (0.35, 0.3, True, 0.09),
          "lead": (0.1, 0.3, True, 0.17), "counter": (-0.4, 0.35, True, 0.06), "bass": (0.0, 0.04, True, 0.24),
          "drums": (0.0, 0.1, False, 0.28)}


def voicing(root, kind, shift, prev):
    """At most four chord tones between E3 and E5, spaced so nothing rubs: no seconds below middle C,
    no clusters anywhere; the bass plays the root, so a five-note chord drops it. Among the clean
    voicings, the one that moves least from the previous chord wins."""
    import itertools
    shape = SHAPES[kind]
    pcs = [(NOTE[root] + shift + i) % 12 for i in shape]
    if len(pcs) > 4 or 11 in shape:
        pcs = pcs[1:]  # drop the root: the bass has it, and a root next to its major seventh rubs
    best, score = None, 1e9
    for octs in itertools.product(*[[p + 12 * o for o in range(4, 7) if 52 <= p + 12 * o <= 76] for p in pcs]):
        cand = sorted(octs)
        gaps = [b - a for a, b in zip(cand, cand[1:])]
        if any(g == 0 for g in gaps) or cand[-1] - cand[0] > 19:
            continue
        rub = sum((g <= 2) * (8 if a < 62 else 3) for a, g in zip(cand, gaps))
        rub += sum(10 for i, a in enumerate(cand) for b in cand[i + 1:] if b - a in (1, 11, 13))
        move = sum(abs(a - b) for a, b in zip(cand, prev)) if prev else abs(cand[0] - 57) + abs(cand[-1] - 69)
        if rub + move < score:
            best, score = cand, rub + move
    if best is None or score >= 10:  # every spacing rubs (a minor ninth's third against its ninth): play the seventh chord
        return voicing(root, {"m9": "m7", "maj9": "maj7"}.get(kind, ""), shift, prev) if kind in ("m9", "maj9") else best
    return best


def scale_notes(key, mode, shift, lo, hi):
    root = NOTE[key] + shift
    return [m for m in range(lo, hi + 1) if (m - root) % 12 in SCALES[mode]]


# The warm, simple songs swap major sevenths for sixths: the same colour without the rub.
PLAIN = {"maj7": "6", "maj9": "add9"}


def compose(seconds, name, rng, beat=None, start=None):
    """The notes of one song: {layer: [(start, length, key, velocity)]} plus the kick times.
    beat (s) and start (the chord the song opens on) are random unless given."""
    s = SONGS[name]
    bpb = s.get("bpb", 4)
    tempo = 60 / rng.uniform(*s["bpm"])
    beat = beat or tempo
    bar = bpb * beat
    key, mode, prog = PROGRESSIONS[s["prog"]]
    shift = int(rng.integers(-2, 3))
    first = int(rng.integers(0, len(prog)))
    start = first if start is None else start
    swing = s.get("swing", 0.58 if s["drums"] in ("lofi", "jazz") else 0.5)
    melody_scale = scale_notes(key, mode, shift, 67, 89)
    rhythms = RHYTHMS3 if bpb == 3 else RHYTHMS4
    ra, rb = rng.choice(len(rhythms), 2, replace=False)
    shapes = [[0, 1, 1, -1, 1], [0, -1, -1, 2, -1], [0, 2, -1, -1, 1], [0, 1, 2, -2, -1], [0, -2, 1, 1, 1], [0, 0, 1, -1, -1]]
    sa, sb = rng.choice(len(shapes), 2, replace=False)
    motif_a = (rhythms[ra], shapes[sa])
    motif_b = (rhythms[rb], shapes[sb])
    score = {k: [] for k in LAYERS}
    kicks = []
    human = lambda: rng.normal(0, 0.007)
    vel = lambda lo=0.6, hi=0.9: rng.uniform(lo, hi)
    bar_end = [0.0]

    def add(layer, at, ln, k, v):
        if layer in ("chords", "pad", "arp", "counter"):  # nothing rings over into the next chord
            ln = min(ln, bar_end[0] + 0.03 - at)
        if ln > 0.02:
            score[layer].append((max(0, at), ln, k, v))
    prev, last_note = None, melody_scale[len(melody_scale) // 2]
    b = 0
    while b * bar < seconds:
        root, kind = prog[(start + b) % len(prog)]
        if s.get("plain"):
            kind = PLAIN.get(kind, kind)
        v = voicing(root, kind, shift, prev)
        prev = v
        rootm = 36 + (NOTE[root] + shift) % 12
        five = rootm + 7
        t0 = b * bar
        bar_end[0] = t0 + bar
        comp = s["comp"]
        if comp == "block":
            for i, m in enumerate(v):
                add("chords", t0 + i * 0.014 + human(), bar * 0.95, m, vel(0.5, 0.7))
            if rng.random() < 0.7:
                for i, m in enumerate(v[1:]):
                    add("chords", t0 + (bpb - 1.5) * beat + i * 0.01, beat * 1.2, m + 12, vel(0.3, 0.45))
        elif comp == "stab":
            for q in (0, 1.5, 2.5, 3.5):
                for i, m in enumerate(v):
                    add("chords", t0 + q * beat + i * 0.006, beat * 0.6, m, vel(0.55, 0.8))
        elif comp == "chop":
            for q in range(16):
                if q % 4 in (0, 3) or rng.random() < 0.3:
                    for m in v:
                        add("chords", t0 + q * beat / 4, beat * 0.2, m, vel(0.55, 0.85))
        elif comp == "strum":
            for q, down in ((0, 1), (1, 1), (1.5, 0), (2.5, 0), (3, 1), (3.5, 0)):
                order = v if down else v[::-1]
                for i, m in enumerate(order):
                    add("chords", t0 + q * beat + i * 0.012 + human(), beat * 1.4, m, vel(0.5, 0.75) * (1 if down else 0.75))
        elif comp == "bossa":
            for q in (0, 1, 1.5, 2.5, 3, 3.5):
                for i, m in enumerate(v[1:]):
                    add("chords", t0 + q * beat + i * 0.006, beat * 0.9, m, vel(0.45, 0.7))
        elif comp == "pick":
            add("chords", t0, bar, rootm + 12, 0.75)
            for i, p in enumerate([0, 2, 1, 3, 0, 2, 1, 3]):
                m = v[min(p, len(v) - 1)] + (12 if p == 3 else 0)
                add("chords", t0 + i * beat / 2 + human(), beat * 1.6, m, vel(0.45, 0.7))
        elif comp == "piano":
            add("chords", t0, bar * 1.2, rootm + 12, 0.6)
            for i, m in enumerate(v):
                add("chords", t0 + 0.03 + i * 0.022 + human(), bar * 1.2, m, vel(0.35, 0.55))
        elif comp == "sparse":
            for q in sorted(rng.choice(np.arange(0, bpb, 0.5), 3, replace=False)):
                add("chords", t0 + q * beat, bar * 1.5, int(rng.choice(v)) + 12, vel(0.3, 0.5))
        elif comp == "waltz":
            for q in (1, 2):
                for i, m in enumerate(v):
                    add("chords", t0 + q * beat + i * 0.005, beat * 0.8, m, vel(0.5, 0.7))
        elif comp == "broken":  # a soft broken-chord accompaniment, low root then the chord rocking above
            step = beat / 2
            order = [rootm + 12, v[0], v[1], v[2], v[-1], v[2], v[1], v[0]][: int(bpb * 2)]
            for i, m in enumerate(order):
                add("chords", t0 + i * step + human(), step * 2.2, m, vel(0.32, 0.45) * (1.2 if i == 0 else 1))
        elif comp == "pad":
            for m in v:
                add("chords", t0, bar * 1.02, m + 12, 0.55)
        if s["pad"]:
            for m in v[:4]:
                add("pad", t0, bar * 1.02, m, 0.5)
        if s["arp"]:
            steps = int(bpb * s["arp_rate"])
            seq = v + [m + 12 for m in v[1:3]]
            seq = seq + seq[-2:0:-1]
            for i in range(steps):
                add("arp", t0 + i * beat / s["arp_rate"] + human(), beat / s["arp_rate"] * 1.5, seq[i % len(seq)] + 12, vel(0.4, 0.65))
        # lead: a four-bar phrase (call, answer, call again, landing). Each bar replays its motif's
        # rhythm and scale steps from a chord tone, so the tune is something you could hum.
        chord_pcs = {m % 12 for m in v}
        part = b % 4
        rh, steps = (motif_a if part in (0, 2) else motif_b)
        anchor = min((m for m in melody_scale if m % 12 in chord_pcs), key=lambda m: abs(m - (last_note + (2 if part == 2 else 0))))
        idx = melody_scale.index(anchor)
        for j, ((off, ln), st) in enumerate(zip(rh, steps)):
            idx = int(np.clip(idx + st, 0, len(melody_scale) - 1))
            note = melody_scale[idx]
            rubs = any((note - p) % 12 in (1, 11) for p in chord_pcs if (note - p) % 12 == 1)
            if (ln >= 1 or rubs) and note % 12 not in chord_pcs:
                note = min((m for m in melody_scale if m % 12 in chord_pcs), key=lambda m: abs(m - note))
                idx = melody_scale.index(note)
            if j == len(rh) - 1 and part in (1, 3):  # phrase ends rest on a chord tone (the root at the very end)
                pool = [m for m in melody_scale if (m % 12 == (NOTE[root] + shift) % 12) or (part == 1 and m % 12 in chord_pcs)]
                note = min(pool, key=lambda m: abs(m - note))
                ln = max(ln, 1.5)
            last_note = note
            arc = 0.85 + 0.15 * np.sin(np.pi * (part + off / bpb) / 4)  # a gentle swell across the phrase
            add("lead", t0 + off * beat + human(), ln * beat * 0.95, note, vel(0.6, 0.8) * arc)
        if part in (1, 3) and s.get("counter", True):
            add("counter", t0 + (bpb - 2) * beat, 2 * beat, v[-1], 0.4)
        style = s["bass"]
        if style == "root":
            add("bass", t0, 2.4 * beat, rootm, 0.85)
            add("bass", t0 + 2.5 * beat, 1.3 * beat, five - 12 if five > 43 else five, 0.7)
        elif style == "octave":
            for i in range(8):
                add("bass", t0 + i * beat / 2, beat * 0.4, rootm + (12 if i % 2 else 0), 0.8)
        elif style == "walk":
            nxt = 36 + (NOTE[prog[(start + b + 1) % len(prog)][0]] + shift) % 12
            for i, m in enumerate([rootm, rootm + (3 if "m" in kind else 4), five, nxt + (1 if rng.random() < 0.5 else -1)]):
                add("bass", t0 + i * beat, beat * 0.92, m, 0.8)
        elif style == "bossa":
            for q, m in ((0, rootm), (1.5, five - 12), (2, rootm), (3.5, five - 12)):
                add("bass", t0 + q * beat, beat * 1.1, m, 0.8)
        elif style == "folk":
            add("bass", t0, 1.9 * beat, rootm, 0.75)
            add("bass", t0 + 2 * beat, 1.9 * beat, five - 12, 0.65)
        elif style == "waltz":
            add("bass", t0, beat * 1.4, rootm, 0.85)
        else:
            add("bass", t0, bar * 1.02, rootm, 0.55)
        # drums (GM drum keys)
        style = s["drums"]
        for q in range(bpb):
            at = t0 + q * beat
            if style == "none":
                continue
            if style == "lofi":
                if q in (0, 2) or (q == 3 and rng.random() < 0.35):
                    k = at + (beat * 0.75 if q == 3 else 0)
                    add("drums", k, 0.2, KICK, vel(0.8, 0.95))
                    kicks.append(k)
                if q in (1, 3):
                    add("drums", at + abs(human()), 0.2, SNARE, vel(0.6, 0.8))
                for sub in (0, swing):
                    add("drums", at + sub * beat, 0.1, HAT, vel(0.3, 0.55))
            elif style == "bright":
                if q in (0, 2) or (q == 1 and rng.random() < 0.3):
                    k = at + (beat * 0.5 if q == 1 else 0)
                    add("drums", k, 0.2, KICK, 0.9)
                    kicks.append(k)
                if q in (1, 3):
                    add("drums", at, 0.2, SNARE, 0.8)
                    add("drums", at, 0.2, CLAP, 0.55)
                for sub in (0, 0.5):
                    add("drums", at + sub * beat, 0.1, OPENHAT if (q == 3 and sub) else HAT, vel(0.4, 0.65))
            elif style == "four":
                add("drums", at, 0.2, KICK, 0.9)
                kicks.append(at)
                if q in (1, 3):
                    add("drums", at, 0.2, CLAP, 0.8)
                add("drums", at + beat / 2, 0.2, OPENHAT, 0.55)
                add("drums", at + beat / 4, 0.1, HAT, 0.35)
            elif style == "jazz":
                if q in (0, 2):
                    add("drums", at, 0.2, KICK, 0.4)
                    kicks.append(at)
                for sub in (0, swing):
                    add("drums", at + sub * beat, 0.3, RIDE, vel(0.35, 0.55))
                if q in (1, 3):
                    add("drums", at, 0.1, PEDAL, 0.5)
                    add("drums", at, 0.2, RIM, 0.35)
            elif style == "bossa":
                if q in (0, 2):
                    add("drums", at, 0.2, KICK, 0.5)
                    kicks.append(at)
                add("drums", at + {0: 0, 1: 0.5, 2: 0.5, 3: 0}[q] * beat, 0.1, RIM, 0.55)
                for sub in (0, 0.5):
                    add("drums", at + sub * beat, 0.1, SHAKER, vel(0.4, 0.6))
            elif style == "folk":
                if q in (0, 2):
                    add("drums", at, 0.2, KICK, 0.55)
                    kicks.append(at)
                if q in (1, 3):
                    add("drums", at, 0.1, RIM, 0.5)
                for sub in (0, 0.5):
                    add("drums", at + sub * beat, 0.1, SHAKER, vel(0.4, 0.6))
            elif style == "soft":
                if q == 0:
                    add("drums", at, 0.2, KICK, 0.5)
                    kicks.append(at)
                add("drums", at + beat / 2, 0.1, SHAKER, vel(0.35, 0.55))
            elif style == "waltz":
                if q == 0:
                    add("drums", at, 0.2, KICK, 0.45)
                    kicks.append(at)
                else:
                    add("drums", at, 0.1, SHAKER, 0.45)
        b += 1
    return score, kicks


def reverb_ir(seconds, rng):
    n = int(seconds * SR)
    t = tsec(n)
    irs = []
    for _ in range(2):
        tail = rng.standard_normal(n) * np.exp(-6.9 * t / seconds)
        tail = lp(tail, 6500) * (1 - np.exp(-t * 60))
        early = np.zeros(n)
        for d in rng.uniform(0.008, 0.06, 6):
            early[int(d * SR)] += rng.uniform(0.3, 0.7) * (1 if rng.random() < 0.5 else -1)
        ir = np.concatenate([np.zeros(int(0.02 * SR)), early * 0.5 + tail])
        irs.append(ir / np.sqrt(np.sum(ir ** 2)))
    return irs


def song(seconds, name, rng, notes=None, tape=True):
    """Composes (or takes notes=(score, kicks)), plays and mixes one song. tape=False leaves out the
    wow and crackle. Returns (n, 2)."""
    s = SONGS[name]
    n = int(seconds * SR)
    score, kicks = notes or compose(seconds, name, rng)
    programs = {"chords": s["chord"], "pad": s["pad"], "arp": s["arp"], "lead": s["lead"], "counter": s["lead"], "bass": s["bass_i"]}
    t = tsec(n)
    duck = np.ones(n)
    for k in kicks:  # the lo-fi pump: everything but the drums dips with each kick
        i = int(k * SR)
        m = min(n - i, int(0.3 * SR))
        if m > 0:
            duck[i:i + m] = np.minimum(duck[i:i + m], 1 - 0.3 * np.exp(-tsec(m) * 9))
    mix, send = np.zeros((n, 2)), np.zeros(n)
    for layer, notes in score.items():
        if not notes:
            continue
        if layer == "drums":
            if s["kit"] is None:
                continue
            x = play(notes, 0, n, kit=KITS[s["kit"]])
        else:
            if not programs[layer]:
                continue
            x = play(notes, GM[programs[layer]], n)
        if not np.any(x):
            continue
        pan, rev, ducked, level = LAYERS[layer]
        x = norm(x, 1) * level
        if layer == "bass":
            x = lp(x, 900)
        if ducked and kicks:
            x *= duck[:, None]
        p = (pan + 1) * np.pi / 4  # constant-power balance
        x[:, 0] *= np.cos(p) * 1.414
        x[:, 1] *= np.sin(p) * 1.414
        mix += x
        send += x.mean(1) * rev
    rt, wet = s["rev"]
    irl, irr = reverb_ir(rt, rng)
    mix[:, 0] += fftconvolve(send, irl)[:n] * wet * 1.5
    mix[:, 1] += fftconvolve(send, irr)[:n] * wet * 1.5
    mix = hp(mix, 30)
    mix = lp(lp(mix, s["tone"]), s["tone"] * 1.3)
    if s["wow"] and tape:  # tape: a slow wow and a faster flutter
        warp = t * SR + s["wow"] * (0.0007 * SR * np.sin(2 * np.pi * 0.4 * t) + 0.00004 * SR * np.sin(2 * np.pi * 6 * t))
        mix = np.stack([np.interp(warp, np.arange(n), mix[:, c]) for c in (0, 1)], 1)
    if s["crackle"] and tape:
        crackle = np.zeros(n)
        for at in rng.uniform(0, seconds, int(seconds * 7 * s["crackle"])):
            place(crackle, rng.standard_normal(30) * env(30, 0.0001, 0.0005), at)
        crackle = band(crackle, 1500, 6000) * 0.02 * s["crackle"]
        mix[:, 0] += crackle
        mix[:, 1] += np.roll(crackle, 50)
    # glue compression, then a gentle saturation
    mono = mix.mean(1)
    level = np.sqrt(np.convolve(mono ** 2, np.ones(2205) / 2205, mode="same")) + 1e-6
    gain = np.minimum(1, (np.percentile(level, 70) / level) ** 0.3)
    mix *= np.convolve(gain, np.ones(882) / 882, mode="same")[:, None]
    mix /= np.abs(mix).max() or 1
    mix = np.tanh(mix * 1.1) / np.tanh(1.1)
    return mix * 0.12 / (np.sqrt(np.mean(mix.mean(1) ** 2)) or 1)


# ---- ambience (quiet, and only sounds with a shape) --------------------------------------------


def chirps(seconds, rng, rate=1.0):
    n = int(seconds * SR)
    out = np.zeros(n)
    for _ in range(int(seconds * rate * rng.uniform(0.6, 1.0))):
        at, base = rng.uniform(0, seconds), rng.uniform(2600, 4200)
        for k in range(int(rng.integers(2, 5))):
            m = int(rng.uniform(0.05, 0.11) * SR)
            t = tsec(m)
            f = base * (1 + 0.2 * np.sin(2 * np.pi * rng.uniform(20, 35) * t)) * (1 + rng.uniform(-0.25, 0.25) * t / t[-1])
            place(out, np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / t[-1]) ** 2, at + k * rng.uniform(0.1, 0.18))
    return out


def birds(seconds, rng):
    return norm(chirps(seconds, rng), 0.012)


def rain(seconds, rng):
    n = int(seconds * SR)
    drops = np.zeros(n)
    for at in rng.uniform(0, seconds, int(seconds * 35)):
        m = int(rng.uniform(0.004, 0.012) * SR)
        place(drops, np.sin(2 * np.pi * rng.uniform(900, 2200) * tsec(m)) * env(m, 0.0005, 0.003) * rng.uniform(0.3, 1), at)
    return norm(drops, 0.012) + norm(band(rng.standard_normal(n), 100, 900), 0.005)


def waves(seconds, rng):
    n = int(seconds * SR)
    t = tsec(n)
    swell = np.clip(np.sin(2 * np.pi * t / rng.uniform(5, 7) + rng.uniform(0, 6)), 0, 1) ** 2
    return norm(band(rng.standard_normal(n), 80, 1000) * swell, 0.016)


def wind(seconds, rng):
    n = int(seconds * SR)
    t = tsec(n)
    gust = np.clip(0.5 + 0.5 * np.sin(2 * np.pi * t / 4.3) * np.sin(2 * np.pi * t / 2.9 + 1), 0, 1)
    return norm(band(rng.standard_normal(n), 150, 600) * gust, 0.01)


def chimes(seconds, rng):
    """Summer: a glass wind chime now and then, and a few birds."""
    n = int(seconds * SR)
    out = np.zeros(n)
    for at in rng.uniform(0, seconds, int(seconds * 0.8)):
        place(out, bell(hz(rng.choice([84, 86, 88, 91, 93])), int(1.5 * SR), rng), at)
    return norm(out, 0.01) + birds(seconds, rng) * 0.6


def train(seconds, rng):
    n = int(seconds * SR)
    clack = np.zeros(n)
    at = rng.uniform(0, 0.5)
    while at < seconds:
        for d in (0, 0.13):
            place(clack, band(rng.standard_normal(3000), 80, 700) * env(3000, 0.001, 0.02), at + d)
        at += rng.uniform(0.9, 1.1)
    return norm(clack, 0.012) + norm(band(rng.standard_normal(n), 40, 200), 0.006)


def city(seconds, rng):
    n = int(seconds * SR)
    t = tsec(n)
    out = np.zeros(n)
    for _ in range(2):  # distant cars passing
        c, w = rng.uniform(0, seconds), rng.uniform(1.2, 2.2)
        out += band(rng.standard_normal(n), 150, 900) * np.exp(-((t - c) / w) ** 2)
    return norm(out, 0.01) + birds(seconds, rng) * 0.4


def kitchen(seconds, rng):
    """A spoon on a cup, a pan set down: a few clinks over the birds."""
    n = int(seconds * SR)
    out = np.zeros(n)
    for at in rng.uniform(0, seconds, int(seconds * 0.5)):
        place(out, bell(hz(rng.choice([88, 91, 95])), int(0.4 * SR), rng) * env(int(0.4 * SR), 0.001, 0.08), at)
    return norm(out, 0.008) + birds(seconds, rng) * 0.6


def silence(seconds, rng):
    return np.zeros(int(seconds * SR))


AMBIENCES = {"birds": birds, "rain": rain, "waves": waves, "wind": wind, "chimes": chimes, "train": train,
             "city": city, "kitchen": kitchen, "none": silence}

# First match wins: what the picture is about -> its ambience, and which song.


def render(path, music, ambience):
    """music: (n, 2) stereo; ambience: mono, laid a few samples apart on each side for width."""
    n = len(music)
    left = music[:, 0] + ambience
    right = music[:, 1] + np.roll(ambience, 220)
    fade = np.ones(n)
    fi, fo = int(0.4 * SR), int(1.2 * SR)
    fade[:fi] = np.linspace(0, 1, fi) ** 2
    fade[-fo:] = np.linspace(1, 0, fo) ** 1.5
    st = np.stack([left, right], 1) * fade[:, None]
    st *= 0.89 / (np.abs(st).max() or 1)  # peak about -1 dBFS
    pcm = (st.clip(-1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path


# Hand-picked for each anime-* picture (id without "anime-"): (song, ambience). Pictures not listed
# fall back to tune_for / SCENE.
# ---- alarm tones ---------------------------------------------------------------------------------

# The warm songs as alarm tones: (song, seed). Each loop is whole four-bar phrases opening on the
# progression's first chord, so the end (the borrowed minor four, or the dominant) leads back into the top.
ALARM_TONES = [("nukumori", 3), ("hearth", 5), ("lullaby", 2), ("ocarina", 4), ("toybox", 6), ("sunrise", 1)]
IOS_MAX = 29.4   # AlarmKit/notification sounds longer than 30 s fall back to the default sound
SWELL = 20.0     # seconds from quiet (-15 dB) to full level


def alarm_loop(name, bars, beat, seed):
    """A seamless loop of `bars` bars: the notes are repeated three times, played and mixed as one,
    and the middle copy is kept, so its start already carries the previous pass's release and reverb
    and its end runs straight into its own start. No tape wow, no crackle, no ambience. Returns (n, 2)."""
    period = bars * SONGS[name].get("bpb", 4) * beat
    rng = np.random.default_rng(seed)
    score, kicks = compose(period, name, rng, beat=beat, start=0)
    score = {k: [(a + i * period, ln, m, v) for i in range(3) for a, ln, m, v in notes] for k, notes in score.items()}
    kicks = [k + i * period for i in range(3) for k in kicks]
    mix = song(3 * period, name, rng, notes=(score, kicks), tape=False)
    n = int(round(period * SR))
    return mix[n:2 * n]


def swell(n):
    """Gain for the first SWELL seconds: -15 dB rising to 0 dB along a smooth S curve."""
    x = np.clip(tsec(n) / SWELL, 0, 1)
    return 10 ** (-15 * (1 - x * x * (3 - 2 * x)) / 20)


def write_pcm(path, x, rate=SR):
    x = np.atleast_2d(x.T).T
    pcm = (x.clip(-1, 1) * 32767).round().astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return path


def alarm_tones(out, prefix="komorebi"):
    """Writes the alarm tones under out/: master/ (44.1 kHz stereo WAV loops), android/ (Ogg Vorbis
    loops for res/raw, 30-45 s; the app swells the volume), ios/ (16-bit PCM CAF, mono 22.05 kHz,
    under 29.5 s for AlarmKit, full level), ios-swell/ (the same with the swell baked in, an option)
    and preview/ (what a minute of ringing sounds like on each)."""
    import subprocess
    import soundfile
    from scipy.signal import resample_poly
    for sub in ("master", "android", "ios", "ios-swell", "preview"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
        for f in os.listdir(os.path.join(out, sub)):
            os.remove(os.path.join(out, sub, f))
    rows = []
    for name, seed in ALARM_TONES:
        s = SONGS[name]
        bpb = s.get("bpb", 4)
        beat = 60 / np.mean(s["bpm"])
        bar = bpb * beat
        ios_bars = max(b for b in range(4, 64, 4) if b * bar <= IOS_MAX)
        android_bars = min(b for b in range(4, 64, 4) if b * bar >= 30)
        for kind, bars in (("android", android_bars), ("ios", ios_bars)):
            x = alarm_loop(name, bars, beat, seed)
            x *= 0.89 / np.abs(x).max()  # peak about -1 dBFS
            seconds = len(x) / SR
            if kind == "android":
                write_pcm(os.path.join(out, "master", f"{name}-loop.wav"), x)
                ogg = os.path.join(out, "android", f"{prefix}_tone_{name}.ogg")
                soundfile.write(ogg, x, SR, format="OGG", subtype="VORBIS", compression_level=0.55)
                ring = np.tile(x, (int(np.ceil(60 / seconds)) + 1, 1))[: 60 * SR]
                write_pcm(os.path.join(out, "preview", f"{name}-android-60s.wav"), ring * swell(len(ring))[:, None])
                rows.append((name, kind, bars, seconds, os.path.getsize(ogg)))
            else:
                mono = resample_poly(x.mean(1), 1, 2)
                mono *= 0.89 / np.abs(mono).max()
                for sub, y in (("ios", mono), ("ios-swell", mono * swell(len(mono) * 2)[::2])):
                    tmp = os.path.join(out, sub, name + ".wav")
                    write_pcm(tmp, y, SR // 2)
                    caf = os.path.join(out, sub, f"{prefix}-tone-{name}.caf")
                    subprocess.run(["afconvert", "-f", "caff", "-d", "LEI16", tmp, caf], check=True)
                    os.remove(tmp)
                    if sub == "ios":
                        rows.append((name, kind, bars, seconds, os.path.getsize(caf)))
                        ring = np.tile(mono, int(np.ceil(60 / seconds)) + 1)[: 60 * SR // 2]
                        write_pcm(os.path.join(out, "preview", f"{name}-ios-60s.wav"), ring, SR // 2)
            rms = 20 * np.log10(np.sqrt(np.mean(x.mean(1) ** 2)))
            print(f"{name:8} {kind:7} {bars:2} bars {seconds:5.1f} s  rms {rms:5.1f} dBFS", flush=True)
    return rows
