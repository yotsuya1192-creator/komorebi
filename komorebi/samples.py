"""Recorded orchestra and grand piano, played with expression.

Two open sample libraries, downloaded once to ~/.komorebi/samples (KOMOREBI_SAMPLES to change it):

  VSCO 2 Community Edition   Versilian Studios / Sam Gossner, CC0 (strings, winds, brass, percussion, odd metal)
  Salamander Grand Piano v3  Alexander Holm, CC BY 3.0: credit him wherever the music is published

Only the articulations listed in LIBRARIES are fetched (about 1.5 GB), from pinned commits, and every file is
checked against its git hash.

    python -m komorebi fetch

play("violins", notes, seconds, dyn=curve) renders notes [(start s, length s, midi, velocity 0-1)] to (n, 2).
What makes it sound played rather than triggered:
  - the quiet and loud recordings of a note are blended by a dynamics curve, so a held note can really swell
  - legato: connected notes skip the next bow attack and cross-fade into each other
  - notes longer than the recording are looped with a cross-fade in their steady part
  - every sample's pitch, level and onset are measured once, so notes are in tune and on time
"""
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from scipy.signal import resample_poly

SR = 44100
ROOT = os.environ.get("KOMOREBI_SAMPLES") or os.path.expanduser("~/.komorebi/samples")

LIBRARIES = {
    "vsco": dict(
        repo="sgossner/VSCO-2-CE", commit="440300901dfe9275fd84e0b7763af1f8443ae62e",
        want=r"LICENSE$|Readme\.txt$|"
             r"Strings/(Violin Section/(susVib|Trem|Spic|Pizz)|Viola Section/(susvib|trem|spic)|"
             r"Cello Section/(susvib|trem|spic|pizzT)|Solo Contrabass/(SusVib|Trem|Spic|Pizz)|Solo Violin/Arco Vib|Harp)/|"
             r"Brass/(F Horn/sus|Tenor Trombone/sus|Tuba/sus)/|"
             r"Woodwinds/(Flute/susvib|Oboe/Vib|Clarinet/susLong|Bassoon/vib)/|"
             r"Percussion/(Timpani|Glock)/|VSCO 1 Percussion/drums/bass/|"
             r"VSCO 1 Percussion/varMetal/(Gong/gong_(hit_(ff|f|mf|mp|p|pp)\.|roll_(long|medium)_f\.|scrape|smack_low)|"
             r"Cymbals/susp/|various/(flex|wind|bell))|Miscellania Raw/(Misc 1/|Misc 2/Nepalese)"),
    "salamander": dict(
        repo="sfzinstruments/SalamanderGrandPiano", commit="3382bf9496bba2486f5ab0de55a264d1dfc38404",
        want=r"LICENSE$|README\.md$|Samples/[A-G]#?\dv(3|6|9|12|15)\.flac$"),
}


def _listing(lib):
    url = f"https://api.github.com/repos/{lib['repo']}/git/trees/{lib['commit']}?recursive=1"
    with urllib.request.urlopen(url, timeout=60) as r:
        tree = json.load(r)["tree"]
    return [(f["path"], f["size"], f["sha"]) for f in tree if f["type"] == "blob" and re.match(lib["want"], f["path"])
            and (f["path"].lower().endswith((".wav", ".flac", ".txt", ".md")) or f["path"] == "LICENSE")]


def _get(lib, folder, path, size, sha):
    out = os.path.join(folder, *path.split("/"))
    if os.path.exists(out) and os.path.getsize(out) == size:
        return size
    os.makedirs(os.path.dirname(out), exist_ok=True)
    url = f"https://raw.githubusercontent.com/{lib['repo']}/{lib['commit']}/{urllib.parse.quote(path)}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != sha:
                raise OSError("hash mismatch")
            break
        except OSError as e:
            if attempt == 3:
                raise OSError(f"{path}: {e}")
    with open(out + ".part", "wb") as f:
        f.write(data)
    os.replace(out + ".part", out)
    return size


def fetch(names=None):
    """Downloads the libraries (resumes where it stopped)."""
    for name in names or LIBRARIES:
        lib = LIBRARIES[name]
        folder = os.path.join(ROOT, name)
        files = _listing(lib)
        for path, *_ in files:
            if path.startswith("/") or ".." in path.split("/"):
                raise ValueError(path)
        total = sum(f[1] for f in files) / 1e6
        print(f"komorebi: {name}: {len(files)} files, {total:.0f} MB -> {folder}", file=sys.stderr)
        done = 0
        with ThreadPoolExecutor(12) as pool:
            for i, size in enumerate(pool.map(lambda f: _get(lib, folder, *f), files), 1):
                done += size / 1e6
                if i % 100 == 0 or i == len(files):
                    print(f"  {i}/{len(files)}  {done:.0f} MB", file=sys.stderr, flush=True)
    return ROOT


# ---- instruments ---------------------------------------------------------------------------------
# folder, octave naming (midi = pitch class + 12 * octave + base), kind, playable range.
# kind: sus (blended, looped), short (round robins, natural length), ring (struck/plucked, rings until released)

_S, _B, _W = "Strings/", "Brass/", "Woodwinds/"
INSTRUMENTS = {
    "violins": (_S + "Violin Section/susVib", 24, "sus", (55, 91)),
    "violins_trem": (_S + "Violin Section/Trem", 24, "sus", (55, 91)),
    "violins_spic": (_S + "Violin Section/Spic", 24, "short", (55, 91)),
    "violins_pizz": (_S + "Violin Section/Pizz", 24, "short", (55, 91)),
    "violas": (_S + "Viola Section/susvib", 24, "sus", (48, 88)),
    "violas_trem": (_S + "Viola Section/trem", 24, "sus", (48, 88)),
    "violas_spic": (_S + "Viola Section/spic", 24, "short", (48, 88)),
    "cellos": (_S + "Cello Section/susvib", 24, "sus", (36, 79)),
    "cellos_trem": (_S + "Cello Section/trem", 24, "sus", (36, 79)),
    "cellos_spic": (_S + "Cello Section/spic", 24, "short", (36, 79)),
    "cellos_pizz": (_S + "Cello Section/pizzT", 24, "short", (36, 79)),
    "bass": (_S + "Solo Contrabass/SusVib", 24, "sus", (28, 62)),
    "bass_trem": (_S + "Solo Contrabass/Trem", 24, "sus", (28, 62)),
    "bass_spic": (_S + "Solo Contrabass/Spic", 24, "short", (28, 62)),
    "bass_pizz": (_S + "Solo Contrabass/Pizz", 24, "short", (28, 62)),
    "solo_violin": (_S + "Solo Violin/Arco Vib", 12, "sus", (55, 98)),
    "harp": (_S + "Harp", 12, "ring", (28, 103)),
    "horns": (_B + "F Horn/sus", 24, "sus", (33, 78)),
    "trombones": (_B + "Tenor Trombone/sus", 24, "sus", (34, 67)),
    "tuba": (_B + "Tuba/sus", 24, "sus", (26, 60)),
    "flute": (_W + "Flute/susvib", 24, "sus", (60, 98)),
    "oboe": (_W + "Oboe/Vib", 24, "sus", (58, 91)),
    "clarinet": (_W + "Clarinet/susLong", 24, "sus", (50, 91)),
    "bassoon": (_W + "Bassoon/vib", 24, "sus", (34, 72)),
    "timpani": ("Percussion/Timpani", None, "ring", (38, 57)),
    "timpani_roll": ("Percussion/Timpani/Rolls", None, "sus", (38, 57)),
    "glock": ("Percussion/Glock", 12, "ring", (76, 108)),
    "piano": ("Samples", 12, "ring", (21, 108)),
}
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_TIMP = {"1": 42, "2": 46, "3": 49, "4": 52, "5": 54}
_SOFT = {"p": 1, "mp": 2, "mf": 3, "f": 4}
# Where an orchestra sits: pan, and how far back (0 close, 1 far: more hall, less direct sound).
SEATS = {"violins": (-0.45, 0.35), "violas": (0.12, 0.4), "cellos": (0.42, 0.35), "bass": (0.5, 0.45), "solo_violin": (-0.12, 0.2),
         "harp": (-0.28, 0.4), "horns": (-0.3, 0.65), "trombones": (0.4, 0.65), "tuba": (0.45, 0.65), "flute": (-0.12, 0.45),
         "oboe": (0.1, 0.45), "clarinet": (-0.15, 0.5), "bassoon": (0.15, 0.5), "timpani": (0.15, 0.7), "glock": (-0.35, 0.6),
         "piano": (0.0, 0.2)}


def seat(name):
    return SEATS.get(name) or SEATS.get(name.split("_")[0], (0.0, 0.4))


def _path(name):
    lib = "salamander" if name == "piano" else "vsco"
    return os.path.join(ROOT, lib, *INSTRUMENTS[name][0].split("/"))


def available():
    return os.path.isdir(_path("violins")) and os.path.isdir(_path("piano"))


def _parse(name, file):
    """-> (midi, layer, round robin) from a file name."""
    base = INSTRUMENTS[name][1]
    if base is None:
        key = _TIMP[re.match(r"Timpani(\d)", file)[1]]
    else:
        m = re.search(r"(?:^|_)([A-G])(#?)(\d)(?=[_v.])", file)
        key = _PC[m[1]] + (m[2] == "#") + 12 * int(m[3]) + base
        if name == "clarinet" and key == 90:
            key = 89                         # the files named F#5 hold an F5
    v = re.search(r"_v(\d+)|\dv(\d+)\.", file)
    soft = re.search(r"_(p|mp|mf|f)\.wav$", file)
    layer = int(v[1] or v[2]) if v else _SOFT[soft[1]] if soft and name != "harp" else 1
    rr = re.search(r"_rr(\d)|_RR(\d)|_v\d_(\d)\.", file)
    return key, layer, int(next(g for g in rr.groups() if g)) if rr else 1


def _read(path, seconds=None):
    import soundfile
    sr = soundfile.info(path).samplerate
    x, sr = soundfile.read(path, frames=int(seconds * sr) if seconds else -1, dtype="float32", always_2d=True)
    return x[:, :2] if x.shape[1] > 1 else np.repeat(x, 2, 1), sr


def _envelope(m, sr, hop=0.01):
    h = int(hop * sr)
    k = max(1, len(m) // h)
    return np.sqrt((m[: k * h].reshape(k, -1) ** 2).mean(1)) + 1e-9 if len(m) >= h else np.array([1e-9])


def _cents(m, sr, midi):
    """How far a sample is from its nominal pitch (cents), by the comb of harmonics that fits its spectrum best."""
    n = len(m)
    if n < 0.12 * sr:
        return 0.0
    size = 1 << int(np.ceil(np.log2(n * 4)))
    spec = np.abs(np.fft.rfft(m * np.hanning(n), size))
    f0 = 440 * 2 ** ((midi - 69) / 12)
    grid = np.arange(-70, 71, 1.0)
    score = np.zeros(len(grid))
    bins = np.arange(len(spec))
    for k in range(1, 9):
        f = k * f0 * 2 ** (grid / 1200)
        if f[-1] > 6000:
            break
        a = np.interp(f * size / sr, bins, spec)
        score += a / (a.max() + 1e-12) * np.sqrt(a.max())
    return float(grid[np.argmax(score)])


def _drum_cents(m, sr, midi):
    """A timpano's pitch is its strongest low mode: the peak within three semitones of the nominal note."""
    size = 1 << 19
    spec = np.abs(np.fft.rfft(m * np.hanning(len(m)), size))
    f = np.fft.rfftfreq(size, 1 / sr)
    f0 = 440 * 2 ** ((midi - 69) / 12)
    near = (f > f0 * 2 ** -0.25) & (f < f0 * 2 ** 0.25)
    return float(1200 * np.log2(f[near][np.argmax(spec[near])] / f0))


def _measure(job):
    """Onset, time to full level, steady level, usable length and tuning of one sample."""
    name, path, key = job
    x, sr = _read(path)
    m = x.mean(1).astype(float)
    e = _envelope(m, sr)
    kind = INSTRUMENTS[name][2]
    top = np.percentile(e, 80) if kind == "sus" else e.max()
    on = int(np.argmax(e > top * 0.06))
    full = int(np.argmax(e > top * 0.7))
    loud = np.nonzero(e > top * 0.35)[0]
    end = int(loud[-1]) if len(loud) else len(e) - 1
    body = e[full:end + 1] if kind == "sus" else e[full:full + 30]
    level = float(np.sqrt((body ** 2).mean())) if len(body) else float(top)
    a = int((full + 10) * 0.01 * sr) if kind == "sus" else int((full + 3) * 0.01 * sr)
    b = a + int((3.0 if kind == "sus" else 0.8) * sr)
    if kind == "sus":
        b = min(b, int(end * 0.01 * sr))
    if name == "piano":
        cents = 0.0                          # see _PIANO_TUNE
    elif name.startswith("timpani"):
        cents = _drum_cents(m[a:a + int(1.5 * sr)], sr, key)
    else:
        cents = _cents(m[a:b], sr, key)
        if name.endswith("_trem") and abs(cents) > 25:
            cents = 0.0                      # too noisy to measure: trust the name
    return dict(on=on * 0.01, full=full * 0.01, end=end * 0.01, level=level, cents=cents, dur=len(m) / sr)


# The piano's own tuning table (Salamander's "retuned" version), in cents, a minor third apart from A0.
_PIANO_TUNE = [10, 13, 11, -3, -9, -9, -11, -7, -4, 0, -6, -3, -3, -6, -3, 0, -4, -8, -8, -5, -7, -8, -12, -13, -12, -17, -17, -27, -38, -38]


@lru_cache(maxsize=1)
def index():
    """{instrument: {layer rank: {midi: [sample, ...]}}}, measured once and cached next to the samples."""
    cache = os.path.join(ROOT, "index-2.json")
    data = {}
    if os.path.exists(cache):
        with open(cache) as f:
            data = json.load(f)
    if set(data) != set(INSTRUMENTS):
        if not available():
            raise RuntimeError("komorebi: the orchestra isn't here yet: python -m komorebi fetch  (about 1.5 GB)")
        print("komorebi: measuring the samples (once) ...", file=sys.stderr)
        jobs = []
        for name in INSTRUMENTS:
            for f in sorted(os.listdir(_path(name))):
                if f.lower().endswith((".wav", ".flac")):
                    jobs.append((name, os.path.join(_path(name), f), *_parse(name, f)))
        with ThreadPoolExecutor(6) as pool:
            rows = list(pool.map(lambda j: _measure(j[:3]), jobs))
        data = {n: [] for n in INSTRUMENTS}
        for (name, path, key, layer, rr), row in zip(jobs, rows):
            if name == "piano":
                row["cents"] = -_PIANO_TUNE[(key - 21) // 3]
            data[name].append(dict(row, path=os.path.relpath(path, ROOT), key=key, layer=layer, rr=rr))
        with open(cache, "w") as f:
            json.dump(data, f)
    out = {}
    for name, rows in data.items():
        ranks = {v: i for i, v in enumerate(sorted({r["layer"] for r in rows}))}
        zones = {}
        for r in sorted(rows, key=lambda r: r["rr"]):
            zones.setdefault(ranks[r["layer"]], {}).setdefault(r["key"], []).append(r)
        out[name] = zones
    return out


@lru_cache(maxsize=80)
def _audio(rel, seconds):
    """A sample at twice the sample rate, so it can be re-pitched by interpolation without dulling."""
    x, sr = _read(os.path.join(ROOT, rel), seconds)
    from math import gcd
    g = gcd(2 * SR, sr)
    return resample_poly(x, 2 * SR // g, sr // g, axis=0).astype(np.float32)


def _loop(x, need, a, b):
    """Extends a steady sample to `need` frames by repeating [a, b) with a half-second equal-power cross-fade."""
    fade = min(int(1.0 * SR), (b - a) // 3)   # frames at 2x
    up = np.sqrt(np.linspace(0, 1, fade))[:, None].astype(np.float32)
    out = x[:b].copy()
    while len(out) < need:
        head = out[-fade:] * up[::-1] + x[a:a + fade] * up
        out = np.concatenate([out[:-fade], head, x[a + fade:b]])
    return out


def _pitched(s, key, n, skip=0.0, bend=None):
    """n frames of sample s played at `key`, starting `skip` seconds after its onset. bend: semitones per frame."""
    ratio = 2 ** ((key - s["key"]) / 12 - s["cents"] / 1200)
    start = s["on"] + skip
    step = np.full(n, 2 * ratio) if bend is None else 2 * ratio * 2 ** (np.resize(bend, n) / 12)
    pos = start * 2 * SR + np.concatenate([[0], np.cumsum(step[:-1])])
    need = int(pos[-1]) + 3 if n else 0
    x = _audio(s["path"], round(min(s["dur"], 14.0), 2))
    limit = min(len(x), int(s["end"] * 2 * SR))
    if s["loop"] and need > limit:
        a = int((s["full"] + 0.35 * (s["end"] - s["full"])) * 2 * SR)
        x = _loop(x, need, a, limit)
    i = pos.astype(np.int64)
    ok = i < len(x) - 1
    i, w = i[ok], (pos[ok] - i[ok]).astype(np.float32)[:, None]
    y = np.zeros((n, 2), dtype=np.float32)
    y[: len(i)] = x[i] * (1 - w) + x[i + 1] * w
    return y


def curve(points, seconds, offset=0.0):
    """Breakpoints [(time s, value)] -> an array of values, one per frame."""
    t = np.arange(int(seconds * SR)) / SR + offset
    return np.interp(t, *zip(*points))


def _level_db(v):
    """Dynamics 0-1 to dB: ppp is about 30 dB under fff."""
    return -30 * (1 - np.clip(v, 0, 1)) ** 1.15


def play(name, notes, seconds, dyn=None, legato=False, bend=None, release=None, attack=0.0, vibe=1.0, punch=False,
         rng=None):
    """notes: [(start s, length s, midi, velocity 0-1)] -> (n, 2) float array, dry, about 0.1 RMS at full tilt.

    dyn: a per-frame 0-1 dynamics curve (see curve()) for held instruments: it sets both loudness and which recording
         (soft or loud) is heard. A note's velocity then only scales it. Without it, velocity is the dynamics.
    legato: a single line: connected notes slide into each other. bend: a per-frame pitch curve in semitones.
    release: seconds to fade after a note ends. attack: extra fade-in, s. vibe: timing looseness (1 = human, 0 = grid).
    punch: held instruments start at full strength exactly on time, for stabs and shocks."""
    rng = rng or np.random.default_rng(len(notes))
    zones = index()[name]
    kind = INSTRUMENTS[name][2]
    lo, hi = INSTRUMENTS[name][3]
    n = int(seconds * SR)
    out = np.zeros((n, 2))
    ranks = sorted(zones)
    release = release if release is not None else {"sus": 0.32, "short": 0.25, "ring": 0.22 if name == "piano" else 0.9}[kind]
    notes = sorted(notes)
    for k, (start, length, key, vel) in enumerate(notes):
        if not lo - 3 <= key <= hi + 3:
            raise ValueError(f"{name} can't play {key} (range {lo}-{hi})")
        tied = legato and k and notes[k - 1][0] + notes[k - 1][1] >= start - 0.04
        into = legato and k + 1 < len(notes) and start + length >= notes[k + 1][0] - 0.04
        jitter = rng.normal(0, 0.006) * vibe
        # which recordings, and how much of each
        if kind == "sus":
            picks = ranks
        else:
            r = ranks[int(np.clip(round(vel ** 1.2 * (len(ranks) - 1)), 0, len(ranks) - 1))]
            picks = [r]
        found = []
        for r in picks:
            near = min(zones[r], key=lambda z: (abs(z - key), z))
            if len(picks) > 1 and abs(near - key) > 5:
                continue                      # this layer wasn't recorded near here
            pool = zones[r][near]
            s = dict(pool[k % len(pool)], loop=kind == "sus")
            found.append((r, s))
        if not found:
            r = min(ranks, key=lambda r: min(abs(z - key) for z in zones[r]))
            near = min(zones[r], key=lambda z: abs(z - key))
            found = [(r, dict(zones[r][near][0], loop=kind == "sus"))]
        for r, s in found:
            swell = s["full"] - s["on"]
            if kind == "sus":
                skip = swell + 0.12 if tied else 0.0
                lead = 0.05 if tied else min(0.14, swell * 0.55)    # bow a little early so the note speaks on the beat
                if punch:
                    skip, lead = swell, 0.0
            else:
                skip, lead = max(0.0, swell - 0.012), 0.0
            at = max(0.0, start + jitter - lead)
            hold = length + lead
            rel = 0.12 if into else release
            if kind == "short":
                dur = min(s["dur"] - s["on"], max(length, 0.5) + 0.6)
                hold, rel = dur - 0.05, 0.05
            elif kind == "ring" and key >= 90 and name == "piano":
                hold = max(hold, 2.0)                              # no dampers up there
            dur = hold + rel * 1.1
            i = int(at * SR)
            ln = min(int(dur * SR), n - i)
            if ln <= 1:
                continue
            y = _pitched(s, key, ln, skip, None if bend is None else bend[i:i + ln]).astype(float)
            t = np.arange(ln) / SR
            e = np.minimum(1, t / (0.09 if tied else max(attack, 0.004)))
            if tied:
                e = np.sin(e * np.pi / 2)
            off = np.clip((t - hold) / rel, 0, 1)
            e = e * (np.cos(off * np.pi / 2) if into else (1 - off) ** 2)
            if kind == "sus":
                d = (dyn[i:i + ln] if dyn is not None else 1.0) * vel
                d = np.broadcast_to(np.asarray(d, float), (ln,))
                gain = 10 ** (_level_db(d) / 20)
                if len(found) > 1:                                  # blend the layers either side of d
                    span = [q for q, _ in found]
                    x = np.clip(d, 0, 1) * (len(span) - 1)
                    gain = gain * np.sqrt(np.clip(1 - np.abs(x - span.index(r)), 0, 1))
                gain = gain * 0.1 / s["level"]
            else:
                gain = 10 ** (_level_db(vel) / 20) * 0.16 / s["level"]
                if kind == "ring" and name == "piano":
                    gain *= 10 ** (-(max(0, key - 72) * 0.12) / 20)
            out[i:i + ln] += y * (e * gain)[:, None]
    return out


# ---- one-shots: percussion and odd noises --------------------------------------------------------
HITS = {
    "bassdrum": "VSCO 1 Percussion/drums/bass/bdrum_(f|ff|fff)_\\d", "bassdrum_soft": "VSCO 1 Percussion/drums/bass/bdrum_(p|mp|pp)_\\d",
    "bassdrum_roll": "VSCO 1 Percussion/drums/bass/bdrum_roll_(long1|quieter)",
    "gong": "VSCO 1 Percussion/varMetal/Gong/gong_hit_(f|ff)\\.", "gong_soft": "VSCO 1 Percussion/varMetal/Gong/gong_hit_(p|pp|mp)\\.",
    "gong_roll": "VSCO 1 Percussion/varMetal/Gong/gong_roll", "gong_scrape": "VSCO 1 Percussion/varMetal/Gong/gong_scrape",
    "cymbal": "VSCO 1 Percussion/varMetal/Cymbals/susp/susp_hit_softmall_(ff|f)\\.",
    "cymbal_swell": "VSCO 1 Percussion/varMetal/Cymbals/susp/susp_hit_(softmall_roll2|woodmall_roll)_cresc",
    "cymbal_roll": "VSCO 1 Percussion/varMetal/Cymbals/susp/susp_hit_softmall_roll5",
    "cymbal_scrape": "VSCO 1 Percussion/varMetal/Cymbals/susp/susp_FX_scrape_(\\d|continuous)",
    "flexatone": "VSCO 1 Percussion/varMetal/various/flexatone_(long|extralong)",
    "windchimes": "VSCO 1 Percussion/varMetal/various/windchimes_slow", "belltree": "VSCO 1 Percussion/varMetal/various/bell_tree_scrape",
    "metal": "Miscellania Raw/Misc 1/metal_hit", "glass": "Miscellania Raw/Misc 1/glass_break",
    "brick": "Miscellania Raw/Misc 1/brick_scrape", "chain": "Miscellania Raw/Misc 1/chain", "ring": "Miscellania Raw/Misc 1/vibraring",
    "cymbal_gong": "Miscellania Raw/Misc 1/cymb_?gong", "temple_bells": "Miscellania Raw/Misc 2/NepaleseBells/fx_",
}


@lru_cache(maxsize=None)
def _hit_files(name):
    folder, pattern = HITS[name].rsplit("/", 1)       # not os.path: on Windows it would split at the pattern's backslashes
    full = os.path.join(ROOT, "vsco", *folder.split("/"))
    rx = re.compile(pattern)
    files = [os.path.join("vsco", folder, f) for f in sorted(os.listdir(full)) if rx.match(f) and f.endswith(".wav")]
    if not files:
        raise RuntimeError(f"komorebi: no samples for {name}; run python -m komorebi fetch")
    return files


def sound(name, take=0, rate=1.0, reverse=False):
    """One noise as (n, 2), peak 1. rate 0.25 = four times slower and two octaves down (small metal becomes a huge door)."""
    files = _hit_files(name)
    x = _audio(files[take % len(files)], None).astype(float)
    pos = np.arange(0, len(x) - 1, 2 * rate)
    i = np.minimum(pos.astype(int), len(x) - 2)
    w = (pos - i)[:, None]
    y = x[i] * (1 - w) + x[i + 1] * w
    e = _envelope(y.mean(1), SR)
    y = y[int(np.argmax(e > e.max() * 0.02) * 0.01 * SR):]
    f = min(len(y) // 4, int(0.02 * SR))
    y[-f:] *= np.linspace(1, 0, f)[:, None]
    y = y / (np.abs(y).max() or 1)
    return y[::-1] if reverse else y


def hits(name, events, seconds):
    """events: [(time, level 0-1)] or [(time, level, dict(take=, rate=, reverse=))]. A reversed sound ends at its time."""
    n = int(seconds * SR)
    out = np.zeros((n, 2))
    for k, (at, level, *opt) in enumerate(events):
        o = dict(take=k, **{}) if not opt else dict({"take": k}, **opt[0])
        y = sound(name, **o)
        i = int(at * SR) - (len(y) if o.get("reverse") else 0)
        if i < 0:
            y, i = y[-i:], 0
        y = y[: max(0, n - i)]
        out[i:i + len(y)] += y * level
    return out
