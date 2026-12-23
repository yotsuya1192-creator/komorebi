"""Horror voices: the sounds an orchestra doesn't make, synthesized in numpy.

Everything returns (n, 2). Voices with a `loop` argument can be made exactly periodic, so they repeat without a seam.
"""
import numpy as np
from scipy.signal import butter, sosfilt

from .samples import SR
from .synth import VOWELS


def hz(m):
    return 440.0 * 2 ** ((np.asarray(m, dtype=float) - 69) / 12)


def _bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, min(hi, SR * 0.45)], "bandpass", fs=SR, output="sos"), x, axis=0)


def _ring_noise(n, rng, lo, hi, tilt=0.0):
    """Noise between lo and hi Hz that repeats every n frames (it is made in the frequency domain)."""
    f = np.fft.rfftfreq(n, 1 / SR)
    mask = 1 / (1 + (lo / np.maximum(f, 0.1)) ** 6) / (1 + (f / hi) ** 6) * np.maximum(f, 20.0) ** tilt
    spec = (rng.standard_normal((len(f), 2)) + 1j * rng.standard_normal((len(f), 2))) * mask[:, None]
    x = np.fft.irfft(spec, n, axis=0)
    return x / (x.std() or 1)


def _slow(n, rng, rate, lo=0.0, hi=1.0):
    """A random curve between lo and hi that wanders at about `rate` Hz and repeats every n frames."""
    k = max(3, int(n / SR * rate))
    v = rng.random(k)
    t = np.arange(n) / n * k
    i = t.astype(int)
    w = (1 - np.cos(np.pi * (t - i))) / 2
    return lo + (hi - lo) * (v[i % k] * (1 - w) + v[(i + 1) % k] * w)


def drone(root, seconds, rng, loop=False, partials=(1, 1.4983, 2, 2.1189, 3.03, 4.24), sour=0.35, breath=0.25):
    """A bed of slow beating tones: a fifth that isn't quite one, a tritone and a minor ninth that come and go."""
    n = int(round(seconds * SR))
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    snap = (lambda f: max(1, round(f * n / SR)) * SR / n) if loop else (lambda f: f)
    for k, r in enumerate(partials):
        lvl = 1.0 / (1 + k) ** 0.8 * (1 if k in (0, 2) else sour)
        for side in range(2):
            for cents in (-7, 6):
                f = snap(hz(root) * r * 2 ** ((cents + rng.uniform(-3, 3)) / 1200))
                out[:, side] += np.sin(2 * np.pi * f * t + 6.28 * rng.random()) * lvl * _slow(n, rng, 0.12, 0.25, 1.0)
    out = np.tanh(out / out.std() * 0.5) * 0.5
    air = _ring_noise(n, rng, 60, 420, -0.5) * _slow(n, rng, 0.1, 0.2, 1.0)[:, None]
    return (out + air * breath * 0.25) * 0.4


def bowed_metal(events, seconds, rng):
    """A waterphone: steel rods bowed over water. events: [(start, length, midi, level)]. The modes are not in tune with
    each other, and they all bend together as the water moves."""
    n = int(seconds * SR)
    out = np.zeros((n, 2))
    for start, length, m, level in events:
        ln = int((length + 2.5) * SR)
        i = int(start * SR)
        ln = min(ln, n - i)
        if ln <= 0:
            continue
        t = np.arange(ln) / SR
        water = np.cumsum(rng.standard_normal(ln // 441 + 2))
        water = np.interp(t * 100, np.arange(len(water)), water - water.mean())
        water = sosfilt(butter(1, 1.2, "low", fs=SR, output="sos"), water - water[0])
        water *= 0.7 / (np.abs(water).max() + 1e-9)                 # up to 0.7 semitones
        e = np.clip(t / (length * 0.45), 0, 1) ** 1.5 * np.where(t > length, np.exp(-(t - length) / 0.7), 1)
        grit = 1 + 0.35 * sosfilt(butter(1, 28, "low", fs=SR, output="sos"), rng.standard_normal(ln)) * 12
        y = np.zeros((ln, 2))
        for r, a in ((1, 1), (1.342, 0.6), (1.897, 0.7), (2.713, 0.5), (3.61, 0.35), (4.93, 0.22), (6.37, 0.12)):
            f = hz(m) * r * 2 ** ((water * (0.7 + 0.5 * rng.random()) + rng.uniform(-0.2, 0.2)) / 12)
            s = np.sin(2 * np.pi * np.cumsum(f) / SR + 6.28 * rng.random()) * a
            s *= np.clip(_slow(ln, rng, 1.6, -0.2, 1.2), 0, 1)
            p = rng.uniform(0.15, 0.85)
            y[:, 0] += s * np.sqrt(1 - p)
            y[:, 1] += s * np.sqrt(p)
        out[i:i + ln] += y * (e * grit)[:, None] * level * 0.12
    return out


def whispers(events, seconds, rng, vowels="uaoei"):
    """Breath with a mouth around it: unvoiced syllables, never words. events: [(start, syllables, level, pan)]."""
    n = int(seconds * SR)
    out = np.zeros((n, 2))
    for start, count, level, pan in events:
        at = start
        for _ in range(count):
            length = rng.uniform(0.11, 0.34)
            i, ln = int(at * SR), int((length + 0.12) * SR)
            at += length * rng.uniform(0.75, 1.15)
            if i + ln >= n:
                break
            t = np.arange(ln) / SR
            src = rng.standard_normal(ln)
            a, b = rng.choice(list(vowels), 2)
            w = np.clip(t / length, 0, 1)
            y = np.zeros(ln)
            for v, g in ((a, 1 - w), (b, w)):
                for fr, db, bw in VOWELS[v][:4]:
                    y += _bp(src, max(60, fr * 1.05 - bw * 2), fr * 1.05 + bw * 2, 1) * 10 ** (db / 40) * g
            hiss = _bp(src, 3800, 8500) * np.exp(-t / rng.uniform(0.02, 0.07)) * rng.uniform(0.2, 1.0)
            e = np.sin(np.pi * np.clip(t / (length + 0.12), 0, 1)) ** 1.3
            y = (y / (y.std() + 1e-9) + hiss / (hiss.std() + 1e-9) * 0.35) * e * level * 0.05
            out[i:i + ln, 0] += y * np.sqrt((1 - pan) / 2)
            out[i:i + ln, 1] += y * np.sqrt((1 + pan) / 2)
    return out


def heartbeat(times, seconds, level=1.0, tune=46.0):
    """Lub-dub, felt more than heard. times: [(time, level)]."""
    n = int(seconds * SR)
    out = np.zeros(n)
    ln = int(0.4 * SR)
    t = np.arange(ln) / SR
    for at, v in times:
        for d, a, f in ((0.0, 1.0, tune), (0.27, 0.7, tune * 1.18)):
            i = int((at + d) * SR)
            if i >= n:
                continue
            ph = 2 * np.pi * np.cumsum(f * (1 + 1.1 * np.exp(-t * 45))) / SR
            y = np.tanh(np.sin(ph) * 1.8) * np.exp(-t / 0.075) * np.minimum(1, t / 0.004) * a * v
            out[i:i + ln] += y[: n - i]
    return np.repeat(out[:, None], 2, 1) * level * 0.5


def boom(times, seconds, start=88.0, end=27.0, decay=1.6, grit=1.8):
    """A sub drop: the floor going away. times: [(time, level)]."""
    n = int(seconds * SR)
    out = np.zeros(n)
    ln = int(decay * 3.5 * SR)
    t = np.arange(ln) / SR
    f = end + (start - end) * np.exp(-t * 3.2)
    y = np.tanh(np.sin(2 * np.pi * np.cumsum(f) / SR) * grit) / np.tanh(grit) * np.exp(-t / decay) * np.minimum(1, t / 0.003)
    y[-2000:] *= np.linspace(1, 0, 2000)
    for at, v in times:
        i = int(at * SR)
        if i < n:
            out[i:i + ln] += y[: n - i] * v
    return np.repeat(out[:, None], 2, 1) * 0.6


def riser(start, length, seconds, rng, low=38, octaves=5):
    """A Shepard rise: it climbs for as long as you like and never gets there."""
    n = int(seconds * SR)
    out = np.zeros((n, 2))
    i, ln = int(start * SR), int(length * SR)
    ln = min(ln, n - i)
    t = np.arange(ln) / SR
    climb = 1.6 * (t / length) ** 1.4                         # octaves climbed
    for k in range(octaves):
        for side in range(2):
            pos = (k + climb) % octaves
            f = hz(low) * 2 ** pos * (1 + 0.004 * (side - 0.5))
            a = np.sin(np.pi * pos / octaves) ** 2
            ph = np.cumsum(f) / SR + rng.random()
            y = sum(np.sin(2 * np.pi * ph * h) / h ** 1.3 for h in (1, 2, 3))
            out[i:i + ln, side] += y * a
    e = (t / length) ** 2
    e[-200:] *= np.linspace(1, 0, 200)
    out[i:i + ln] *= e[:, None] * 0.2
    return out


def haunt(x, rng, depth=0.35, low=280, high=3200, dropouts=0.0, loop=False):
    """Plays something back on a dying machine: the pitch sags and wavers, the lows and highs are gone.
    depth: semitones of wander. dropouts: how often it nearly stops (per second)."""
    n = len(x)
    drift = _slow(n, rng, 0.7, -depth, depth) + _slow(n, rng, 5.0, -depth, depth) * 0.15
    t = np.arange(n) / SR
    for at in rng.uniform(0.5, n / SR - 1.0, rng.poisson(dropouts * n / SR)):
        drift = drift - 5 * np.exp(-((t - at) / 0.12) ** 2)
    rate = 2 ** (drift / 12)
    rate *= n / rate.sum()                                    # ends where it should
    pos = np.concatenate([[0], np.cumsum(rate)[:-1]]).clip(0, n - 1)
    y = np.stack([np.interp(pos, np.arange(n), x[:, c]) for c in (0, 1)], 1)
    pre = min(n, 2 * SR) if loop else 0
    y = np.concatenate([y[n - pre:], y]) if pre else y
    y = _bp(y, low, high)
    return y[pre:] * 1.4


def swell_into(x, at, length, seconds):
    """Reverses the tail of a sound so it rushes up to `at` and stops."""
    n = int(seconds * SR)
    out = np.zeros((n, 2))
    ln = min(int(length * SR), len(x), int(at * SR))
    y = x[:ln][::-1] * (np.linspace(0, 1, ln) ** 1.5)[:, None]
    i = int(at * SR) - ln
    out[i:i + ln] = y[: n - i]
    return out
