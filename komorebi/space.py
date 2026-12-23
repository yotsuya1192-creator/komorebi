"""The room and the master: a concert hall for the sampled orchestra, and finishing to a game-ready level.

hall() is a synthesized stereo impulse response: early reflections off the walls of a shoebox hall, then a dense tail
whose highs die sooner than its lows, as air and seats make them. place() puts an instrument somewhere in it.
master() measures loudness the broadcast way (BS.1770 LUFS) and limits true peaks without distorting.
"""
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, fftconvolve, lfilter, resample_poly, sosfilt, sosfiltfilt

SR = 44100


def hp(x, fc, order=2):
    return sosfilt(butter(order, fc, "high", fs=SR, output="sos"), x, axis=0)


def lp(x, fc, order=2):
    return sosfilt(butter(order, fc, "low", fs=SR, output="sos"), x, axis=0)


def shelf(x, fc, db, high=True):
    """A gentle shelf: the band above (or below) fc is raised or lowered by db."""
    side = hp(x, fc, 1) if high else lp(x, fc, 1)
    return x + side * (10 ** (db / 20) - 1)


def peak(x, fc, db, q=1.0):
    a, w = 10 ** (db / 40), 2 * np.pi * fc / SR
    al = np.sin(w) / (2 * q)
    b = np.array([1 + al * a, -2 * np.cos(w), 1 - al * a])
    c = np.array([1 + al / a, -2 * np.cos(w), 1 - al / a])
    return lfilter(b / c[0], c / c[0], x, axis=0)


def hall(seconds=2.6, size=(22.0, 38.0, 14.0), bright=1.0, predelay=0.018, seed=11):
    """A stereo impulse response, (n, 2). seconds: reverb time around 500 Hz. bright < 1 darkens the tail."""
    rng = np.random.default_rng(seed)
    n = int((seconds * 1.25 + predelay) * SR)
    t = np.arange(n) / SR
    tail = np.zeros((n, 2))
    edges = [0, 180, 500, 1400, 3500, 8000, SR / 2]
    rate = np.array([1.15, 1.08, 1.0, 0.82, 0.55, 0.32]) * np.array([1, 1, 1, bright, bright, bright])
    level = [0.9, 1.0, 1.0, 0.85, 0.55, 0.25]
    f = np.fft.rfftfreq(n, 1 / SR)
    for lo, hi, r, g in zip(edges, edges[1:], rate, level):
        spec = np.fft.rfft(rng.standard_normal((n, 2)), axis=0)
        mask = 1 / (1 + (lo / np.maximum(f, 1)) ** 8) if lo else np.ones_like(f)
        mask = mask / (1 + (f / hi) ** 8)
        tail += np.fft.irfft(spec * mask[:, None], n, axis=0) * np.exp(-6.91 * t / (seconds * r))[:, None] * g
    tail *= (1 - np.exp(-t / 0.035))[:, None]
    ir = tail / np.sqrt((tail ** 2).sum(0))
    # early reflections: image sources of a player on stage, heard by two ears in the stalls
    w, d, h = size
    src = np.array([w * 0.5, 5.0, 1.4])
    early = np.zeros((n, 2))
    direct = None
    for ear, x in enumerate((w * 0.5 - 1.2, w * 0.5 + 1.2)):
        me = np.array([x, d * 0.42, 1.8])
        for ix in range(-2, 3):
            for iy in range(-1, 2):
                for iz in range(-1, 2):
                    bounces = abs(ix) + abs(iy) + abs(iz)
                    img = np.array([ix * w + (src[0] if ix % 2 == 0 else w - src[0]) + 0.7 * ix,
                                    iy * d + (src[1] if iy % 2 == 0 else d - src[1]),
                                    iz * h + (src[2] if iz % 2 == 0 else h - src[2])])
                    r = np.linalg.norm(img - me)
                    if bounces == 0:
                        direct = r
                        continue
                    k = int((r - direct) / 343 * SR) if direct else int((r - 11) / 343 * SR)
                    if 0 < k < n:
                        early[k, ear] += 0.72 ** bounces * 11 / r * (1 if bounces % 2 else -1)
    early = lp(early, 5000, 1)
    early /= np.sqrt((early ** 2).sum(0)) + 1e-9
    k = int(predelay * SR)
    out = early * 0.55
    out[k:] += ir[: n - k] * 0.85
    return out


def pan(x, p, width=0.6, centre=False):
    """Leans a stereo recording toward p (-1..1). width scales its own spread: close-miked samples are so wide that they
    thin out on a phone's single speaker. centre=True first evens out a recording that leans to one side."""
    if centre:
        l, r = np.sqrt((x ** 2).mean(0)) + 1e-9
        x = x * np.array([np.sqrt(r / l), np.sqrt(l / r)])
    mid, side = x.mean(1), (x[:, 0] - x[:, 1]) / 2 * width
    a = (np.clip(p, -1, 1) + 1) * np.pi / 4
    s = side * (1 - 0.5 * abs(p))
    return np.stack([mid * np.cos(a) * 1.414 + s, mid * np.sin(a) * 1.414 - s], 1)


def convolve(x, ir, wrap=False):
    """Reverb. wrap=True folds the tail back onto the start, for loops."""
    y = np.stack([fftconvolve(x[:, c], ir[:, c]) for c in (0, 1)], 1)
    return fold(y, len(x)) if wrap else y[: len(x)]


def fold(x, n):
    """Wraps everything past frame n back onto the beginning: what rings over the end is heard at the next start."""
    out = np.array(x[:n], dtype=float)
    if len(out) < n:
        out = np.concatenate([out, np.zeros((n - len(out), 2))])
    for i in range(n, len(x), n):
        part = x[i:i + n]
        out[: len(part)] += part
    return out


# ---- loudness and the master ---------------------------------------------------------------------

def _kweight(x):
    b1, a1 = [1.5308412300503478, -2.6509799951547297, 1.1690790799215869], [1.0, -1.6636551132560204, 0.7125954280732254]
    b2, a2 = [1.0, -2.0, 1.0], [1.0, -1.9891696736297957, 0.9891990357870394]
    return lfilter(b2, a2, lfilter(b1, a1, x, axis=0), axis=0)


def lufs(x):
    """Integrated loudness (BS.1770-4: K-weighting, 400 ms blocks, absolute and relative gates)."""
    p = (_kweight(x) ** 2).sum(1)
    c = np.concatenate([[0], np.cumsum(p)])
    block, hop = int(0.4 * SR), int(0.1 * SR)
    if len(p) < block:
        return -0.691 + 10 * np.log10(p.mean() + 1e-12)
    i = np.arange(0, len(p) - block + 1, hop)
    z = (c[i + block] - c[i]) / block
    z = z[-0.691 + 10 * np.log10(z + 1e-12) > -70]
    if not len(z):
        return -70.0
    gate = -0.691 + 10 * np.log10(z.mean()) - 10
    return float(-0.691 + 10 * np.log10(z[-0.691 + 10 * np.log10(z) > gate].mean()))


def true_peak(x):
    """Highest peak between the samples too (4x oversampled), in dBFS."""
    return float(20 * np.log10(np.abs(resample_poly(x, 4, 1, axis=0)).max() + 1e-12))


def limit_gain(x, ceiling=-1.2, look=0.006):
    """Look-ahead limiter: the gain is already down when the peak arrives, and comes back slowly."""
    top = 10 ** (ceiling / 20)
    pk = np.abs(resample_poly(x, 4, 1, axis=0)).max(1).reshape(-1, 4).max(1)[: len(x)]
    need = np.minimum(1, top / np.maximum(pk, 1e-9))
    w = int(look * SR) | 1
    held = -maximum_filter1d(-need, 2 * w + 1)
    rel = np.exp(-1 / (0.12 * SR))
    g = 1 - _follow(1 - held, rel)
    return np.minimum(uniform_filter1d(g, w), 1)


def _follow(x, rel):
    """Instant attack, exponential release, in blocks (a peak holder)."""
    hop = 32
    k = -(-len(x) // hop)
    b = np.pad(x, (0, k * hop - len(x))).reshape(k, hop).max(1)
    r = rel ** hop
    out, v = np.empty(k), 0.0
    for i, a in enumerate(b):
        v = max(a, v * r)
        out[i] = v
    out = np.maximum(out, np.concatenate([out[1:], out[-1:]]))
    return np.interp(np.arange(len(x)), np.arange(k) * hop + hop / 2, out)


def glue_gain(x, threshold=-20.0, ratio=1.6, attack=0.03, release=0.35):
    """Slow, gentle bus compression."""
    e = np.sqrt(sosfiltfilt(butter(1, 1 / (2 * np.pi * attack), "low", fs=SR, output="sos"), (x ** 2).mean(1)).clip(1e-10))
    e = _follow(e, np.exp(-1 / (release * SR)))
    over = np.maximum(0, 20 * np.log10(e + 1e-9) - threshold)
    return 10 ** (-over * (1 - 1 / ratio) / 20)


def master(x, target=-16.0, ceiling=-1.2, loop=False, warm=1.0, air=1.5, squeeze=1.6, stems=None):
    """Tone, glue, loudness and a true-peak limit. loop=True processes the loop in the middle of itself, so every
    filter and gain has the same state at the end as at the start. With stems={name: audio} (which add up to x) it
    returns (mix, stems): the mix's gain is applied to each stem, so the stems still add up to the mix."""
    n = len(x)

    def tone(y):
        y = np.concatenate([y, y, y]) if loop else y
        return shelf(shelf(hp(y, 28), 160, warm, high=False), 7000, air)

    x = tone(x)
    gain = np.ones(len(x))
    for k in range(3):                                   # loudness changes a little when limited: settle on it
        gain = gain * 10 ** ((target - lufs(x * gain[:, None])) / 20)
        if k == 0:
            gain = gain * glue_gain(x * gain[:, None], target - 1, squeeze)
        gain = gain * limit_gain(x * gain[:, None], ceiling)
    cut = slice(n, 2 * n) if loop else slice(None)
    mix = (x * gain[:, None])[cut]
    if stems is None:
        return mix
    return mix, {k: (tone(v) * gain[:, None])[cut] for k, v in stems.items()}
