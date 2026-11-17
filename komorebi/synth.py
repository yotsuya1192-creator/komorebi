"""Modern EDM voices synthesized in numpy: supersaw (JP-8000-style unison), plucks, sub, 808 and kick.

Every function takes notes as [(start s, length s, midi, velocity 0-1)] and returns a stereo (n, 2) array.
"""
import numpy as np
from scipy.signal import butter, sosfilt

SR = 44100


def hz(m):
    return 440.0 * 2 ** ((np.asarray(m, dtype=float) - 69) / 12)


def _blep(p, dt):
    """PolyBLEP residual for a saw whose phase p wraps at 1."""
    out = np.zeros_like(p)
    a = p < dt
    x = p[a] / dt[a]
    out[a] = x + x - x * x - 1
    b = p > 1 - dt
    x = (p[b] - 1) / dt[b]
    out[b] = x * x + x + x + 1
    return out


def saw(freq, n, phase=0.0):
    """Band-limited saw; freq may be a scalar or an array of n values (for glides and vibrato)."""
    f = np.broadcast_to(np.asarray(freq, dtype=float), (n,))
    dt = f / SR
    p = (phase + np.cumsum(dt) - dt[0]) % 1.0
    return 2 * p - 1 - _blep(p, dt)


def envelope(n, a, d, s, r, gate):
    """ADSR; gate = held samples, release follows."""
    t = np.arange(n) / SR
    e = np.where(t < a, t / max(a, 1e-4), s + (1 - s) * np.exp(-(t - a) / max(d, 1e-4)))
    g = gate / SR
    at_gate = np.interp(g, t, e) if gate < n else e[-1]
    rel = at_gate * np.exp(-(t - g) / max(r, 1e-4))
    return np.where(t < g, e, rel)


def _lp(x, fc, order=2):
    fc = float(np.clip(fc, 30, SR * 0.45))
    return sosfilt(butter(order, fc, "low", fs=SR, output="sos"), x, axis=0)


def _hp(x, fc, order=2):
    return sosfilt(butter(order, fc, "high", fs=SR, output="sos"), x, axis=0)


# JP-8000 style detune: outer voices spread further than inner ones
_SPREAD = {1: [0], 3: [-1, 0, 1], 5: [-1, -0.45, 0, 0.45, 1], 7: [-1, -0.62, -0.3, 0, 0.3, 0.62, 1],
           9: [-1, -0.72, -0.45, -0.2, 0, 0.2, 0.45, 0.72, 1]}


def supersaw(notes, seconds, voices=7, detune=0.22, width=1.0, adsr=(0.005, 0.3, 0.85, 0.18), cutoff=9000,
             cutoff_env=0.0, env_decay=0.25, vibrato=0.0, rng=None, cutoffs=None, bend=0.0, bend_time=0.06,
             trem_hz=0.0, trem_depth=0.0, trem_from=0.0, cutoff_rise=0.0, drift=0.0, fade=0.0):
    """detune: outer voices in semitones; cutoff_env: extra cutoff (Hz) at note start decaying with env_decay.
    cutoffs: optional per-note cutoff overriding cutoff. bend: semitones the note scoops up from (future-bass
    chord rise) over bend_time. trem_*: a volume wobble (Hz, depth 0-1) starting trem_from seconds in.
    cutoff_rise: extra cutoff (Hz) the filter opens to across the held note; drift: each voice wanders this
    many cents, slowly; fade: how much a held note dies away across its length (0-1)."""
    rng = rng or np.random.default_rng(0)
    n = int(seconds * SR)
    out = np.zeros((n, 2))
    spread = _SPREAD[voices]
    for k, (start, length, m, vel) in enumerate(notes):
        a, d, s, r = adsr
        i = int(start * SR)
        gate = int(length * SR)
        ln = min(n - i, gate + int(r * 6 * SR))
        if ln <= 0:
            continue
        t = np.arange(ln) / SR
        base = hz(m)
        vib = 1 + vibrato * np.clip((t - 0.25) / 0.3, 0, 1) * np.sin(2 * np.pi * 5.6 * t) if vibrato else 1.0
        if bend:
            vib = vib * 2 ** (-bend * np.clip(1 - t / bend_time, 0, 1) ** 2 / 12)
        L = np.zeros(ln)
        R = np.zeros(ln)
        for j, sp in enumerate(spread):
            f = base * 2 ** (sp * detune / 12) * vib
            if drift:
                f = f * 2 ** (drift * np.sin(2 * np.pi * (0.15 + 0.35 * rng.random()) * t + 6.283 * rng.random()) / 1200)
            v = saw(f, ln, rng.random())
            gain = 1.0 if sp == 0 else 0.75
            pan = sp * width
            L += v * gain * np.sqrt((1 - pan) / 2)
            R += v * gain * np.sqrt((1 + pan) / 2)
        x = np.stack([L, R], 1) / np.sqrt(voices)
        fc = cutoffs[k] if cutoffs is not None else cutoff
        if cutoff_env or cutoff_rise:
            dark = _lp(x, fc)
            y = dark
            if cutoff_rise:
                w2 = (np.clip(t / max(length, 0.05), 0, 1) ** 1.5)[:, None]
                y = dark * (1 - w2) + _lp(x, fc + cutoff_rise) * w2
            if cutoff_env:
                w = np.exp(-t / env_decay)[:, None]
                y = _lp(x, fc + cutoff_env) * w + y * (1 - w)
            x = y
        else:
            x = _lp(x, fc)
        e = envelope(ln, a, d, s, r, gate) * vel
        if fade:
            e = e * (1 - fade * np.clip(t / max(length, 0.05), 0, 1))
        if trem_hz and trem_depth:
            ph = np.clip(t - trem_from, 0, None)
            e = e * (1 - trem_depth * (t > trem_from) * (0.5 - 0.5 * np.cos(2 * np.pi * trem_hz * ph)))
        x *= e[:, None]
        out[i:i + ln] += x
    return _hp(out, 90)


def pluck(notes, seconds, voices=5, detune=0.12, cutoff=700, bright=7000, decay=0.18, release=0.12, rng=None,
          attack=0.002, sustain=0.0, **kw):
    """A modern saw pluck: the filter snaps shut, the level follows a little slower."""
    return supersaw(notes, seconds, voices=voices, detune=detune, width=0.7, adsr=(attack, decay * 1.6, sustain, release),
                    cutoff=cutoff, cutoff_env=bright, env_decay=decay, rng=rng, **kw)


def sub(notes, seconds, drive=1.6, glide=0.0):
    """Sine sub with a little saturation so phones still hear its harmonics. Mono, centred."""
    n = int(seconds * SR)
    out = np.zeros(n)
    for start, length, m, vel in notes:
        i = int(start * SR)
        gate = int(length * SR)
        ln = min(n - i, gate + int(0.08 * SR))
        if ln <= 0:
            continue
        f = np.full(ln, hz(m))
        ph = 2 * np.pi * np.cumsum(f) / SR
        x = np.tanh(np.sin(ph) * drive) / np.tanh(drive)
        out[i:i + ln] += x * envelope(ln, 0.004, 0.5, 1.0, 0.04, gate) * vel
    return np.stack([out, out], 1)


def bass808(notes, seconds, drive=2.5, decay=1.2):
    """808: pitch drops into the note, long decay, driven for grit."""
    n = int(seconds * SR)
    out = np.zeros(n)
    for start, length, m, vel in notes:
        i = int(start * SR)
        gate = int(length * SR)
        ln = min(n - i, gate + int(0.06 * SR))
        if ln <= 0:
            continue
        t = np.arange(ln) / SR
        f = hz(m) * (1 + 0.9 * np.exp(-t * 40))
        x = np.sin(2 * np.pi * np.cumsum(f) / SR)
        e = np.exp(-t / decay) * np.minimum(1, t / 0.002)
        e *= np.where(t < length, 1, np.exp(-(t - length) / 0.03))
        out[i:i + ln] += np.tanh(x * drive) / np.tanh(drive) * e * vel
    return np.stack([out, out], 1)


def kick(times, seconds, tune=50.0, punch=170.0, decay=0.42, click=0.5, rng=None):
    """EDM kick: a fast pitch sweep into a tuned sine tail plus a short click."""
    rng = rng or np.random.default_rng(1)
    n = int(seconds * SR)
    ln = int((decay * 2.2) * SR)
    t = np.arange(ln) / SR
    f = tune + punch * np.exp(-t * 32) + 60 * np.exp(-t * 200)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR)
    body = np.tanh(body * 1.8) / np.tanh(1.8) * np.exp(-t / decay) * np.minimum(1, t / 0.0005)
    clk = _hp(rng.standard_normal(ln), 2500) * np.exp(-t / 0.004) * click
    one = body + clk
    out = np.zeros(n)
    for at, vel in times:
        i = int(at * SR)
        j = min(n, i + ln)
        if i < n:
            out[i:j] += one[: j - i] * vel
    return np.stack([out, out], 1)


def noise_hit(times, seconds, decay=0.9, lo=600, rng=None):
    """White-noise impact/crash tail for drops."""
    rng = rng or np.random.default_rng(2)
    n = int(seconds * SR)
    ln = int(decay * 4 * SR)
    t = np.arange(ln) / SR
    nz = _hp(rng.standard_normal((ln, 2)), lo) * np.exp(-t / decay)[:, None]
    out = np.zeros((n, 2))
    for at, vel in times:
        i = int(at * SR)
        j = min(n, i + ln)
        if i < n:
            out[i:j] += nz[: j - i] * vel
    return out


# ---- voice-like synth (formants), for vocal chops and a sung topline ------------------------------
# soprano formants: (frequency Hz, level dB, bandwidth Hz)
VOWELS = {
    "a": [(800, 0, 80), (1150, -6, 90), (2900, -32, 120), (3900, -20, 130), (4950, -50, 140)],
    "o": [(450, 0, 70), (800, -11, 80), (2830, -22, 100), (3800, -22, 130), (4950, -50, 135)],
    "e": [(350, 0, 60), (2000, -20, 100), (2800, -15, 120), (3600, -40, 150), (4950, -56, 200)],
    "i": [(270, 0, 60), (2140, -12, 90), (2950, -26, 100), (3900, -26, 120), (4950, -44, 120)],
    "u": [(325, 0, 50), (700, -16, 60), (2700, -35, 170), (3800, -40, 180), (4950, -60, 200)],
}


def vox(notes, seconds, vowels="a", shift=1.0, breath=0.08, vibrato=0.006, scoop=0.6, attack=0.006, release=0.06,
        rng=None):
    """Formant-filtered glottal source. vowels: one vowel per note, cycled. shift > 1 raises the formants
    (the cute, pitched-up chop colour)."""
    rng = rng or np.random.default_rng(3)
    n = int(seconds * SR)
    out = np.zeros(n)
    for k, (start, length, m, vel) in enumerate(notes):
        i = int(start * SR)
        gate = int(length * SR)
        ln = min(n - i, gate + int(release * 6 * SR))
        if ln <= 0:
            continue
        t = np.arange(ln) / SR
        f = hz(m) * 2 ** (-scoop * np.clip(1 - t / 0.07, 0, 1) ** 2 / 12)
        f = f * (1 + vibrato * np.clip((t - 0.18) / 0.25, 0, 1) * np.sin(2 * np.pi * 5.4 * t))
        src = saw(f, ln, rng.random())
        src = _lp(src, 4000, 1) + breath * _hp(rng.standard_normal(ln), 2500)
        y = np.zeros(ln)
        for fr, db, bw in VOWELS[vowels[k % len(vowels)]]:
            fr *= shift
            if fr + bw >= SR * 0.45:
                continue
            sos = butter(1, [max(30, fr - bw), fr + bw], "bandpass", fs=SR, output="sos")
            y += sosfilt(sos, src) * 10 ** (db / 20)
        out[i:i + ln] += y * envelope(ln, attack, 0.3, 0.9, release, gate) * vel
    return np.stack([out, out], 1)


def ott(x, amount=0.6, low=150, high=2500):
    """A rough OTT: split into three bands, squash each toward a steady level (up and down), mix back in."""
    bands = [_lp(x, low, 4), _hp(_lp(x, high, 4), low, 4), _hp(x, high, 4)]
    out = np.zeros_like(x)
    for b in bands:
        lvl = np.sqrt(sosfilt(butter(1, 12, "low", fs=SR, output="sos"), (b ** 2).mean(1))).clip(1e-5)
        target = np.percentile(lvl, 75)
        g = (target / lvl) ** 0.5
        g = np.clip(g, 0.25, 4.0)
        out += b * g[:, None]
    out *= np.sqrt((x ** 2).mean() / ((out ** 2).mean() or 1))
    return x * (1 - amount) + out * amount


def _smooth(x, hz_):
    """One-pole smoothing (vectorised), for control curves."""
    from scipy.signal import lfilter
    a = np.exp(-2 * np.pi * hz_ / SR)
    y = lfilter([1 - a], [1, -a], x - x[0]) + x[0]
    return y


def sing(notes, seconds, vowels=("a",), shift=1.1, breath=0.06, vibrato=0.3, glide=0.06, scoop=0.7, attack=0.06,
         release=0.22, gap=0.1, drift=8.0, dip=0.25, swell=0.15, tail=0.25, consonant=0.0, rng=None):
    """A phrase-aware voice. Notes closer than `gap` join into one continuous breath: the pitch glides between
    them (glide s), the vowel morphs, each new note is articulated by a small level dip, long notes swell and
    grow vibrato (semitones). Each note's vowel spec may be one vowel ("a") or a glide ("ia" = i into a).
    attack/release shape the phrase; tail fades each detached note's end; consonant adds a short noise tick."""
    rng = rng or np.random.default_rng(4)
    n = int(seconds * SR)
    out = np.zeros(n)
    notes = sorted(notes)
    phrases, cur = [], []
    for k, nt in enumerate(notes):
        if cur and nt[0] > cur[-1][1][0] + cur[-1][1][1] + gap:
            phrases.append(cur)
            cur = []
        cur.append((k, nt))
    if cur:
        phrases.append(cur)
    for ph in phrases:
        t0 = max(0.0, ph[0][1][0] - 0.03)
        end = ph[-1][1][0] + ph[-1][1][1]
        i0 = int(t0 * SR)
        ln = min(n - i0, int((end - t0 + release * 5) * SR))
        if ln <= 0:
            continue
        t = np.arange(ln) / SR + t0
        pitch = np.full(ln, float(ph[0][1][2]))
        level = np.zeros(ln)
        art = np.ones(ln)
        vib_depth = np.zeros(ln)
        weights = {v: np.zeros(ln) for v in VOWELS}
        for j, (k, (s, l, m, vel)) in enumerate(ph):
            on = t >= s
            pitch[on] = m
            level[on] = vel
            nxt = ph[j + 1][1][0] if j + 1 < len(ph) else end + release * 5
            seg = (t >= s) & (t < nxt)
            # articulation dip and a slight swell across the note
            dt = t - s
            art = art * np.where(on & (j > 0), 1 - dip * np.exp(-np.clip(dt, 0, None) / 0.035), 1)
            level[seg] *= 1 + swell * np.clip(dt[seg] / max(l, 0.05), 0, 1)
            # detached notes fade out a little before their end
            if j + 1 < len(ph) and ph[j + 1][1][0] > s + l + 0.02:
                fade = np.clip((s + l - t[seg]) / max(tail * l, 0.02), 0, 1)
                level[seg] *= 0.35 + 0.65 * fade
            if l > 0.22:
                vib_depth[seg] = vibrato * np.clip((dt[seg] - 0.15) / 0.3, 0, 1)
            spec = vowels[k % len(vowels)]
            if len(spec) == 1:
                weights[spec][seg] = 1
            else:
                g = np.clip((dt[seg] - 0.02) / 0.07, 0, 1)
                weights[spec[0]][seg] += 1 - g
                weights[spec[1]][seg] += g
            if consonant:
                c = int((s - t0) * SR)
                cl = min(ln - c, int(0.014 * SR))
                if cl > 0:
                    out_tick = _hp(rng.standard_normal(cl), 3500) * np.exp(-np.arange(cl) / SR / 0.004)
                    level_tick = consonant * vel
                    out[i0 + c:i0 + c + cl] += out_tick * level_tick
        pitch[t < ph[0][1][0] + 0.001] = ph[0][1][2] - scoop
        pitch = _smooth(pitch, 1 / (2 * np.pi * glide))
        rate = 5.2 + rng.random() * 0.6
        drift_c = _smooth(rng.standard_normal(ln), 3) * drift * 6 / 100   # semitones
        pitch = pitch + vib_depth * np.sin(2 * np.pi * rate * t) + drift_c
        level = _smooth(level, 40) * _smooth(art, 200)
        # phrase envelope: soft attack, release after the last note
        env = np.clip((t - ph[0][1][0] + 0.005) / attack, 0, 1) ** 1.5
        env *= np.where(t > end, np.exp(-(t - end) / release), 1)
        src = saw(hz(pitch), ln, rng.random())
        src = _lp(src, 4500, 1)
        edge = np.clip(1 - (t - ph[0][1][0]) / 0.12, 0, 1) + np.clip((t - end) / 0.1, 0, 1)
        src = src + breath * (1 + 2 * edge) * _hp(rng.standard_normal(ln), 2200)
        y = np.zeros(ln)
        for v, w in weights.items():
            if not w.any():
                continue
            yv = np.zeros(ln)
            for fr, db, bw in VOWELS[v]:
                fr *= shift
                if fr + bw >= SR * 0.45:
                    continue
                yv += sosfilt(butter(1, [max(30, fr - bw), fr + bw], "bandpass", fs=SR, output="sos"), src) * 10 ** (db / 20)
            y += yv * _smooth(w, 30)
        out[i0:i0 + ln] += y * level * env
    return np.stack([out, out], 1)
