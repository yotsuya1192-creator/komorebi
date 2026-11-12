"""komorebi.chiptune: an 8-bit sound chip and an MML sequencer.

The chip follows the Famicom's sound hardware closely enough to sound like it, without emulating it
register by register:

  * two pulse channels (duty 12.5 / 25 / 50 / 75 %, 4-bit volume), band-limited with PolyBLEP so a
    high lead does not fold back into a whine;
  * a triangle channel with the 32-step 4-bit staircase and no volume control (on or off);
  * a noise channel with the 15-bit LFSR, its 16 clock rates and the short "metallic" mode;
  * optional VRC6-style expansion voices (two more pulses with 8 duty steps, one sawtooth), the way a
    few cartridges added channels;
  * the Famicom's non-linear mixer and its output filters (high-pass at 90 Hz, low-pass at 14 kHz).

Pitches are rounded to the chip's 11-bit timer periods and every envelope, arpeggio, vibrato and slide
moves in 60 Hz frames, which is what gives chip music its stepped, slightly detuned character.

Music is written in MML (Music Macro Language), the text notation used for Famicom-era music:

    t150 l8 o4 v12 @2  c d e f g4 g4 | a a a a g2   ->   one channel

  c d e f g a b   note, with + or # (sharp) or - (flat), an optional length (4 = quarter, 8 = eighth,
                  16, 32, 2, 1, 6/12/24 for triplets) and dots; ^8 ties more length on
  r               rest           l8   default length      o4   octave      < >  octave down / up
  v12             volume 0-15    q7   gate in eighths of the note (q8 = legato)
  @0..@3          pulse duty     @e name ;  volume envelope   @a 0,4,7 ;  arpeggio (empty clears)
  @v depth,delay ; vibrato (cents, frames)  @s semitones,frames ; pitch slide during each note
  @d cents ;      fine detune    [ ... ]3  repeat               |    bar line (ignored, for reading)

Drum lines use capital letters instead of notes: K kick, S snare, H closed hat, O open hat, X crash,
T tom, R rest, with the same lengths, l, [ ]n and |. A kick also borrows the triangle for two frames
for a punchy drop, the way many Famicom drivers did it.

    import komorebi.chiptune as chip
    x = chip.render_song(chip_songs.SONGS["morning_quest"])     # mono float, loops seamlessly
"""
import os
import re

import numpy as np
from scipy.signal import lfilter, resample_poly

SR = 44100
CPU = 1789773.0        # NTSC CPU clock
FRAME = SR // 60       # 735 samples per 60 Hz frame
WHOLE = 192            # ticks in a whole note (divisible by 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)

NOISE_PERIODS = [4, 8, 16, 32, 64, 96, 128, 160, 202, 254, 380, 508, 762, 1016, 2034, 4068]
TRI_STEPS = np.array(list(range(15, -1, -1)) + list(range(0, 16)), dtype=float)
DUTIES = [0.125, 0.25, 0.5, 0.75]

# Per-frame volume shapes (0-15). The last value is held for as long as the note sounds.
ENVELOPES = {
    "flat": [15],
    "lead": [11, 15, 14, 13, 13, 12, 12, 12, 11],
    "pluck": [15, 13, 12, 11, 10, 9, 9, 8, 8, 7, 7, 6, 6, 6, 5, 5, 5, 4],
    "stab": [15, 12, 10, 8, 7, 6, 5, 4, 3, 3, 2, 2, 1, 1, 0],
    "short": [15, 11, 7, 4, 2, 1, 0],
    "swell": [3, 5, 7, 9, 10, 11, 12, 13, 13, 14],
    "bell": [15, 14, 12, 11, 10, 9, 8, 8, 7, 7, 6, 6, 5, 5, 5, 4, 4, 4, 3, 3, 3, 2],
    "pad": [6, 9, 11, 12, 12, 12, 11],
}


def _lfsr(mode):
    """The noise channel's output bits, one per LFSR clock, for one full period."""
    reg, tap, out = 1, (6 if mode else 1), []
    for _ in range(93 if mode else 32767):
        out.append(1 - (reg & 1))
        fb = (reg & 1) ^ ((reg >> tap) & 1)
        reg = (reg >> 1) | (fb << 14)
    return np.array(out, dtype=float)


_NOISE = {0: _lfsr(0), 1: _lfsr(1)}


def hz(midi):
    return 440.0 * 2.0 ** ((np.asarray(midi, dtype=float) - 69) / 12)


def _quantize(freq, divider):
    """Rounds a frequency to what the chip's timer can make: CPU / (divider * (period + 1))."""
    period = np.clip(np.round(CPU / (divider * np.maximum(freq, 1.0)) - 1), 8, 2047)
    return CPU / (divider * (period + 1))


def _blep(t, dt):
    """PolyBLEP residual for a unit step at phase 0."""
    y = np.zeros_like(t)
    a = t < dt
    x = t[a] / dt[a]
    y[a] = x + x - x * x - 1
    b = t > 1 - dt
    x = (t[b] - 1) / dt[b]
    y[b] = x * x + x + x + 1
    return y


# ---- notes ---------------------------------------------------------------------------------------


class Note:
    __slots__ = ("start", "length", "pitch", "vol", "duty", "env", "arp", "vib", "slide", "detune", "drum")

    def __init__(self, start, length, pitch, vol, duty=2, env="flat", arp=(), vib=(0, 0), slide=(0, 0),
                 detune=0, drum=None):
        self.start, self.length, self.pitch, self.vol = start, length, pitch, vol
        self.duty, self.env, self.arp, self.vib, self.slide = duty, env, tuple(arp), vib, slide
        self.detune, self.drum = detune, drum


def _expand_loops(text):
    pat = re.compile(r"\[([^\[\]]*)\](\d*)")
    while True:
        new = pat.sub(lambda m: " ".join([m.group(1)] * int(m.group(2) or 2)), text)
        if new == text:
            return text
        text = new


_LEN = re.compile(r"(\d*)(\.*)")


def _length(text, i, default):
    """Reads an MML length (number, dots, ^ties) at text[i:]; returns (ticks, next index)."""
    def one(j, dflt):
        m = _LEN.match(text, j)
        num, dots = m.group(1), m.group(2)
        base = WHOLE // int(num) if num else dflt
        total, add = base, base
        for _ in dots:
            add //= 2
            total += add
        return total, m.end()

    ticks, i = one(i, default)
    while i < len(text) and text[i] == "^":
        more, i = one(i + 1, default)
        ticks += more
    return ticks, i


def parse(mml, bpm, drums=False):
    """MML text -> (list of Note, total ticks). Times in the Notes are seconds."""
    text = _expand_loops(re.sub(r"\s+|\|", " ", mml))
    sec = 4 * 60.0 / bpm / WHOLE
    notes, tick, i = [], 0, 0
    octave, default, vol, gate = 4, WHOLE // 8, 12, 7
    duty, env, arp, vib, slide, detune = 2, "flat", (), (0, 0), (0, 0), 0
    semis = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
    while i < len(text):
        ch = text[i]
        if ch == " ":
            i += 1
        elif ch == "t":
            m = re.match(r"t(\d+)", text[i:])
            i += m.end()  # tempo is fixed per song; accepted and ignored here
        elif ch == "l":
            default, i = _length(text, i + 1, default)
        elif ch == "o":
            m = re.match(r"o(\d)", text[i:])
            octave, i = int(m.group(1)), i + m.end()
        elif ch == "<":
            octave, i = octave - 1, i + 1
        elif ch == ">":
            octave, i = octave + 1, i + 1
        elif ch == "v":
            m = re.match(r"v(\d+)", text[i:])
            vol, i = min(15, int(m.group(1))), i + m.end()
        elif ch == "q":
            m = re.match(r"q(\d)", text[i:])
            gate, i = int(m.group(1)), i + m.end()
        elif ch == "@":
            m = re.match(r"@([eavsd])([^;]*);|@(\d)", text[i:])
            if not m:
                raise ValueError(f"bad @ command near {text[i:i + 12]!r}")
            i += m.end()
            if m.group(3) is not None:
                duty = int(m.group(3))
            else:
                kind, arg = m.group(1), m.group(2).strip()
                nums = [float(x) for x in arg.split(",") if x.strip()] if kind != "e" else []
                if kind == "e":
                    if arg not in ENVELOPES:
                        raise ValueError(f"unknown envelope {arg!r}")
                    env = arg
                elif kind == "a":
                    arp = tuple(int(x) for x in nums)
                elif kind == "v":
                    vib = (nums[0], int(nums[1]) if len(nums) > 1 else 0) if nums else (0, 0)
                elif kind == "s":
                    slide = (nums[0], int(nums[1]) if len(nums) > 1 else 4) if nums else (0, 0)
                elif kind == "d":
                    detune = nums[0] if nums else 0
        elif drums and ch in "KSHOXTR":
            ticks, i = _length(text, i + 1, default)
            if ch != "R":
                notes.append(Note(tick * sec, ticks * sec, 0, vol, drum=ch))
            tick += ticks
        elif not drums and ch in semis or ch == "r":
            j = i + 1
            pitch = None
            if ch != "r":
                pitch = semis[ch] + 12 * (octave + 1)
                while j < len(text) and text[j] in "+#-":
                    pitch += -1 if text[j] == "-" else 1
                    j += 1
            ticks, i = _length(text, j, default)
            if pitch is not None:
                held = ticks if gate >= 8 else max(1, ticks * gate // 8)
                notes.append(Note(tick * sec, held * sec, pitch, vol, duty, env, arp, vib, slide, detune))
            tick += ticks
        else:
            raise ValueError(f"unexpected {ch!r} near {text[max(0, i - 8):i + 8]!r}")
    return notes, tick


# ---- channels ------------------------------------------------------------------------------------


def _frames(note, n):
    """Per-frame volume (0-15) and pitch (MIDI, fractional) for a note lasting n samples."""
    nf = n // FRAME + 1
    f = np.arange(nf)
    shape = ENVELOPES[note.env]
    env = np.array(shape, dtype=float)[np.minimum(f, len(shape) - 1)]
    vol = np.round(env * note.vol / 15.0)
    pitch = np.full(nf, float(note.pitch)) + note.detune / 100.0
    if note.arp:
        pitch += np.array(note.arp, dtype=float)[f % len(note.arp)]
    depth, delay = note.vib
    if depth:
        on = np.clip((f - delay) / 8.0, 0, 1)
        pitch += on * (depth / 100.0) * np.sin(2 * np.pi * 5.5 * np.maximum(f - delay, 0) / 60.0)
    semis, frames = note.slide
    if semis:
        pitch += semis * np.minimum(1.0, f / max(1, frames))
    return vol, pitch


def _per_sample(x, n):
    return np.repeat(x, FRAME)[:n]


def pulse(notes, total, duty_steps=None):
    """A pulse channel's output level (0-15) per sample. duty_steps: VRC6 (8 levels) instead of 4."""
    out = np.zeros(total)
    for k, note in enumerate(notes):
        s0 = int(round(note.start * SR))
        nxt = int(round(notes[k + 1].start * SR)) if k + 1 < len(notes) else total
        n = max(0, min(int(round(note.length * SR)), nxt - s0, total - s0))
        if n <= 0:
            continue
        vol, pitch = _frames(note, n)
        freq = _per_sample(_quantize(hz(pitch), 16), n)
        dt = freq / SR
        t = np.cumsum(dt) % 1.0
        d = (note.duty + 1) / 16.0 if duty_steps else DUTIES[note.duty % 4]
        y = np.where(t < d, 1.0, -1.0) + _blep(t, dt) - _blep((t + 1 - d) % 1.0, dt)
        out[s0:s0 + n] = (y + 1) * 0.5 * _per_sample(vol, n)
    return out


def triangle(notes, total, kicks=()):
    """The triangle's level (0-15). It has no volume: a note with volume 0 is silence, anything else
    is full. Kicks interrupt it for a short downward sweep."""
    out = np.zeros(total)
    for k, note in enumerate(notes):
        s0 = int(round(note.start * SR))
        nxt = int(round(notes[k + 1].start * SR)) if k + 1 < len(notes) else total
        n = max(0, min(int(round(note.length * SR)), nxt - s0, total - s0))
        if n <= 0:
            continue
        vol, pitch = _frames(note, n)
        freq = _per_sample(_quantize(hz(pitch), 32), n)
        t = np.cumsum(freq / SR) % 1.0
        out[s0:s0 + n] = TRI_STEPS[(t * 32).astype(int) % 32] * (_per_sample(vol, n) > 0)
    for at in kicks:
        s0 = int(round(at * SR))
        n = min(int(0.07 * SR), total - s0)
        if n <= 0:
            continue
        sweep = np.linspace(0, 1, n) ** 0.5
        freq = 220 * (1 - sweep) + 48 * sweep
        t = np.cumsum(freq / SR) % 1.0
        out[s0:s0 + n] = TRI_STEPS[(t * 32).astype(int) % 32]
    return out


def sawtooth(notes, total):
    """VRC6-style sawtooth (an accumulator that resets every 7 steps), level 0-15."""
    out = np.zeros(total)
    for k, note in enumerate(notes):
        s0 = int(round(note.start * SR))
        nxt = int(round(notes[k + 1].start * SR)) if k + 1 < len(notes) else total
        n = max(0, min(int(round(note.length * SR)), nxt - s0, total - s0))
        if n <= 0:
            continue
        vol, pitch = _frames(note, n)
        freq = _per_sample(_quantize(hz(pitch), 14), n)
        dt = freq / SR
        t = np.cumsum(dt) % 1.0
        y = np.floor(t * 7) / 6.0 * 2 - 1  # 7-step ramp
        y -= _blep(t, dt) * (12 / 14.0)
        out[s0:s0 + n] = (y + 1) * 0.5 * _per_sample(vol, n)
    return out


# Drum kit for the noise channel: (period index, short mode, envelope, period index after 3 frames)
DRUMS = {
    "K": (12, 0, [15, 10, 6, 3, 1, 0], 14),
    "S": (6, 0, [15, 13, 10, 8, 6, 4, 3, 2, 1, 0], 7),
    "H": (1, 0, [9, 5, 2, 0], 1),
    "O": (1, 0, [10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0], 1),
    "X": (3, 0, [15, 14, 13, 12, 11, 10, 9, 8, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0], 4),
    "T": (9, 1, [14, 11, 8, 6, 4, 2, 1, 0], 10),
}


def noise(notes, total):
    out = np.zeros(total)
    for k, note in enumerate(notes):
        s0 = int(round(note.start * SR))
        nxt = int(round(notes[k + 1].start * SR)) if k + 1 < len(notes) else total
        if note.drum:
            period, mode, shape, later = DRUMS[note.drum]
            n = min(len(shape) * FRAME, nxt - s0, total - s0)
            env = np.array(shape, dtype=float)
            vol = np.round(env * note.vol / 15.0)
            periods = np.where(np.arange(len(shape)) < 3, period, later)
        else:  # a pitched noise note: pitch 0-15 picks the clock rate directly, high = higher
            n = max(0, min(int(round(note.length * SR)), nxt - s0, total - s0))
            vol, _ = _frames(note, n)
            periods = np.full(len(vol), 15 - int(note.pitch) % 16)
            mode = 1 if note.duty else 0
        if n <= 0:
            continue
        rate = _per_sample(CPU / np.array(NOISE_PERIODS)[periods], n)
        idx = np.cumsum(rate / SR).astype(np.int64)
        bits = _NOISE[mode][idx % len(_NOISE[mode])]
        out[s0:s0 + n] = bits * _per_sample(vol, n)
    return out


def mix(p1, p2, tri, noi, extra=None):
    """The Famicom's non-linear DAC mix, then its output filters. Returns mono float, roughly -1..1."""
    ps = p1 + p2
    pulse_out = np.where(ps > 0, 95.88 / (8128.0 / np.maximum(ps, 1e-9) + 100), 0.0)
    tnd = tri / 8227.0 + noi / 12241.0
    tnd_out = np.where(tnd > 0, 159.79 / (1.0 / np.maximum(tnd, 1e-12) + 100), 0.0)
    y = pulse_out + tnd_out
    if extra is not None:
        y = y + extra * (0.2 / 15.0)  # expansion audio is mixed in linearly on the cartridge
    for fc in (90.0,):
        a = np.exp(-2 * np.pi * fc / SR)
        y = lfilter([(1 + a) / 2, -(1 + a) / 2], [1, -a], y)
    a = np.exp(-2 * np.pi * 14000.0 / SR)
    return lfilter([1 - a], [1, -a], y)


# ---- songs ---------------------------------------------------------------------------------------

CHANNELS = ("p1", "p2", "tri", "drums", "p3", "p4", "saw")


def song_length(song):
    return song["bars"] * song.get("beats", 4) * 60.0 / song["bpm"]


def check(song):
    """Raises if a channel's length disagrees with the song's bar count."""
    want = song["bars"] * song.get("beats", 4) * WHOLE // 4
    for name in CHANNELS:
        if name in song:
            _, ticks = parse(song[name], song["bpm"], drums=(name == "drums"))
            if ticks != want:
                bars = ticks / (song.get("beats", 4) * WHOLE / 4)
                raise ValueError(f"{song['name']}.{name}: {bars:.3f} bars, expected {song['bars']}")


def _shift(notes, by):
    for note in notes:
        note.start += by
    return notes


def render_song(song, passes=None):
    """Renders a song to mono float at SR. A looping song is rendered twice and the second pass kept,
    so the echo tails of its last bars already sound at its start; the result loops seamlessly."""
    check(song)
    loop = song.get("loop", True)
    length = song_length(song)
    passes = passes or (2 if loop else 1)
    total = int(round(length * SR * passes)) + (0 if loop else int(song.get("tail", 1.0) * SR))
    parsed = {}
    for name in CHANNELS:
        if name in song:
            one, _ = parse(song[name], song["bpm"], drums=(name == "drums"))
            allp = []
            for p in range(passes):
                fresh, _ = parse(song[name], song["bpm"], drums=(name == "drums"))
                allp += _shift(fresh, p * length)
            parsed[name] = allp
    kicks = [n.start for n in parsed.get("drums", []) if n.drum == "K"] if song.get("tri_kick", True) else []
    p1 = pulse(parsed.get("p1", []), total)
    p2 = pulse(parsed.get("p2", []), total)
    tri = triangle(parsed.get("tri", []), total, kicks)
    noi = noise(parsed.get("drums", []), total)
    extra = None
    if any(k in parsed for k in ("p3", "p4", "saw")):
        extra = pulse(parsed.get("p3", []), total, 8) + pulse(parsed.get("p4", []), total, 8) + \
            sawtooth(parsed.get("saw", []), total)
    echo = song.get("echo")  # (channel, delay in 16ths, volume factor): a delayed copy on an expansion pulse
    if echo:
        src, steps, factor = echo
        delay = steps * 60.0 / song["bpm"] / 4
        copy = [Note(n.start + delay, n.length, n.pitch, max(1, round(n.vol * factor)), n.duty, n.env, n.arp,
                     n.vib, n.slide, n.detune) for n in parsed[src]]
        extra = (extra if extra is not None else 0) + pulse(copy, total) * 0.75
    y = mix(p1, p2, tri, noi, extra)
    if loop and passes == 2:
        n = int(round(length * SR))
        y = y[n:2 * n]
    return y


def master(y, rms_db=-19.0, peak_db=-1.0):
    """Sets the loudness, then a soft limiter so no peak passes peak_db."""
    y = y - np.mean(y)
    r = np.sqrt(np.mean(y ** 2)) or 1.0
    y = y * (10 ** (rms_db / 20) / r)
    ceiling = 10 ** (peak_db / 20)
    over = np.abs(y) > ceiling * 0.8
    if over.any():
        knee = ceiling * 0.8
        y = np.where(over, np.sign(y) * (knee + (ceiling - knee) * np.tanh((np.abs(y) - knee) / (ceiling - knee))), y)
    return y


# ---- sound effects -------------------------------------------------------------------------------


def sfx(spec):
    """A one-shot effect: spec is a dict with any of p1/p2/tri/drums MML, bpm and seconds."""
    s = dict(spec)
    s.setdefault("bpm", 150)
    s["loop"] = False
    beats = s.get("seconds", 0.5) * s["bpm"] / 60.0
    s["bars"] = 1
    s["beats"] = beats
    parsed = {}
    total = int(round(s.get("seconds", 0.5) * SR))
    for name in ("p1", "p2", "tri", "drums"):
        if name in s:
            parsed[name], _ = parse(s[name], s["bpm"], drums=(name == "drums"))
    y = mix(pulse(parsed.get("p1", []), total), pulse(parsed.get("p2", []), total),
            triangle(parsed.get("tri", []), total), noise(parsed.get("drums", []), total))
    fade = int(0.004 * SR)
    y[-fade:] *= np.linspace(1, 0, fade)
    return y


# ---- export --------------------------------------------------------------------------------------


def write_wav(path, y, rate):
    import wave
    pcm = (np.clip(y, -1, 1) * 32767).round().astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return path


def _resample(y, rate):
    if rate == SR:
        return y
    from math import gcd
    g = gcd(rate, SR)
    return resample_poly(y, rate // g, SR // g)


def export(out, songs, effects, prefix="adv", rate=32000, sfx_rate=22050, ogg_compression=0.55, aac_bitrate=64000):
    """Writes every song and effect for an app:

      out/android/   {prefix}_bgm_*.ogg, {prefix}_sfx_*.ogg   (res/raw: Ogg Vorbis loops gapless there)
      out/ios/       {prefix}_bgm_*.m4a (AAC, looped sample-accurately by AVAudioPlayerNode),
                     {prefix}_sfx_*.caf (16-bit PCM)
      out/master/    44.1 kHz WAV of everything, and a 2-loop preview of each song

    ogg_compression / aac_bitrate trade size for fidelity; the many per-area themes use a lower
    rate and stronger compression so two dozen loops stay a few megabytes.

    Returns rows (name, kind, seconds, android bytes, ios bytes)."""
    import subprocess
    import soundfile
    for sub in ("android", "ios", "master"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    rows = []
    for name, song in songs.items():
        y = master(render_song(song), rms_db=song.get("rms", -19.0))
        loop = song.get("loop", True)
        kind = "bgm" if loop else "jingle"
        write_wav(os.path.join(out, "master", f"{name}.wav"), y, SR)
        if loop:
            write_wav(os.path.join(out, "master", f"{name}-preview.wav"), np.tile(y, 2), SR)
        z = _resample(y, rate)
        ogg = os.path.join(out, "android", f"{prefix}_{kind}_{name}.ogg")
        soundfile.write(ogg, z, rate, format="OGG", subtype="VORBIS", compression_level=ogg_compression)
        tmp = os.path.join(out, "ios", f"{name}.wav")
        write_wav(tmp, z, rate)
        m4a = os.path.join(out, "ios", f"{prefix}_{kind}_{name}.m4a")
        subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", str(aac_bitrate), tmp, m4a], check=True)
        os.remove(tmp)
        rows.append((name, kind, len(y) / SR, os.path.getsize(ogg), os.path.getsize(m4a)))
    for name, spec in effects.items():
        y = sfx(spec)
        peak = np.abs(y).max() or 1.0
        y = (y - np.mean(y[: max(1, len(y) // 50)])) * (10 ** (spec.get("gain_db", -3.0) / 20) / peak)
        write_wav(os.path.join(out, "master", f"sfx_{name}.wav"), y, SR)
        z = _resample(y, sfx_rate)
        ogg = os.path.join(out, "android", f"{prefix}_sfx_{name}.ogg")
        soundfile.write(ogg, z, sfx_rate, format="OGG", subtype="VORBIS", compression_level=0.5)
        tmp = os.path.join(out, "ios", f"sfx_{name}.wav")
        write_wav(tmp, z, sfx_rate)
        caf = os.path.join(out, "ios", f"{prefix}_sfx_{name}.caf")
        subprocess.run(["afconvert", "-f", "caff", "-d", "LEI16", tmp, caf], check=True)
        os.remove(tmp)
        rows.append((name, "sfx", len(y) / SR, os.path.getsize(ogg), os.path.getsize(caf)))
    return rows
