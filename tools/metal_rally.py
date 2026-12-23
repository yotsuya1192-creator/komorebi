"""「ダートを駆けろ」: a motocross / rally heavy metal track on komorebi's SoundFont player.

E minor, 168 BPM. A two-stroke engine revs and launches in the intro, then: main riff (palm-muted gallop)
-> verse (chugs under a lead) -> pre-chorus (driving eighths, snare build) -> chorus (open chords, double
kick, the hook) -> riff -> guitar solo -> pre -> final chorus -> outro riff and a last ringing E.

Guitars are double-tracked and hard-panned (Distortion Guitar left, Overdriven Guitar right), each through a
drive and cabinet stage; palm mutes are short notes through a low-pass. Usage: python tools/metal_rally.py out.wav
"""
import sys
import numpy as np
import soundfile as sf
import pedalboard as pb
from komorebi import engine as E, space as P, synth as Y

BPM = 168
SPB = 60 / BPM
S16 = SPB / 4
SR = E.SR
TARGET = -16.0       # LUFS, like the other songs
rng = np.random.default_rng(168)

NOTE = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "Bb": 10, "B": 11}
OFF = {"E": 0, "F": 1, "F#": 2, "G": 3, "Ab": 4, "A": 5, "Bb": 6, "B": 7, "C": 8, "C#": 9, "D": 10, "Eb": 11}
LOW_E = 40          # E2, the guitar's open low string
BASS_E = 28         # E1


def midi(name):
    pc, octv = (name[:2], name[2:]) if name[1:2] in "#b" else (name[:1], name[1:])
    return NOTE[pc] + 12 * (int(octv) + 1)


def off(sym):
    return OFF[sym[:-1] if sym.endswith("m") else sym]


def bars(text):
    """'E5:.5 G5:1 r:.5 | ...' -> list of bars, each [(beat, length, midi)]."""
    out = []
    for bar in text.strip().split("|"):
        t, notes = 0.0, []
        for tok in bar.split():
            n, d = tok.split(":")
            d = float(d)
            if n != "r":
                notes.append((t, d, midi(n)))
            t += d
        assert abs(t - 4) < 1e-6, (bar, t)
        out.append(notes)
    return out


def riffs(text):
    """Sixteen tokens a bar. m / mN: palm mute on E / N semitones up; N: open power chord N semitones up;
    M / O: palm mute / open chord on the bar's chord; '-' holds; '.' rests."""
    return [bar.split() for bar in text.strip().split("|")]


# ---- the song ---------------------------------------------------------------------------------

RIFF = riffs("""
m - m m m - m m m - m m 3 - 5 - |
m - m m m - m m m - m m 7 - 6 5 |
m - m m m - m m 10 - - - 8 - 7 - |
0 - - - - - - - m m m m m m m m
""")
GALLOP = riffs("M - M M M - M M M - M M O - - -")[0]
VERSE_A = riffs("O - - - M M M M M M M M M . M M")[0]
VERSE_B = riffs("M M . M M . M M O - - - M M M M")[0]
PRE = riffs("O - O - O - O - O - O - O - O -")[0]
CHORUS = riffs("O - - - - - - - O - - - - - O -")[0]
RING = riffs("0 - - - - - - - - - - - - - - -")[0]

VERSE_MEL = bars("""
r:1 B4:.5 B4:.5 E5:1 D5:1 | B4:1 A4:.5 G4:.5 A4:2 | r:1 G4:.5 A4:.5 B4:1 C5:1 | D5:1.5 C5:.5 B4:1 A4:1 |
r:1 B4:.5 B4:.5 E5:1 F#5:1 | G5:1 F#5:.5 E5:.5 D5:2 | C5:1 B4:.5 C5:.5 E5:1 G5:1 | F#5:2 D#5:2
""")
PRE_MEL = bars("A4:3 C5:1 | C5:3 E5:1 | D5:2 E5:2 | F#5:2 A5:2")
HOOK = bars("""
E5:1 E5:.5 D5:.5 E5:1 G5:1 | F#5:1.5 E5:.5 D5:1 F#5:1 | G5:3 F#5:.5 E5:.5 | E5:2 r:1 B4:.5 D5:.5 |
E5:1 E5:.5 D5:.5 E5:1 G5:1 | A5:1.5 G5:.5 F#5:1 D5:1 | D#5:2 F#5:1 A5:1 | B5:3 r:1
""")
SOLO = bars("""
E5:.25 G5:.25 A5:.25 B5:.25 B5:.5 A5:.25 G5:.25 E5:1 D5:.5 E5:.5 |
G5:.25 A5:.25 B5:.25 D6:.25 E6:1.5 D6:.5 B5:.5 A5:.5 |
C6:.25 B5:.25 G5:.25 E5:.25 C6:.25 B5:.25 G5:.25 E5:.25 C6:1 B5:.5 G5:.5 |
D6:.25 C6:.25 A5:.25 F#5:.25 D6:.25 C6:.25 A5:.25 F#5:.25 A5:1 D6:1 |
E6:.25 D6:.25 B5:.25 A5:.25 G5:.25 A5:.25 B5:.25 D6:.25 E6:1.5 r:.5 |
B5:.25 G5:.25 E5:.25 G5:.25 B5:.25 E6:.25 G6:.5 F#6:.5 E6:.5 D6:1 |
B5:.25 C6:.25 B5:.25 A5:.25 G5:.25 F#5:.25 E5:.25 D#5:.25 F#5:.25 A5:.25 B5:.25 D#6:.25 F#6:1 |
F#6:.5 E6:.5 D#6:.5 B5:.5 B5:2
""")

# (name, chords per bar, riff bars or one pattern for all bars, lead melody, drum style)
SECTIONS = [
    ("intro",   ["E"] * 4,                              [RING] * 4,           None,      "intro"),
    ("riff",    ["E"] * 4,                              RIFF,                 None,      "riff"),
    ("verse",   "Em Em C D Em Em C B".split(),          [VERSE_A, VERSE_B] * 4, VERSE_MEL, "verse"),
    ("pre",     "Am C D D".split(),                     [PRE] * 4,            PRE_MEL,   "pre"),
    ("chorus",  "C D Em Em C D B B".split(),            [CHORUS] * 8,         HOOK,      "chorus"),
    ("riff2",   ["E"] * 4,                              RIFF,                 None,      "riff"),
    ("solo",    "Em Em C D Em Em B B".split(),          [GALLOP] * 8,         SOLO,      "solo"),
    ("pre2",    "Am C D D".split(),                     [PRE] * 4,            PRE_MEL,   "pre"),
    ("chorus2", "C D Em Em C D B B".split(),            [CHORUS] * 8,         HOOK,      "chorus"),
    ("outro",   ["E"] * 4,                              RIFF,                 None,      "riff"),
    ("end",     ["E"] * 2,                              [RING, RING],         None,      "end"),
]

KICK, SNARE, CRASH, CRASH2, CHINA, RIDE, RIDEBELL, HAT, OPENHAT = 36, 38, 49, 57, 52, 51, 53, 42, 46
TOMS = [50, 50, 48, 48, 45, 45, 43, 41]

L = {}


def add(layer, start_s, length_s, key, vel, jitter=0.0):
    vel = float(np.clip(vel + rng.normal(0, 0.03), 0.05, 1))
    start_s = max(0.0, start_s + (rng.normal(0, jitter) if jitter else 0.0))
    L.setdefault(layer, []).append((start_s, length_s, int(key), vel))


def drum(beat, key, vel):
    add("drums", beat * SPB, 0.3, key, vel, jitter=0.003)


def play_riff(bar_beat, tokens, chord_off, lead_on):
    """Turns one bar of riff tokens into guitar and bass notes. Returns the onsets (in 16ths) for the kick."""
    assert len(tokens) == 16, tokens
    events = []      # [step, length, offset, muted]
    for s, tok in enumerate(tokens):
        if tok == "-":
            if events:
                events[-1][1] += 1
        elif tok == ".":
            continue
        else:
            muted = tok[0] in "mM"
            o = chord_off if tok in "MO" else int(tok[1:] or 0) if tok[0] == "m" else int(tok)
            events.append([s, 1, o, muted])
    for s, ln, o, muted in events:
        root = LOW_E + o if o < 8 else LOW_E + o - 12 if o >= 11 else LOW_E + o
        t = bar_beat * SPB + s * S16
        for side in ("L", "R"):
            if muted:
                for k in (root, root + 7):
                    add("mute" + side, t, S16 * 0.85, k, 0.85 if s % 4 == 0 else 0.72, jitter=0.004)
            else:
                for k in (root, root + 7, root + 12):
                    add("open" + side, t, ln * S16 * 0.97, k, 0.95, jitter=0.004)
        add("bass", t, (S16 * 0.8 if muted else ln * S16 * 0.95), BASS_E + (root - LOW_E) % 12, 0.9 if not muted else 0.8)
    return [s for s, *_ in events], [(s, o) for s, ln, o, m in events if not m]


bar0 = 0
fills = []
for name, chords, pattern, melody, style in SECTIONS:
    nb = len(chords)
    for i, sym in enumerate(chords):
        b = (bar0 + i) * 4
        co = off(sym)
        last = i == nb - 1
        toks = pattern[i % len(pattern)]
        if style == "intro" and i < 2:
            onsets, opens = [], []         # the engine has the stage
        else:
            onsets, opens = play_riff(b, toks, co, melody is not None)

        # ---- lead
        if melody:
            for mb, ml, key in melody[i]:
                if style == "solo":
                    add("solo", (b + mb) * SPB, ml * SPB * 0.92, key, 0.9 if ml < 0.5 else 1.0, jitter=0.003)
                else:
                    add("lead", (b + mb) * SPB, ml * SPB * 0.95, key, 0.95 if style == "chorus" else 0.85)
                    if style == "chorus":
                        add("synlead", (b + mb) * SPB, ml * SPB * 0.95, key, 0.9)
                        if name == "chorus2":
                            add("lead_hi", (b + mb) * SPB, ml * SPB * 0.95, key + 12, 0.8)

        # ---- drums
        fill = last and style not in ("intro", "end") and name not in ("pre", "pre2")
        span = 8 if fill else 16
        if style == "intro":
            if i == 2:
                drum(b, CRASH, 0.9)
                drum(b, KICK, 1.0)
            if i == 3:
                for s in range(16):
                    drum(b + s / 4, SNARE if s < 8 else TOMS[(s - 8)], 0.4 + 0.035 * s)
        elif style == "riff":
            for s in onsets:
                if s < span:
                    drum(b + s / 4, KICK, 1.0 if s % 4 == 0 else 0.85)
            drum(b + 1, SNARE, 1.0)
            if not fill:
                drum(b + 3, SNARE, 1.0)
            for s in range(0, span, 2):
                drum(b + s / 4, HAT if s % 4 else OPENHAT, 0.7 if s % 4 == 0 else 0.5)
            if i in (0, 2):
                drum(b, CRASH if i == 0 else CRASH2, 1.0)
            for s, _ in opens:
                if s >= 8 and s < span:
                    drum(b + s / 4, CHINA, 0.85)
        elif style == "verse":
            for s in (0, 3, 6, 8, 10, 11):
                if s < span:
                    drum(b + s / 4, KICK, 0.95)
            drum(b + 1, SNARE, 0.95)
            if not fill:
                drum(b + 3, SNARE, 0.95)
            for s in range(0, span, 2):
                drum(b + s / 4, HAT, 0.65 if s % 4 == 0 else 0.45)
            if i == 0:
                drum(b, CRASH, 1.0)
        elif style == "pre":
            for s in range(0, 16, 2):
                drum(b + s / 4, KICK, 0.95)
            if i < 2:
                drum(b + 1, SNARE, 0.95)
                drum(b + 3, SNARE, 0.95)
                for s in range(0, 16, 2):
                    drum(b + s / 4, RIDE, 0.6)
            else:
                step = 2 if i == 2 else 1
                for s in range(0, 16, step):
                    drum(b + s / 4, SNARE, 0.55 + 0.4 * ((i - 2) * 16 + s) / 32)
            if i == 0:
                drum(b, CRASH, 1.0)
        elif style in ("chorus", "solo"):
            for s in range(span):
                drum(b + s / 4, KICK, 0.9 if s % 2 == 0 else 0.75)
            drum(b + 1, SNARE, 1.0)
            if not fill:
                drum(b + 3, SNARE, 1.0)
            if style == "chorus":
                for q in range(4 if not fill else 2):
                    drum(b + q, CRASH if q % 2 == 0 else CRASH2, 0.85 if q else 1.0)
                    drum(b + q + 0.5, RIDE, 0.5)
            else:
                for s in range(0, span, 2):
                    drum(b + s / 4, RIDEBELL if s % 4 == 0 else RIDE, 0.7)
                if i % 2 == 0:
                    drum(b, CHINA, 1.0)
        elif style == "end":
            if i == 0:
                for k, v in ((KICK, 1.0), (CRASH, 1.0), (CRASH2, 1.0), (SNARE, 0.9)):
                    drum(b, k, v)
        if fill:
            for s in range(8, 16):
                drum(b + s / 4, TOMS[s - 8], 0.75 + 0.03 * (s - 8))
                drum(b + s / 4, KICK, 0.8) if s % 2 == 0 else None
    bar0 += nb

TOTAL = bar0 * 4 * SPB + 3.0
n = int(TOTAL * SR)
print(f"{bar0} bars, {TOTAL:.1f} s", file=sys.stderr)


# ---- the two-stroke ---------------------------------------------------------------------------

def engine_sfx():
    """A 2-stroke dirt bike: idle, two blips, then a launch through two gears into the riff."""
    bar = 4 * SPB
    kp = [(0, 1500), (0.55, 1500), (0.75, 7500), (1.25, 1800), (1.55, 1700), (1.75, 9500), (2.35, 2000),
          (2.0 * bar, 2200), (2.0 * bar + 0.15, 4000), (2.0 * bar + 1.3, 11000), (2.0 * bar + 1.45, 7600),
          (2.0 * bar + 2.6, 12000), (2.0 * bar + 2.75, 8400), (4 * bar, 11500), (4 * bar + 2.0, 12500)]
    length = 4 * bar + 2.0
    m = int(length * SR)
    t = np.arange(m) / SR
    rpm = E.lp(np.interp(t, *zip(*kp)), 12)
    thr = np.clip(np.gradient(rpm) * SR / 9000, 0, 1)        # on the throttle while revving up
    thr = np.clip(E.lp(thr, 6) * 1.6 + 0.25, 0, 1)
    f = rpm / 60                                             # two-stroke: one firing per revolution
    ph = np.cumsum(f) / SR
    frac = ph % 1
    pulse = np.exp(-frac * 7) - 0.27
    noise = rng.standard_normal(m) * np.exp(-frac * 10)
    x = pulse + 0.35 * noise
    x = E.band(x, 50, 6000) * (0.35 + 0.65 * thr)
    chain = pb.Pedalboard([pb.Distortion(drive_db=16), pb.PeakFilter(1100, 6, 1.2), pb.PeakFilter(220, 4, 1.0),
                           pb.LowpassFilter(5000), pb.HighpassFilter(55)])
    y = chain(x[None].astype(np.float32), SR)[0].astype(float)
    y /= np.abs(y).max() or 1
    fade = np.ones(m)
    fo = int(4 * bar * SR)
    fade[fo:] = np.linspace(1, 0, m - fo) ** 2               # rides off as the riff hits
    y *= fade
    pan = np.clip((t - 2 * bar) / (2 * bar + 1.5), 0, 1) * 1.6 - 0.8   # passes left to right on the launch
    pan = np.where(t < 2 * bar, -0.15, pan)
    p = (pan + 1) * np.pi / 4
    return np.stack([y * np.cos(p), y * np.sin(p)], 1) * 1.414


# ---- voices -------------------------------------------------------------------------------------

def rms(x):
    m = np.abs(x).max(1) > 1e-4
    return np.sqrt(np.mean(x[m] ** 2)) if m.any() else 1


def panned(x, pan):
    p = (pan + 1) * np.pi / 4
    mono = x.mean(1)
    return np.stack([mono * np.cos(p), mono * np.sin(p)], 1) * 1.414


def fx(chain, x):
    return chain(x.T.astype(np.float32), SR).T.astype(float)[:n]


def amp(drive):
    return pb.Pedalboard([pb.HighpassFilter(85), pb.Distortion(drive_db=drive), pb.PeakFilter(400, -3.5, 1.0),
                          pb.PeakFilter(2400, 2.5, 0.8), pb.LowpassFilter(6000), pb.LowpassFilter(9000)])


mix = np.zeros((n, 2))
send = np.zeros((n, 2))

# rhythm guitars: double-tracked, hard left and right
for side, prog, pan, drive in (("L", 30, -0.92, 6), ("R", 29, 0.92, 12)):
    opn = E.play(L["open" + side], prog, n)
    mut = E.lp(E.play(L["mute" + side], prog, n), 1500)
    g = opn / (rms(opn) or 1) + mut / (rms(mut) or 1) * 1.15
    g = fx(amp(drive), g)
    g = panned(g / (rms(g) or 1) * 0.24, pan)
    mix += g
    send += g * 0.08
    print("guitar", side, file=sys.stderr)

# bass: picked, driven, glued to the kick
bs = E.play(L["bass"], 34, n)
bs = fx(pb.Pedalboard([pb.Distortion(drive_db=8), pb.LowpassFilter(2500), pb.LowShelfFilter(100, 3)]), bs)
mix += panned(bs / (rms(bs) or 1) * 0.2, 0)

# leads
lead = np.zeros((n, 2))
for layer, prog, lvl in (("lead", 30, 0.17), ("lead_hi", 30, 0.07), ("solo", 30, 0.2)):
    if layer in L:
        x = E.play(L[layer], prog, n)
        x = fx(pb.Pedalboard([pb.HighpassFilter(200), pb.Distortion(drive_db=6), pb.LowpassFilter(7000)]), x)
        lead += x / (rms(x) or 1) * lvl
if "synlead" in L:
    x = Y.supersaw(L["synlead"], TOTAL, voices=3, detune=0.08, width=0.4, adsr=(0.01, 0.3, 0.85, 0.1), cutoff=4500,
                   vibrato=0.005, rng=rng)[:n]
    lead += x / (rms(x) or 1) * 0.06
lead = panned(lead, 0.05) * 0.5 + lead * 0.5
mix += lead
send += lead * 0.25
echo = pb.Pedalboard([pb.Delay(delay_seconds=SPB * 0.75, feedback=0.32, mix=1.0), pb.HighpassFilter(600), pb.LowpassFilter(5000)])
mix += fx(echo, lead) * 0.22
print("leads", file=sys.stderr)

# drums: the GM power kit, with a tight synthetic click kick layered in for the double bass
dr = E.play(L["drums"], 0, n, kit=16)
dr = fx(pb.Pedalboard([pb.Compressor(threshold_db=-18, ratio=3, attack_ms=5, release_ms=80), pb.Gain(4)]), dr)
mix += dr / (rms(dr) or 1) * 0.26
send += dr / (rms(dr) or 1) * 0.04
kicks = [(s, v) for s, l, k, v in L["drums"] if k == KICK]
kk = Y.kick(kicks, TOTAL, tune=58, punch=140, decay=0.11, click=0.9)[:n]
mix += kk / (np.abs(kk).max() or 1) * 0.3
print("drums", file=sys.stderr)

# the engine
eng = engine_sfx()
eng_full = np.zeros((n, 2))
eng_full[:len(eng)] = eng[:n]
mix += eng_full * 0.32
send += eng_full * 0.05

# room
room = pb.Pedalboard([pb.HighpassFilter(250), pb.Reverb(room_size=0.45, damping=0.6, wet_level=1.0, dry_level=0.0, width=1.0)])
mix += fx(room, send) * 0.35

# section levels: the intro and verse sit back a little
DB = {"intro": -3, "verse": -1.5, "pre": -1, "pre2": -1}
gdb = np.zeros(n)
b = 0
for name, chords, *_ in SECTIONS:
    i, j = int(b * 4 * SPB * SR), int((b + len(chords)) * 4 * SPB * SR)
    gdb[i:j] = DB.get(name, 0)
    b += len(chords)
mix *= 10 ** (E.lp(gdb, 4) / 20)[:, None]

mix = E.hp(mix, 30)
mix /= np.abs(mix).max() or 1
master = pb.Pedalboard([pb.LowShelfFilter(cutoff_frequency_hz=90, gain_db=1.5),
                        pb.HighShelfFilter(cutoff_frequency_hz=7000, gain_db=3.0),
                        pb.Compressor(threshold_db=-16, ratio=2.5, attack_ms=15, release_ms=120), pb.Gain(9),
                        pb.Limiter(threshold_db=-1.0, release_ms=80)])
mix = fx(master, mix * 0.7)
fo = int(2.5 * SR)
mix[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 1.5
mix *= 10 ** ((TARGET - P.lufs(mix)) / 20)
mix *= P.limit_gain(mix)[:, None]          # only acts if TARGET is raised a lot
print(f"{P.lufs(mix):.1f} LUFS, true peak {P.true_peak(mix):.1f} dB", file=sys.stderr)
sf.write(sys.argv[1], mix.astype(np.float32), SR, subtype="PCM_16")
