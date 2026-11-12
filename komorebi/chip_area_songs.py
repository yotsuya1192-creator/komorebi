"""Per-area battle and area-boss themes for WakeSquat Adventure.

Area 1 keeps the hand-written `battle_01_meadow` / `boss_01_meadow` (chip_songs). Areas 2-12 each get a battle theme
and a unique area-boss theme built from a short, hand-picked design: key, mode, tempo, two 8-bar
chord charts, a groove and a voice palette. The lead is composed from that design rather than
written note by note:

  * every strong beat (1 and 3, and any chord change) lands on a chord tone;
  * weak beats move by scale step toward the next chord tone, borrowing the chord's own pitch when
    a scale tone would clash with it by a semitone (so a V chord in minor keeps its leading tone);
  * each 8-bar section is phrased as motif (2 bars), motif again as a sequence over the next chords,
    a contrasting answer (2 bars), the motif once more and a cadence that ends on the tonic chord.

Bass, broken chords and drums come from the same chord charts through the helpers in chip_songs,
so harmony and melody can never drift apart. Everything is deterministic: a design always renders
to the same file.

    python -m komorebi chiptune -o chiptune --prefix adv
"""
import random

from .chip_songs import ROOTS, arps, bass, chord, pads, slots, tok

SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "harmonic": (0, 2, 3, 5, 7, 8, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
}

# One bar = 8 eighths. Negative values are rests.
RHYTHMS = {
    "battle": [(2, 1, 1, 2, 2), (1, 1, 1, 1, 2, 2), (3, 1, 2, 2), (2, 2, 1, 1, 2), (1, 1, 2, 1, 1, 2), (2, 1, 1, 1, 1, 2)],
    "boss": [(2, 2, 2, 2), (3, 1, 3, 1), (1, 1, 1, 1, 2, 2), (2, 1, 1, 4), (3, 3, 2), (2, 2, 1, 1, 1, 1)],
    "sway": [(3, 1, 2, 2), (2, 1, 1, 4), (4, 2, 2), (3, 3, 2), (2, 2, 4), (1, 1, 2, 4)],
}
CADENCES = [(4, 2, 2), (6, -2), (2, 2, 4), (3, 1, 4)]
LENGTHS = {1: "8", 2: "4", 3: "4.", 4: "2", 6: "2.", 8: "1"}

GROOVES = {
    "drive": "K8 H8 S8 H8 K8 K8 S8 H8 |",
    "gallop": "K8 S16 S16 S8 K8 K8 S16 S16 S8 H8 |",
    "march": "K8 H8 S8 H8 K8 H8 S8 S8 |",
    "rock": "K8 K8 S8 H8 K8 K8 S8 H8 |",
    "half": "K4 S4 K8 K8 S4 |",
    "four": "K8 H8 S8 H8 K8 H8 S8 O8 |",
    "blast": "K8 S8 K8 S8 K8 S8 K16 K16 S8 |",
}
FILL = "K8 S16 S16 S8 S16 S16 S16 S16 S8 X4 |"


def _scale_tones(tonic, mode, low, high):
    pcs = {(tonic + i) % 12 for i in SCALES[mode]}
    return [m for m in range(low, high + 1) if m % 12 in pcs]


def _chord_tones(symbol, low, high):
    pc, ivs, _ = chord(symbol)
    pcs = {(pc + iv) % 12 for iv in ivs}
    return [m for m in range(low, high + 1) if m % 12 in pcs]


def _local_scale(scale, symbol, low, high):
    """The key's scale, with any tone a semitone away from a chord tone replaced by that chord tone."""
    tones = set(_chord_tones(symbol, low, high))
    out = set()
    for m in scale:
        if m in tones or not ({m - 1, m + 1} & tones):
            out.add(m)
    return sorted(out | tones)


def _nearest(pool, target, rng=None, spread=0):
    ranked = sorted(pool, key=lambda m: (abs(m - target), m))
    if rng and spread and len(ranked) > 1:
        return ranked[min(len(ranked) - 1, rng.randrange(spread + 1))]
    return ranked[0]


def _bars(chart):
    """'Am | F G | ...' -> per bar: [(symbol, start eighth, length in eighths)]."""
    out = []
    for bar in chart.split("|"):
        names = bar.split()
        span = 8 // len(names)
        out.append([(name, i * span, span) for i, name in enumerate(names)])
    return out


def _chord_at(bar, t):
    for symbol, start, span in bar:
        if start <= t < start + span:
            return symbol
    return bar[-1][0]


def compose_lead(design, rng):
    low, high = design["range"]
    tonic = ROOTS[design["key"]]
    scale = _scale_tones(tonic, design["mode"], low, high)
    rhythms = RHYTHMS[design.get("rhythm", "battle")]
    tokens = []
    prev = _nearest(_chord_tones(_bars(design["a"])[0][0][0], low, high), (low + high) // 2)
    for section_index, chart in enumerate((design["a"], design["b"])):
        bars = _bars(chart)
        motif = [rhythms[rng.randrange(len(rhythms))], rhythms[rng.randrange(len(rhythms))]]
        answer = [rhythms[rng.randrange(len(rhythms))], rhythms[rng.randrange(len(rhythms))]]
        plan = [motif[0], motif[1], motif[0], motif[1], answer[0], answer[1], motif[0],
                CADENCES[rng.randrange(len(CADENCES))]]
        lift = 3 if section_index == 1 else 0  # the B section sits a little higher
        shape = []  # scale-step contour of the motif's first statement, replayed as a sequence
        for bar_index, (bar, rhythm) in enumerate(zip(bars, plan)):
            t = 0
            cadence = bar_index == len(bars) - 1
            for note_index, length in enumerate(rhythm):
                if length < 0:
                    tokens.append(f"r{LENGTHS[-length]} ")
                    t += -length
                    continue
                symbol = _chord_at(bar, t)
                chord_pool = _chord_tones(symbol, low, high)
                local = _local_scale(scale, symbol, low, high)
                strong = t in (0, 4) or any(start == t for _, start, _ in bar)
                replay = bar_index in (2, 3) and shape and note_index < len(shape[bar_index - 2])
                if cadence and note_index == len([x for x in rhythm if x > 0]) - 1:
                    root = (ROOTS[symbol[:2]] if len(symbol) > 1 and symbol[1] in "#b" else ROOTS[symbol[0]])
                    pitch = _nearest([m for m in chord_pool if m % 12 == root % 12] or chord_pool, prev)
                elif replay:
                    step = shape[bar_index - 2][note_index]
                    index = min(range(len(local)), key=lambda i: abs(local[i] - prev))
                    pitch = local[max(0, min(len(local) - 1, index + step))]
                    if strong and pitch not in chord_pool:
                        pitch = _nearest(chord_pool, pitch)
                elif strong:
                    target = prev + lift + rng.choice((-4, -2, 0, 2, 3, 5))
                    pitch = _nearest(chord_pool, target, rng, spread=1)
                else:
                    index = min(range(len(local)), key=lambda i: abs(local[i] - prev))
                    nxt = _chord_tones(_chord_at(bar, min(7, t + length)), low, high)
                    goal = _nearest(nxt, prev + rng.choice((-3, 2, 4)))
                    step = 1 if goal > prev else -1 if goal < prev else rng.choice((-1, 1))
                    pitch = local[max(0, min(len(local) - 1, index + step))]
                if bar_index in (0, 1):
                    if note_index == 0:
                        shape.append([])
                    index_prev = min(range(len(local)), key=lambda i: abs(local[i] - prev))
                    index_now = min(range(len(local)), key=lambda i: abs(local[i] - pitch))
                    shape[bar_index].append(index_now - index_prev)
                tokens.append(tok(pitch, LENGTHS[length]))
                prev = pitch
                t += length
            tokens.append("| ")
        if section_index == 0:
            tokens.append(design.get("b_voice", "") + " ")
    return "".join(tokens)


def area_song(design):
    rng = random.Random(design["name"])
    chart = design["a"] + "|" + design["b"]
    bars = 16
    groove = GROOVES[design["groove"]]
    drums = (groove * 7 + FILL) * 2
    song = {
        "name": design["name"], "bpm": design["bpm"], "bars": bars, "rms": design.get("rms", -19.5),
        "p1": design["lead_voice"] + " " + compose_lead(design, rng),
        "p2": design["arp_voice"] + " " + arps(chart, pattern=design.get("arp", (0, 1, 2, 3, 2, 1, 2, 1)),
                                             low=design.get("arp_low", 60), length=design.get("arp_len", 16)),
        "tri": bass(chart, design.get("bass", "octave"), low=design.get("bass_low", 40)),
        "drums": f"v{design.get('drum_v', 12)} " + drums,
    }
    if design.get("saw"):
        song["saw"] = "v6 q8 " + "".join(tok(36 + chord(s)[2] % 12 + 12, {4: "1", 2: "2", 1: "4"}[b])
                                         for s, b in slots(chart))
    if design.get("pad"):
        song["p3"] = "@3 v4 @e pad; q8 " + pads(chart, low=55, length=4)
    if design.get("echo"):
        song["echo"] = ("p1", 3, 0.28)
    return song


BATTLE_LEAD = "@1 v12 @e lead; @v10,14; q6"
BOSS_LEAD = "@2 v12 @e lead; @v16,12; q7"
STAB = "@0 v6 @e stab; q5"
PLUCK = "@1 v5 @e pluck; q6"

DESIGNS = [
    # ---- area 2: drowsy bedroom - bouncy, toy-box minor
    {"name": "battle_02_bedroom", "key": "A", "mode": "minor", "bpm": 160, "range": (69, 88),
     "a": "Am | F | G | E | Am | F | Dm E | Am", "b": "F | G | Em | Am | Dm | G | F | E7",
     "groove": "drive", "bass": "octave", "lead_voice": BATTLE_LEAD, "arp_voice": PLUCK, "arp": (0, 2, 1, 2)},
    {"name": "boss_02_bedroom", "key": "D", "mode": "harmonic", "bpm": 152, "range": (62, 84), "rhythm": "boss",
     "a": "Dm | Dm | Bb | A | Dm | Gm | Bb | A7", "b": "Gm | Dm | Bb | C | Gm | A | Bb | A7",
     "groove": "rock", "bass": "drive", "lead_voice": BOSS_LEAD, "arp_voice": STAB, "arp": (0, 1, 2, 1), "saw": True},
    # ---- area 3: frozen clocktower - ticking sixteenth arpeggios
    {"name": "battle_03_clocktower", "key": "B", "mode": "harmonic", "bpm": 170, "range": (66, 86),
     "a": "Bm | G | A | F# | Bm | Em | G | F#7", "b": "G | A | F#m | Bm | Em | F# | G | F#7",
     "groove": "gallop", "bass": "gallop", "lead_voice": BATTLE_LEAD, "arp_voice": "@2 v5 @e short; q4",
     "arp": (0, 1, 2, 3, 2, 1, 0, 1)},
    {"name": "boss_03_clocktower", "key": "F#", "mode": "harmonic", "bpm": 158, "range": (66, 85), "rhythm": "boss",
     "a": "F#m | D | E | C#7 | F#m | D | Bm | C#7", "b": "D | E | C#m | F#m | Bm | D | C#7 | C#7",
     "groove": "blast", "bass": "drive", "lead_voice": BOSS_LEAD, "arp_voice": STAB, "arp": (0, 1, 2, 3), "pad": True},
    # ---- area 4: dreammist forest - modal and hazy
    {"name": "battle_04_forest", "key": "D", "mode": "dorian", "bpm": 150, "range": (62, 83), "rhythm": "sway",
     "a": "Dm | C | Dm | C | Dm G | C | Am | Dm", "b": "F | C | G | Dm | F | C | G | A",
     "groove": "march", "bass": "octave", "lead_voice": BATTLE_LEAD, "arp_voice": "@1 v5 @e bell; q7",
     "arp": (0, 1, 2, 1), "arp_len": 8, "echo": True},
    {"name": "boss_04_forest", "key": "G", "mode": "minor", "bpm": 146, "range": (62, 82), "rhythm": "boss",
     "a": "Gm | Eb | F | D | Gm | Cm | Eb | D7", "b": "Cm | Gm | Eb | F | Cm | Gm | Adim | D7",
     "groove": "half", "bass": "drive", "lead_voice": BOSS_LEAD, "arp_voice": STAB, "arp": (0, 2, 1, 2), "pad": True,
     "echo": True},
    # ---- area 5: pre-dawn sky - bright, heroic
    {"name": "battle_05_sky", "key": "G", "mode": "mixolydian", "bpm": 176, "range": (67, 88),
     "a": "G | F | C | G | G | F | C D | G", "b": "Em | C | D | G | Em | C | Am | D",
     "groove": "four", "bass": "gallop", "lead_voice": BATTLE_LEAD, "arp_voice": PLUCK},
    {"name": "boss_05_sky", "key": "E", "mode": "harmonic", "bpm": 162, "range": (64, 86), "rhythm": "boss",
     "a": "Em | C | Am | B | Em | G | Am | B7", "b": "C | D | Bm | Em | C | Am | C | B7",
     "groove": "rock", "bass": "gallop", "lead_voice": BOSS_LEAD, "arp_voice": STAB, "saw": True},
    # ---- area 6: castle of slumber - baroque
    {"name": "battle_06_castle", "key": "C", "mode": "harmonic", "bpm": 156, "range": (67, 87),
     "a": "Cm | G/B | Ab | G | Fm | Cm | Ddim | G7", "b": "Ab | Eb | Bb | Cm | Fm | G | Ab | G7",
     "groove": "drive", "bass": "octave", "lead_voice": BATTLE_LEAD, "arp_voice": "@2 v5 @e pluck; q6",
     "arp": (0, 1, 2, 3, 2, 1, 2, 1)},
    {"name": "boss_06_castle", "key": "F", "mode": "harmonic", "bpm": 150, "range": (65, 84), "rhythm": "boss",
     "a": "Fm | Db | Bbm | C | Fm | Db | Bbm C | Fm", "b": "Db | Eb | Cm | Fm | Bbm | Fm | Db | C7",
     "groove": "blast", "bass": "drive", "lead_voice": BOSS_LEAD, "arp_voice": STAB, "saw": True, "pad": True},
    # ---- area 7: dawn harbor - sea-shanty gallop
    {"name": "battle_07_harbor", "key": "F", "mode": "major", "bpm": 164, "range": (65, 86), "rhythm": "sway",
     "a": "F | C | Dm | Bb | F | C | Bb C | F", "b": "Dm | Bb | F | C | Dm | Bb | Gm | C",
     "groove": "gallop", "bass": "gallop", "lead_voice": BATTLE_LEAD, "arp_voice": PLUCK, "arp": (0, 2, 1, 2)},
    {"name": "boss_07_harbor", "key": "D", "mode": "harmonic", "bpm": 160, "range": (62, 84), "rhythm": "boss",
     "a": "Dm | C | Bb | A | Dm | F | Gm | A7", "b": "Bb | C | Am | Dm | Gm | Bb | Gm | A7",
     "groove": "rock", "bass": "gallop", "lead_voice": BOSS_LEAD, "arp_voice": STAB, "saw": True},
    # ---- area 8: drowsiness factory - mechanical, phrygian edge
    {"name": "battle_08_factory", "key": "E", "mode": "phrygian", "bpm": 172, "range": (64, 84),
     "a": "Em | F | Em | F | Em | D | C | B", "b": "Am | F | G | Em | Am | F | C | B7",
     "groove": "blast", "bass": "drive", "lead_voice": BATTLE_LEAD, "arp_voice": "@0 v5 @e short; q4",
     "arp": (0, 0, 1, 0, 2, 0, 1, 0)},
    {"name": "boss_08_factory", "key": "A", "mode": "harmonic", "bpm": 166, "range": (64, 84), "rhythm": "boss",
     "a": "Am | Bb | Am | E | Am | F | Dm | E7", "b": "F | G | E | Am | Dm | Bb | Dm E | E7",
     "groove": "blast", "bass": "drive", "lead_voice": BOSS_LEAD, "arp_voice": STAB, "saw": True, "pad": True},
    # ---- area 9: dreamsand desert - harmonic minor
    {"name": "battle_09_desert", "key": "D", "mode": "harmonic", "bpm": 158, "range": (62, 84), "rhythm": "sway",
     "a": "Dm | Bb | A | Dm | Gm | Dm | Bb | A7", "b": "Bb | Gm | A | Dm | Gm | Bb | Edim | A7",
     "groove": "half", "bass": "octave", "lead_voice": BATTLE_LEAD, "arp_voice": PLUCK, "arp": (0, 1, 2, 1),
     "echo": True},
    {"name": "boss_09_desert", "key": "G", "mode": "harmonic", "bpm": 152, "range": (62, 82), "rhythm": "boss",
     "a": "Gm | Eb | D | Gm | Cm | Eb | Adim | D7", "b": "Eb | Cm | D | Gm | Cm | Gm | Eb | D7",
     "groove": "rock", "bass": "drive", "lead_voice": BOSS_LEAD, "arp_voice": STAB, "pad": True, "echo": True},
    # ---- area 10: midnight icefield - sparse, cold
    {"name": "battle_10_icefield", "key": "F#", "mode": "minor", "bpm": 150, "range": (66, 86), "rhythm": "sway",
     "a": "F#m | D | A | E | F#m | D | Bm | C#", "b": "D | E | C#m | F#m | Bm | A | D | C#7",
     "groove": "march", "bass": "octave", "lead_voice": BATTLE_LEAD, "arp_voice": "@1 v5 @e bell; q7",
     "arp": (0, 2, 3, 2), "arp_len": 8, "echo": True},
    {"name": "boss_10_icefield", "key": "B", "mode": "harmonic", "bpm": 156, "range": (66, 85), "rhythm": "boss",
     "a": "Bm | G | D | F# | Bm | Em | G | F#7", "b": "G | A | F#m | Bm | Em | G | Em F# | F#7",
     "groove": "half", "bass": "drive", "lead_voice": BOSS_LEAD, "arp_voice": STAB, "saw": True, "pad": True},
    # ---- area 11: awakening sky citadel - epic major
    {"name": "battle_11_citadel", "key": "Bb", "mode": "major", "bpm": 172, "range": (65, 87),
     "a": "Bb | F | Gm | Eb | Bb | F | Eb F | Bb", "b": "Gm | Eb | Bb | F | Gm | Eb | Cm | F",
     "groove": "four", "bass": "gallop", "lead_voice": BATTLE_LEAD, "arp_voice": PLUCK, "pad": True},
    {"name": "boss_11_citadel", "key": "G", "mode": "harmonic", "bpm": 164, "range": (62, 84), "rhythm": "boss",
     "a": "Gm | F | Eb | D | Gm | Bb | Cm | D7", "b": "Eb | F | Dm | Gm | Cm | Eb | Cm D | D7",
     "groove": "blast", "bass": "gallop", "lead_voice": BOSS_LEAD, "arp_voice": STAB, "saw": True, "pad": True},
    # ---- area 12: beyond the dawn - the climb, and the ruler of endless night
    {"name": "battle_12_beyond", "key": "C", "mode": "major", "bpm": 180, "range": (67, 88),
     "a": "C | G | Am | F | C | G | F G | C", "b": "Am | F | C | G | Am | F | Dm | G",
     "groove": "four", "bass": "gallop", "lead_voice": BATTLE_LEAD, "arp_voice": PLUCK, "pad": True, "echo": True},
    {"name": "boss_12_beyond", "key": "C#", "mode": "harmonic", "bpm": 170, "range": (64, 85), "rhythm": "boss",
     "a": "C#m | A | B | G#7 | C#m | F#m | A | G#7", "b": "A | B | G#m | C#m | F#m | A | F#m G# | G#7",
     "groove": "blast", "bass": "drive", "lead_voice": BOSS_LEAD, "arp_voice": STAB, "saw": True, "pad": True,
     "echo": True, "rms": -19.0},
]

# Seasonal field themes, played on Adventure's non-battle screens during the yearly events.
BELL = "@1 v5 @e bell; q7"
EVENT_DESIGNS = [
    {"name": "event_newyear", "key": "D", "mode": "major", "bpm": 128, "range": (66, 86), "rhythm": "sway",
     "a": "D | G | A | D | Bm | G | Em A | D", "b": "G | A | F#m | Bm | G | D | Em | A",
     "groove": "march", "bass": "octave", "lead_voice": BATTLE_LEAD, "arp_voice": BELL, "arp": (0, 1, 2, 1),
     "arp_len": 8, "drum_v": 9, "rms": -20.5},
    {"name": "event_valentine", "key": "F", "mode": "major", "bpm": 116, "range": (65, 84), "rhythm": "sway",
     "a": "F | Dm | Bb | C | F | Am | Bb C | F", "b": "Dm | Bb | F | C | Dm | Gm | Bb | C",
     "groove": "half", "bass": "octave", "lead_voice": BATTLE_LEAD, "arp_voice": BELL, "arp": (0, 2, 1, 2),
     "arp_len": 8, "echo": True, "drum_v": 8, "rms": -21.0},
    {"name": "event_summer", "key": "A", "mode": "major", "bpm": 140, "range": (69, 88),
     "a": "A | E | F#m | D | A | E | D E | A", "b": "D | E | C#m | F#m | D | A | Bm | E",
     "groove": "four", "bass": "gallop", "lead_voice": BATTLE_LEAD, "arp_voice": PLUCK, "drum_v": 10, "rms": -20.5},
    {"name": "event_halloween", "key": "E", "mode": "harmonic", "bpm": 132, "range": (64, 83), "rhythm": "sway",
     "a": "Em | C | Am | B | Em | C | Am B | Em", "b": "Am | Em | C | B | Am | Em | F#dim | B7",
     "groove": "half", "bass": "octave", "lead_voice": BOSS_LEAD, "arp_voice": BELL, "arp": (0, 1, 2, 1),
     "arp_len": 8, "arp_low": 55, "pad": True, "drum_v": 9, "rms": -20.5},
    {"name": "event_christmas", "key": "G", "mode": "major", "bpm": 124, "range": (67, 86), "rhythm": "sway",
     "a": "G | Em | C | D | G | Em | Am D | G", "b": "C | D | Bm | Em | C | G | Am | D",
     "groove": "march", "bass": "octave", "lead_voice": BATTLE_LEAD, "arp_voice": BELL, "arp": (0, 1, 2, 1),
     "arp_len": 8, "pad": True, "echo": True, "drum_v": 8, "rms": -21.0},
]

AREA_SONGS = {design["name"]: area_song(design) for design in DESIGNS + EVENT_DESIGNS}
