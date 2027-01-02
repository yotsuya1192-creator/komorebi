"""Original 8-bit songs and sound effects for WakeSquat Adventure, written in MML for komorebi.chiptune.

Melodies are written by hand. The accompaniment (bass, broken chords, drums) is generated from each
song's chord chart by the small helpers below, so harmony and melody can never drift apart.

  morning_quest   field / menu theme       D major, 132 bpm, 32 bars, loops
  battle_01_meadow  area 1 battle theme    E minor, 168 bpm, 24 bars, loops
  boss_01_meadow    area 1 boss theme      C minor, 150 bpm, 16 bars, loops (adds VRC6 voices)
  victory         boss defeated fanfare    D major, 3 bars
  treasure        crafted item jingle      G major, 1 bar
  chest_*         what a chest held, one fanfare per rarity: each is longer, fuller and higher than
                  the one before, and all grow from the same four rising notes (G B D G)
"""

NAMES = ["c", "c+", "d", "e-", "e", "f", "f+", "g", "a-", "a", "b-", "b"]
ROOTS = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7,
         "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}
QUALITY = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10), "sus4": (0, 5, 7),
           "dim": (0, 3, 6), "maj7": (0, 4, 7, 11), "6": (0, 4, 7, 9)}


def chord(symbol):
    """'F#m' -> (root pitch class, intervals, bass pitch class). 'A/C#' puts C# in the bass."""
    main, _, bass = symbol.partition("/")
    root = main[:2] if len(main) > 1 and main[1] in "#b" else main[:1]
    pc = ROOTS[root]
    return pc, QUALITY[main[len(root):]], ROOTS[bass] if bass else pc


def tok(midi, length):
    return f"o{midi // 12 - 1}{NAMES[midi % 12]}{length} "


def slots(chart):
    """'D | A/C# | G A' -> [(symbol, beats)]: a bar holds one chord (4 beats) or two (2 + 2)."""
    out = []
    for bar in chart.split("|"):
        names = bar.split()
        for name in names:
            out.append((name, 4 // len(names)))
    return out


def bass(chart, style="octave", low=45):
    """Triangle bass in eighths. octave: root, octave, root, octave. drive: root x8 with a fifth on the
    last. gallop: root root octave root."""
    out = []
    for symbol, beats in slots(chart):
        _, _, b = chord(symbol)
        root = low + (b - low) % 12
        steps = beats * 2
        for i in range(steps):
            if style == "octave":
                m = root + (12 if i % 2 else 0)
            elif style == "drive":
                m = root + (7 if i == steps - 1 else 0)
            else:  # gallop
                m = root + (12 if i % 4 == 2 else 0)
            out.append(tok(m, 8))
    return "".join(out)


def arps(chart, pattern=(0, 1, 2, 3, 2, 1, 2, 1), low=62, length=16):
    """Broken chords: pattern indexes the chord's tones from `low` upward, one per `length` note,
    repeated across each chord's beats."""
    out = []
    for symbol, beats in slots(chart):
        pc, ivs, _ = chord(symbol)
        tones = sorted({low + (pc + iv - low) % 12 for iv in ivs})
        tones = tones + [t + 12 for t in tones]
        count = beats * length // 4
        for i in range(count):
            out.append(tok(tones[pattern[i % len(pattern)]], length))
    return "".join(out)


def pads(chart, low=55, length=8):
    """Repeated chord tones for a pulse 'strum' (one note per eighth, cycling through the triad)."""
    return arps(chart, pattern=(0, 2, 1, 2), low=low, length=length)


# ---- morning quest ---------------------------------------------------------------------------------

MQ_A = "D | A/C# | Bm | G A | D | F#m | G | A"
MQ_A2 = "D | A/C# | Bm | G A | D | Bm | G A | D"
MQ_B = "Bm | G | D | A | Bm | G | Em | A"
MQ_C = "G | A | F#m | Bm | Em | G | Asus4 | A"

MQ_LEAD = """
@1 v12 @e lead; @v12,18; q7 l8
| o4 a4 > d f+ a4. f+ | e4 c+ e a4 g f+ | f+4 d f+ b4. a | g4 d g a4 e4
| d4 f+ a > d4 < a4 | c+4 < a > c+ f+4 e c+ | d4 < b > d g4. f+ | e2. r4
| o4 a4 > d f+ a4. f+ | e4 c+ e a4 g f+ | f+4 d f+ b4. a | g4 d g a4 e4
| d4 f+ a > d4 c+ < b | b4 f+ d f+4 a4 | g a b g a4 c+4 | d2. r4
@2 v11 @v22,10; q8
| f+2 e4 d4 | d4. e d4 < b4 > | a2 f+4 d4 | e2. r4
| f+2 g4 a4 | b2 a4 g4 | g4. f+ e4 g4 | a2 e4 c+4
@1 v13 @v12,18; q7
| d4 g b > d4 < b4 | c+4 e a > c+4 < a4 | a4 f+ c+ f+4 a4 | b4. a f+4 d4
| g4 e g b4 g4 | b4 g b > d4 < b4 | a4 d e a4 g4 | e2. c+4
"""

MQ_DRUMS_A = "K8 H8 S8 H8 K8 K8 S8 H8 |" * 7 + "K8 H8 S8 H8 K8 S16 S16 S8 S8 |"
MQ_DRUMS_B = "K4 H8 H8 S4 H8 H8 |" * 7 + "K8 H8 S8 H8 S16 S16 S16 S16 X4 |"

MORNING_QUEST = {
    "name": "morning_quest", "bpm": 132, "bars": 32, "rms": -20.5,
    "p1": MQ_LEAD,
    "p2": "@0 v5 @e pluck; q6 " + arps(MQ_A + "|" + MQ_A2) +
          "@2 v4 @e pad; q8 " + pads(MQ_B, low=57) +
          "@0 v5 @e pluck; q6 " + arps(MQ_C, pattern=(0, 1, 2, 4, 2, 1, 2, 4)),
    "tri": bass(MQ_A + "|" + MQ_A2, "octave") + bass(MQ_B, "drive") + bass(MQ_C, "gallop"),
    "drums": "v11 " + MQ_DRUMS_A + MQ_DRUMS_A + "v9 " + MQ_DRUMS_B + "v11 " + MQ_DRUMS_A,
    "echo": ("p1", 3, 0.32),
}

# ---- rise and fight (battle) -----------------------------------------------------------------------

RF_A = "Em | Em | C | D | Em | Em | C | B7"
RF_B = "Am | Em | Am | B7 | C | D | B7 | B7"
RF_C = "Em D | C B7 | Em D | C B | Am | B7 | Em | B7"

RF_LEAD = """
@1 v12 @e lead; @v10,14; q6 l8
| o5 e4 < b > e g f+ e d | e2 r e f+ g | g4 e c e4 g4 | f+4 d < a > d4 f+ a
| b4. a g f+ g a | b2 g4 b4 | e4 g > c < g4 e4 | f+4 d+ f+ b4 a4
@2 v12 q7
| e4 a > c < a4 e4 | g4 f+ e b4 g4 | a4 g a > c4 < a4 | b2 a4 f+4
| g4 e g > c4 < g4 | a4 f+ a > d4 < a4 | b4 a f+ d+4 f+4 | b4 r b a f+ d+ < b >
@1 v13 q6
| e4 g4 f+4 a4 | g4 e4 f+4 d+4 | b4 g4 a4 f+4 | g4 e4 d+2
| a e a > c < a e c e | f+ d+ f+ b a f+ d+ f+ | e4 g b > e4 < b4 | b4 a f+ d+4 < b4 >
"""

RF_DRUMS = ("K8 H8 S8 H8 K8 K8 S8 H8 |" * 3 + "K8 H8 S8 K8 S16 S16 S8 S16 S16 S8 |") * 4 + \
           ("K8 K8 S8 K8 K8 K8 S8 S16 S16 |" * 3 + "K8 S16 S16 S8 S16 S16 X4 S8 S8 |") * 2

RISE_AND_FIGHT = {
    "name": "battle_01_meadow", "bpm": 168, "bars": 24, "rms": -19.5,
    "p1": RF_LEAD,
    "p2": "@0 v6 @e stab; q5 " + arps(RF_A + "|" + RF_B, pattern=(0, 2, 1, 2, 3, 2, 1, 2), low=59) +
          "@1 v6 @e stab; q5 " + arps(RF_C, pattern=(0, 1, 2, 3), low=59),
    "tri": bass(RF_A + "|" + RF_B, "gallop", low=40) + bass(RF_C, "octave", low=40),
    "drums": "v12 " + RF_DRUMS,
}

# ---- dread of dawn (area boss) ---------------------------------------------------------------------

DD_A = "Cm | Cm | Ab | G | Cm | Cm | Fm | G7"
DD_B = "Ab | Bb | Eb | Cm | Ab | Fm | Ddim | G7"

DD_LEAD = """
@2 v12 @e lead; @v16,12; q7 l8
| o5 c4. d e-4 g4 | g f e- d c4 < b4 > | c4. e- a-4 g4 | g2 b4 > d4 <
| e-4. f g4 > c4 < | g a- g f e-4 c4 | f4 a- > c < a-4 f4 | g4 b g f4 d4
@1 v13
| a-2 e-4 c4 | d4 f b- > d4 < b-4 | g4 e- g b-4 g4 | c2 e-4 g4
| a-4. g a-4 > c4 < | > c4. < b- a-4 f4 | f4 d f a-4 f4 | g4 b g f4 d4
"""

DREAD_OF_DAWN = {
    "name": "boss_01_meadow", "bpm": 150, "bars": 16, "rms": -19.5,
    "p1": DD_LEAD,
    "p2": "@1 v6 @e stab; q5 " + arps(DD_A + "|" + DD_B, pattern=(0, 1, 2, 1), low=60),
    "tri": bass(DD_A + "|" + DD_B, "drive", low=43),
    "saw": "v6 q8 " + "".join(tok(48 + chord(s)[0] % 12, {4: "1", 2: "2", 1: "4"}[b])
                              for s, b in slots(DD_A + "|" + DD_B)),
    "p3": "@3 v4 @e pad; q8 " + pads(DD_A + "|" + DD_B, low=55, length=4),
    "drums": "v12 " + ("K8 K8 S8 H8 K8 K8 S8 H8 |" * 7 + "K8 S8 S8 S8 S16 S16 S16 S16 X4 |") * 2,
}

# ---- jingles ---------------------------------------------------------------------------------------

VICTORY = {
    "name": "victory", "bpm": 132, "bars": 3, "loop": False, "tail": 0.6, "rms": -18.0,
    "p1": "@1 v13 @e lead; q7 o5 d8. d16 d8 f+8 a4 > d4 < | b8. b16 b8 > d8 < a4 > c+4 < | @v14,8; > d2. < r4",
    "p2": "@2 v8 @e lead; q7 o4 a8. a16 a8 > d8 f+4 a4 < | g8. g16 g8 b8 > e4 a4 < | > f+2. < r4",
    "tri": "q8 o3 d8 d8 d8 d8 d8 d8 d8 d8 | g8 g8 g8 g8 a8 a8 a8 a8 | d2. r4",
    "drums": "v12 X4 S8 S8 S4 S4 | S8 S8 S8 S8 S16 S16 S16 S16 S4 | X2. R4",
}

TREASURE = {
    "name": "treasure", "bpm": 150, "bars": 1, "loop": False, "tail": 0.5, "rms": -18.0,
    "p1": "@1 v12 @e bell; q8 o5 g16 b16 > d16 g16 b8 > d4. < r4",
    "p2": "@2 v7 @e bell; q8 o4 d16 g16 b16 > d16 g8 b4. r4 <",
    "tri": "q8 o3 g4 > d4 g4 < r4",
}

# ---- what a chest held: five rarities, one motif ---------------------------------------------------
# All start on G B D G. Common is two voices for under a second; each step up adds a channel, a chord
# or a drum, until Mythic runs up two octaves, lifts a whole step to A major and rings out on a full
# nine-voice chord. The chest's own opening sound (EFFECTS "chest") is the same for all of them, so
# nothing gives the rarity away before the item is on screen.

CHEST_COMMON = {
    "name": "chest_common", "bpm": 150, "bars": 1, "beats": 2, "loop": False, "tail": 0.25, "rms": -20.0,
    "p1": "@2 v11 @e bell; q8 o5 g16 b16 > d4.",
    "p2": "@2 v5 @e bell; q8 o4 b16 > d16 g4.",
    "tri": "q5 o3 g8 g4.",
}

CHEST_RARE = {
    "name": "chest_rare", "bpm": 150, "bars": 1, "beats": 3, "loop": False, "tail": 0.5, "rms": -19.0,
    "p1": "@1 v12 @e bell; q8 o5 g16 b16 > d16 g16 < b16 > d16 g4.",
    "p2": "@2 v7 @e bell; q8 o4 d16 g16 b16 > d16 < g16 b16 > d4.",
    "tri": "q6 o3 g8 > d8 < g8 q5 g4.",
    "drums": "v8 H16 H16 H16 H16 H16 H16 O4.",
    "echo": ("p1", 3, 0.4),
}

# G | C | D | G, one chord a beat, then a held chord.
CHEST_EPIC = {
    "name": "chest_epic", "bpm": 150, "bars": 1, "beats": 6, "loop": False, "tail": 0.9, "rms": -18.0,
    "p1": "@1 v13 @e bell; q8 o4 g16 b16 > d16 g16 | c16 e16 g16 > c16 | < d16 f+16 a16 > d16 |"
          "@e lead; < b8. > d16 @e ring; @v14,14; g2",
    "p2": "@2 v8 @e pluck; q8 o4 d8 g8 | e8 g8 | f+8 a8 | @0 v8 @e ring; @a0,4,7; o5 g8. g16 g2",
    "p3": "@3 v6 @e pluck; q8 o3 b8 > d8 | c8 e8 | d8 f+8 | @e ring; d8. g16 b2",
    "tri": "q7 o3 g8 g8 | c8 > c8 | < d8 > d8 | < g8. g16 q6 g2",
    "drums": "v13 X8 v11 H16 H16 | K8 H16 H16 | S16 S16 S16 S16 | X8. S16 X2",
    "echo": ("p1", 3, 0.4),
}


def _run(chords, low, length=16):
    """Broken chords for a list of (symbol, beats), straight up two octaves and around again."""
    out = []
    for symbol, beats in chords:
        pc, ivs, _ = chord(symbol)
        tones = sorted({low + (pc + iv - low) % 12 for iv in ivs})
        tones += [t + 12 for t in tones]
        out += [tok(tones[i % len(tones)], length) for i in range(beats * length // 4)]
    return "".join(out)


# A scale run and a drum roll, then the heroic E flat - F - G.
CHEST_LEGENDARY = {
    "name": "chest_legendary", "bpm": 150, "bars": 1, "beats": 10, "loop": False, "tail": 1.2, "rms": -17.0,
    "p1": "@1 v14 @e lead; q8 o4 g32 a32 b32 > c32 d32 e32 f+32 g32 q5 g12 g12 g12 |"
          "q7 @v14,10; b-4 g8 b-8 | a8 > c4 < a8 | b8 b16 b16 @e ring; q8 > d2.",
    "p2": "@2 v10 @e lead; q8 o4 r8 d32 e32 f+32 g32 q5 b12 b12 b12 |"
          "q7 > e-4 < b-8 > e-8 | f8 a4 f8 | g8 g16 g16 @e ring; q8 b2.",
    "p3": "@3 v8 @e pluck; q8 r2 " + _run([("Eb", 2), ("F", 2), ("G", 2)], 67) + "v5 " + _run([("G", 2)], 67),
    "saw": "v9 @e lead; q7 r4 o2 q5 g12 g12 g12 q7 | e-4 e-4 | f4 f4 | g8 g16 g16 @e ring; q8 g2.",
    "tri": "q7 o3 g4 q5 g12 g12 g12 q7 | e-8 e-8 > e-8 < e-8 | f8 f8 > f8 < f8 | g8 g16 g16 q6 g2.",
    "drums": "v14 X16 v9 [S32]6 v12 S12 S12 S12 | X8 H8 S8 H8 | K8 H8 S8 S16 S16 |"
             "X8 K16 K16 X4 v11 S16 S16 S16 S16 v13 X4",
    "echo": ("p1", 3, 0.4),
}

# E flat - F - G, then F - G - A: the whole fanfare climbs one step higher than anyone expects.
CHEST_MYTHIC = {
    "name": "chest_mythic", "bpm": 150, "bars": 1, "beats": 16, "loop": False, "tail": 1.6, "rms": -16.0,
    "p1": "@1 v15 @e lead; q8 o4 g32 a32 b32 > c32 d32 e32 f+32 g32 a32 b32 > c32 d32 e32 f+32 g32 a32 |"
          "q7 @v14,10; o5 b-4 g8 b-8 | a8 > c4 < a8 | b8 > d4 < b8 | > c8 c8 | d8 d8 |"
          "e8 e16 e16 c+8 e8 @e ring; q8 a1",
    "p2": "@2 v11 @e lead; q8 r4 o4 g32 a32 b32 > c32 d32 e32 f+32 g32 |"
          "q7 e-4 < b-8 > e-8 | f8 a4 f8 | g8 b4 g8 | a8 a8 | b8 b8 |"
          "> c+8 c+16 c+16 < a8 > c+8 @e ring; q8 e1",
    "p3": "@3 v8 @e pluck; q8 r2 " + _run([("Eb", 2), ("F", 2), ("G", 2), ("F", 1), ("G", 1), ("A", 2)], 67) +
          "v7 " + _run([("A", 2)], 69) + "v4 " + _run([("A", 2)], 69),
    # Sparkles over the last chord.
    "p4": "@1 v6 @e short; q8 r2 r1 r1 r2 o6 " + "a32 > c+32 e32 < a32 " * 4 + "v4 " +
          "a32 > c+32 e32 < a32 " * 2 + "v2 " + "a32 > c+32 e32 < a32 " * 2,
    "saw": "v10 @e lead; q7 r2 o2 | e-4 e-4 | f4 f4 | g4 g4 | f4 | g4 | a8 a16 a16 a4 @e ring; q8 a1",
    "tri": "q7 o3 g4 g4 | e-8 e-8 > e-8 < e-8 | f8 f8 > f8 < f8 | g8 g8 > g8 < g8 | f8 > f8 | < g8 > g8 |"
           "< a8 a16 a16 a8 a8 q7 < a1",
    "drums": "v15 X8 v8 [S32]4 v11 [S32]8 | v14 X8 H8 S8 H8 | K8 H8 S8 H8 | K8 H8 S8 S16 S16 | X8 S8 | X8 S8 |"
             "X8 K16 K16 v13 S16 S16 S16 S16 v15 X4 v12 K8 S16 S16 v14 X2",
    "echo": ("p1", 3, 0.45),
}

CHEST_FANFARES = (CHEST_COMMON, CHEST_RARE, CHEST_EPIC, CHEST_LEGENDARY, CHEST_MYTHIC)

SONGS = {s["name"]: s for s in (MORNING_QUEST, RISE_AND_FIGHT, DREAD_OF_DAWN, VICTORY, TREASURE, *CHEST_FANFARES)}

# ---- sound effects ---------------------------------------------------------------------------------
# Each is a tiny score. bpm 150: l32 = 50 ms, l16 = 100 ms, l8 = 200 ms.

EFFECTS = {
    "cursor": {"seconds": 0.07, "p1": "@1 v9 @e short; o6 e32"},
    "confirm": {"seconds": 0.16, "p1": "@2 v11 @e short; o5 a32 > e16"},
    "cancel": {"seconds": 0.16, "p1": "@2 v9 @e short; o5 e32 < a16"},
    "slash": {"seconds": 0.22, "p1": "@0 v13 @e stab; @s-30,9; o7 c8", "drums": "v10 H16 O16"},
    "hit": {"seconds": 0.2, "drums": "v15 K16 S16", "p1": "@3 v10 @e short; @s-12,4; o4 a16"},
    "critical": {"seconds": 0.45, "p1": "@1 v14 @e stab; @a0,12,7,19; o5 c4", "p2": "@0 v10 @e stab; @s-24,14; o6 c4",
                 "drums": "v15 K16 X8."},
    "combo": {"seconds": 0.32, "p1": "@0 v12 @e short; @s-12,3; o6 e16 g16 b16", "drums": "v12 S16 S16 S16"},
    "shield_break": {"seconds": 0.6, "p1": "@1 v13 @e stab; @a12,7,0; o5 g8 e8 c8", "drums": "v15 X4 S8"},
    "focus": {"seconds": 0.6, "p1": "@2 v10 @e swell; @s24,30; @v30,0; o4 g2", "p2": "@0 v6 @e swell; @a0,7,12; o5 c2"},
    "potion": {"seconds": 0.45, "p1": "@1 v11 @e pluck; o5 c16 e16 g16 > c16 e8"},
    # The pull of the handle: the lock clacks twice, then a dominant chord climbs faster and louder and
    # stops on the brink. It never resolves; the fanfare of whatever comes out does that. Deliberately
    # the same for every chest, so it cannot hint at what is inside.
    "chest": {"seconds": 1.1,
              "p1": "@3 v10 @e short; q8 o3 g16 c16 @1 @e lead; v6 o4 d32 f+32 a32 > c32 v8 < a32 > c32 d32 f+32 "
                    "v11 d32 f+32 a32 > c32 v14 < a32 > c32 d32 f+32 r16",
              "p2": "r8 @0 v5 @e swell; q8 @s24,46; o4 d2 @s0; r16",
              "tri": "q8 o2 g16 r16 @s24,46; o3 d2 @s0; r16",
              "drums": "v13 T16 T16 v4 [H32]4 v7 [H32]4 v7 [S32]4 v11 [S32]4 R16"},
    "coin": {"seconds": 0.3, "p1": "@1 v11 @e bell; o6 e32 a32 > e8"},
    "equip": {"seconds": 0.2, "p1": "@1 v11 @e short; o5 c32 g32 > c16"},
    "error": {"seconds": 0.32, "p1": "@2 v11 q6 o3 a-16 r32 a-16"},
    "power_up": {"seconds": 0.7, "p1": "@1 v12 @e pluck; o5 c32 d32 e32 g32 a32 > c32 d32 e32 g8",
                 "p2": "@2 v6 @e pluck; o4 g32 a32 b32 > d32 e32 g32 a32 b32 > d8"},
    "boss_appear": {"seconds": 1.0, "tri": "q8 @s-18,50; o4 c2", "drums": "v13 X2",
                    "p1": "@0 v9 @e swell; @a0,1; o3 c2"},
    "defeat": {"seconds": 1.1, "drums": "v15 X4 X4 O4", "p1": "@2 v12 @e stab; @s-36,40; o5 c2",
               "tri": "q8 @s-24,40; o4 e2"},
}
