"""Command line:

  python -m komorebi list                                   the song styles and ambiences
  python -m komorebi render SONG [-a AMBIENCE] [-s SECONDS] [--seed N] [-o out.wav]
                            [--arranged]                  with a form and an ending (the styles under "arranged" in list)
  python -m komorebi songs [-s SECONDS] [-o songs/]         one take of every style (Ogg Vorbis)
  python -m komorebi demo [-o dir]                          every style, 15 s, with a fitting ambience (WAV)
  python -m komorebi alarm [-o dir] [--prefix NAME]         the warm styles as seamless alarm-tone loops
  python -m komorebi fetch                                  downloads the recorded orchestra and piano (about 1.5 GB)
  python -m komorebi scores [NAME ...] [-o scores/] [--wav] horror and emotional game music: loops, stems, stingers
  python -m komorebi chiptune [-o dir] [--prefix NAME]      the 8-bit songs and sound effects (Ogg, AAC, CAF)
"""
import argparse
import os

import numpy as np

from . import engine

# A fitting ambience for each style when none is given.
DEFAULT_AMBIENCE = {"sunrise": "birds", "citypop": "waves", "dream": "wind", "rainy": "rain", "nostalgic": "train",
                    "jazzhop": "city", "bossa": "waves", "cyber": "rain", "kalimba": "birds", "cinematic": "wind",
                    "lofipiano": "rain", "folk": "birds", "futurefunk": "city", "ambient": "wind", "waltz": "chimes",
                    "nukumori": "birds", "ocarina": "wind", "lullaby": "chimes", "hearth": "kitchen", "toybox": "birds"}


def main():
    ap = argparse.ArgumentParser(prog="komorebi")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("render")
    r.add_argument("song", choices=sorted(engine.SONGS))
    r.add_argument("-a", "--ambience", choices=sorted(engine.AMBIENCES), default=None)
    r.add_argument("-s", "--seconds", type=float, default=15)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("-o", "--out", default=None)
    r.add_argument("--arranged", action="store_true", help="intro, A, B, a real ending, mastered to -16 LUFS (not every style yet: see list)")
    s = sub.add_parser("songs")
    s.add_argument("-s", "--seconds", type=float, default=30)
    s.add_argument("-o", "--out", default="songs")
    d = sub.add_parser("demo")
    d.add_argument("-o", "--out", default="demo")
    a = sub.add_parser("alarm")
    a.add_argument("-o", "--out", default="alarm-tones")
    a.add_argument("--prefix", default="komorebi")
    c = sub.add_parser("chiptune")
    c.add_argument("-o", "--out", default="chiptune")
    c.add_argument("--prefix", default="adv")
    sub.add_parser("fetch")
    g = sub.add_parser("scores")
    g.add_argument("names", nargs="*")
    g.add_argument("-o", "--out", default="scores")
    g.add_argument("--wav", action="store_true", help="24-bit WAV instead of Ogg")
    args = ap.parse_args()

    if args.cmd == "list":
        print("songs:", " ".join(engine.SONGS))
        print("ambiences:", " ".join(engine.AMBIENCES))
        from . import arrange, samples, scores
        print("arranged:", " ".join(arrange.STYLES))
        print("scores:", " ".join(scores.SCORES))
        print("stingers:", " ".join(scores.STINGERS))
        print("orchestra:", " ".join(samples.INSTRUMENTS), "" if samples.available() else "(run: python -m komorebi fetch)")
        print("one-shots:", " ".join(samples.HITS))
    elif args.cmd == "fetch":
        from . import samples
        print(samples.fetch())
    elif args.cmd == "scores":
        from . import samples, scores
        unknown = [n for n in args.names if n not in scores.SCORES and n not in scores.STINGERS]
        if unknown:
            ap.error(f"unknown: {' '.join(unknown)} (choose from {' '.join([*scores.SCORES, *scores.STINGERS])})")
        if not samples.available():
            ap.error("the orchestra isn't here yet: python -m komorebi fetch  (about 1.5 GB)")
        for row in scores.export(args.out, args.names, args.wav):
            print("%-18s %6.2f s  %-8s %6.1f LUFS  peak %5.1f dB  %8d bytes  %s" % row, flush=True)
    elif args.cmd == "render":
        rng = np.random.default_rng(args.seed)
        amb = args.ambience or DEFAULT_AMBIENCE.get(args.song, "none")
        out = args.out or f"{args.song}-{args.seed}.wav"
        if args.arranged:
            from . import arrange
            try:
                music = arrange.song(args.seconds, args.song, rng)
            except ValueError as e:
                ap.error(str(e))
            print(arrange.render(out, music, engine.AMBIENCES[amb](args.seconds, rng)))
            return
        print(engine.render(out, engine.song(args.seconds, args.song, rng), engine.AMBIENCES[amb](args.seconds, rng)))
    elif args.cmd == "songs":
        import soundfile
        os.makedirs(args.out, exist_ok=True)
        for i, name in enumerate(engine.SONGS, 1):
            rng = np.random.default_rng(100 + i)
            tmp = os.path.join(args.out, f"{name}.wav")
            engine.render(tmp, engine.song(args.seconds, name, rng), engine.AMBIENCES["none"](args.seconds, rng))
            data, sr = soundfile.read(tmp)
            path = os.path.join(args.out, f"{i:02d}-{name}.ogg")
            soundfile.write(path, data, sr, format="OGG", subtype="VORBIS", compression_level=0.4)
            os.remove(tmp)
            print(path)
    elif args.cmd == "demo":
        os.makedirs(args.out, exist_ok=True)
        for i, name in enumerate(engine.SONGS, 1):
            rng = np.random.default_rng(7 + i)
            amb = DEFAULT_AMBIENCE.get(name, "none")
            print(engine.render(os.path.join(args.out, f"{i}-{name}.wav"), engine.song(15, name, rng), engine.AMBIENCES[amb](15, rng)), amb)
    elif args.cmd == "chiptune":
        from . import chip_area_songs, chip_songs, chiptune
        for row in chiptune.export(args.out, chip_songs.SONGS, chip_songs.EFFECTS, prefix=args.prefix):
            print("%-14s %-6s %6.2f s  ogg %7d  ios %7d" % row)
        # Per-area battle / area-boss themes: lighter encoding keeps the app small.
        for row in chiptune.export(args.out, chip_area_songs.AREA_SONGS, {}, prefix=args.prefix,
                                   rate=22050, ogg_compression=0.75, aac_bitrate=40000):
            print("%-20s %-6s %6.2f s  ogg %7d  ios %7d" % row)
    elif args.cmd == "alarm":
        for row in engine.alarm_tones(args.out, prefix=args.prefix):
            print("%-8s %-7s %2d bars %5.1f s %8d bytes" % row)


if __name__ == "__main__":
    main()
