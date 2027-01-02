#!/usr/bin/env python3
"""Keep songs and other heavy files out of the repository. Songs go to GitHub Releases.

  python scripts/check_no_song_data.py --staged          what the next commit adds (.githooks/pre-commit)
  python scripts/check_no_song_data.py --range BASE HEAD  every commit of a pull request or push (GitHub)

Looks at the contents, not only the name, and at every commit in between: a song that is added and
deleted again stays in the history and is downloaded by every clone. Files that were already in the
repository may stay, move or be deleted. Python standard library only.
"""
import subprocess
import sys

MAX_KB = 200
SONG_TYPES = {
    "aac", "aif", "aiff", "caf", "flac", "m4a", "mid", "midi", "mp3", "oga", "ogg", "opus", "wav", "wma",  # audio
    "sf2", "sf3", "sfz", "fxp", "als", "flp", "logicx",  # instruments and project files
    "mov", "mp4", "webm", "mkv",  # video
    "7z", "gz", "rar", "tar", "tgz", "xz", "zip",  # could hide any of them
}


def git(*args, data=None):
    return subprocess.run(["git", *args], input=data, stdout=subprocess.PIPE, check=True).stdout


def sounds_like_a_song(head):
    """The first bytes of a file, for a song that was given another name."""
    return (
        head[:4] in (b"OggS", b"fLaC", b"caff", b"MThd", b"FORM")
        or (head[:4] == b"RIFF" and head[8:12] in (b"WAVE", b"sfbk"))
        or head[:3] == b"ID3"
        or head[4:8] == b"ftyp"
    )


def problem(path, blob):
    size = int(git("cat-file", "-s", blob))
    kind = path.rsplit("/", 1)[-1].rsplit(".", 1)[-1].lower()
    if kind in SONG_TYPES:
        return "song or heavy file type (.%s, %d KB)" % (kind, max(1, size // 1024))
    if size > MAX_KB * 1024:
        return "%d KB, the limit is %d KB" % (size // 1024, MAX_KB)
    if sounds_like_a_song(git("cat-file", "blob", blob)[:16]):
        return "audio inside, whatever its name says"
    return None


def staged():
    """(path, blob) for what the next commit adds; a file that only moved keeps its blob and is left out."""
    has_head = subprocess.run(["git", "rev-parse", "-q", "--verify", "HEAD"], stdout=subprocess.DEVNULL).returncode == 0
    known = {line.split()[2].decode() for line in git("ls-tree", "-r", "HEAD").splitlines()} if has_head else set()
    for entry in git("ls-files", "-s", "-z").split(b"\0"):
        if entry:
            meta, path = entry.split(b"\t", 1)
            mode, blob, _ = meta.decode().split()
            if mode != "160000" and blob not in known:
                yield path.decode("utf-8", "replace"), blob


def added_between(base, head):
    """(path, blob) for everything new in any commit that head has and base does not."""
    objects = git("rev-list", "--objects", "--no-object-names", head, "--not", base).split()
    names = {}
    for line in git("rev-list", "--objects", head, "--not", base).splitlines():
        blob, _, path = line.partition(b" ")
        names[blob] = path.decode("utf-8", "replace")
    kinds = git("cat-file", "--batch-check=%(objecttype)", data=b"\n".join(objects) + b"\n").split()
    for blob, kind in zip(objects, kinds):
        if kind == b"blob":
            yield names.get(blob, ""), blob.decode()


def main(args):
    if args == ["--staged"]:
        files = staged()
    elif len(args) == 3 and args[0] == "--range":
        files = added_between(args[1], args[2])
    else:
        sys.exit(__doc__)
    bad = [(path, why) for path, why in ((p, problem(p, b)) for p, b in files) if why]
    if not bad:
        print("ok: no song data")
        return
    print("Songs and heavy files do not belong in this repository:")
    for path, why in bad:
        print("  %s  (%s)" % (path, why))
    print("Put the song on GitHub Releases and keep only the script that writes it (see README, Releases).")
    if args[0] == "--range":
        print("Deleting it in a later commit is not enough: take it out of the commit that added it.")
    sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
