"""Writing the app audio formats on any system: Ogg Vorbis, CAF and AAC.

For CAF and AAC, macOS's afconvert is used where it exists, soundfile (CAF) and ffmpeg (AAC) elsewhere.
"""
import shutil
import subprocess


def write_ogg(path, x, rate, compression_level):
    """Ogg Vorbis, written in blocks: libsndfile overflows Windows' 1 MB stack on a long single write."""
    import soundfile
    channels = 1 if x.ndim == 1 else x.shape[1]
    with soundfile.SoundFile(path, "w", rate, channels, format="OGG", subtype="VORBIS",
                             compression_level=compression_level) as f:
        for i in range(0, len(x), 4096):
            f.write(x[i:i + 4096])


def to_caf(wav, caf):
    """16-bit little-endian PCM CAF from a 16-bit WAV."""
    if shutil.which("afconvert"):
        subprocess.run(["afconvert", "-f", "caff", "-d", "LEI16", wav, caf], check=True)
        return
    import soundfile
    pcm, rate = soundfile.read(wav, dtype="int16")
    soundfile.write(caf, pcm, rate, format="CAF", subtype="PCM_16", endian="LITTLE")


def to_m4a(wav, m4a, bitrate):
    """AAC in an m4a container from a WAV."""
    if shutil.which("afconvert"):
        subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", str(bitrate), wav, m4a], check=True)
    elif shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav, "-c:a", "aac", "-b:a", str(bitrate), m4a], check=True)
    else:
        raise RuntimeError("writing AAC needs afconvert (macOS) or ffmpeg on the PATH")
