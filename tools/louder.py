"""Turns a finished song up without letting it break up: python tools/louder.py in.wav out.wav [LUFS, default -10]

The short peaks (mostly drum hits) are rounded off first, then a look-ahead limiter catches the rest, and the gain is
searched for until the whole song measures the loudness asked for. Give it the WAV a song script writes, not an .m4a.
"""
import sys
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from komorebi import space as P

CEILING = -2.2       # dBFS, true peak: AAC overshoots a loud song by up to 2 dB (write it at 320 kbps)


def rounded(x, top):
    """Clean up to 70% of top, then bending smoothly toward it. Four times oversampled, so it adds no harsh aliasing."""
    y = resample_poly(x.astype(np.float32), 4, 1, axis=0)
    knee = 0.7 * top
    over = np.abs(y) > knee
    y[over] = np.sign(y[over]) * (knee + (top - knee) * np.tanh((np.abs(y[over]) - knee) / (top - knee)))
    return resample_poly(y, 1, 4, axis=0)[: len(x)].astype(float)


def louder(x, target=-10.0):
    """-> (the louder song, how far the limiter pulled down at each frame, in dB)."""
    top = 10 ** ((CEILING + 1.5) / 20)               # the rounding may leave 1.5 dB for the limiter to do
    gain = target - P.lufs(x)
    for _ in range(4):
        y = rounded(x * 10 ** (gain / 20), top)
        g = P.limit_gain(y, CEILING)
        out = y * g[:, None]
        miss = target - P.lufs(out)
        if abs(miss) < 0.05:
            break
        gain += miss * 1.2
    return out, 20 * np.log10(g)


if __name__ == "__main__":
    song, rate = sf.read(sys.argv[1])
    assert rate == P.SR, f"expected {P.SR} Hz, got {rate}"
    want = float(sys.argv[3]) if len(sys.argv) > 3 else -10.0
    loud, pulled = louder(song, want)
    sf.write(sys.argv[2], loud.astype(np.float32), rate, subtype="PCM_16")
    print(f"{P.lufs(song):.1f} -> {P.lufs(loud):.1f} LUFS, true peak {P.true_peak(loud):.1f} dB, "
          f"limiter: {np.percentile(pulled, 1):.1f} dB at its busiest 1%, {np.mean(pulled < -1) * 100:.0f}% of the time over 1 dB")
