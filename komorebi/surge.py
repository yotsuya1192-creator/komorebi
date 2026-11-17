"""Surge XT (GPL3 synth; what you make with it is yours) played from Python through Spotify's pedalboard.

Surge's VST3 state is its patch: the bytes of an .fxp after the 60-byte FXP header, wrapped by JUCE in
VST3PluginState XML. load(patch) builds that state so any factory or third-party patch can be used.
"""
import os
import re
import struct
import numpy as np

ROOT = os.environ.get("KOMOREBI_SURGE") or os.path.expanduser("~/.wakeframe-tools/surge-xt")
VST3 = os.path.join(ROOT, "plugins", "Surge XT.vst3")
DATA = os.path.join(ROOT, "SurgeXTData")
SR = 44100
_A = ".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"


def _jenc(data):
    """JUCE MemoryBlock::toBase64Encoding: '<size>.' then 6 bits at a time, least significant bit first."""
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    bits = np.concatenate([bits, np.zeros(-len(bits) % 6, dtype=np.uint8)]).reshape(-1, 6)
    idx = bits @ (1 << np.arange(6))
    return f"{len(data)}." + "".join(np.array(list(_A))[idx])


def patch_path(name):
    """'Leads/Classic Lead 1' or a path -> .fxp path (factory first, then third party)."""
    if os.path.exists(name):
        return name
    for base in ("patches_factory", "patches_3rdparty"):
        p = os.path.join(DATA, base, name + ".fxp")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


_plugins = {}


def instrument(patch, key=None):
    """A Surge XT instance with this patch loaded. Instances are cached per key (default: the patch)."""
    import pedalboard
    key = key or patch
    if key in _plugins:
        return _plugins[key]
    p = pedalboard.load_plugin(VST3)
    # JUCE appends its own (empty) private data block after the plugin's bytes
    chunk = open(patch_path(patch), "rb").read()[60:] + b"\0" * 16 + b"JUCEPrivateData"
    xml = ('<?xml version="1.0" encoding="UTF-8"?> <VST3PluginState><IComponent>'
           + _jenc(chunk) + "</IComponent></VST3PluginState>").encode()
    p.raw_state = b"VC2!" + struct.pack("<I", len(xml)) + xml + b"\0"
    # Surge queues the patch and swaps it in on the next audio block
    p([], duration=0.1, sample_rate=SR, num_channels=2, reset=False)
    _plugins[key] = p
    return p


def play(patch, notes, seconds, params=None, key=None):
    """notes: [(start s, length s, midi, velocity 0-1)] -> (n, 2) float array."""
    p = instrument(patch, key)
    for k, v in (params or {}).items():
        setattr(p, k, v)
    msgs = []
    for start, length, m, vel in notes:
        v = int(np.clip(round(vel * 127), 1, 127))
        msgs.append(((0x90, int(m), v), start))
        msgs.append(((0x80, int(m), 0), start + length))
    msgs.sort(key=lambda e: (e[1], e[0][0] == 0x90))
    p.reset()
    out = p([(bytes(b), t) for b, t in msgs], duration=seconds, sample_rate=SR, num_channels=2, buffer_size=512, reset=False)
    return np.asarray(out, dtype=float).T
