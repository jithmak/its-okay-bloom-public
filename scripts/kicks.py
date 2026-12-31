"""Finds the kick drum in the song, so that movement can follow the real sound. Needs no ffmpeg.

  kicks(67.0, 72.0)      [(song second, strength 0..1), ...]
  swell(t, list)         0..1, a soft push for every kick: quick but rounded rise, slow fall. t may be an array
"""
import os, sys, wave
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from song import MOVES

BEAT = 60/128                                            # the song is 128 BPM and starts on a beat
FPS = 24; RISE, FALL = 2/FPS, 0.17                       # seconds. The push starts two pictures before the kick, so it is at its top ON the kick and not after it
ON = lambda k: np.ceil(np.asarray(k, float)*FPS - 0.5 - 1e-6)/FPS      # the picture nearest to a kick (a beat is 11.25 pictures). Every kick then has one picture with the full push, so all look equally strong

def low_end(a, b):
    """Loudness of the lowest sounds (25-120 Hz) between two song seconds, 100 values per second."""
    song = MOVES
    with wave.open(song, "rb") as w:
        sr, ch, by = w.getframerate(), w.getnchannels(), w.getsampwidth(); w.setpos(int(a*sr)); raw = np.frombuffer(w.readframes(int((b-a)*sr)), np.uint8)
    raw = raw[:len(raw)//(by*ch)*by*ch].reshape(-1, by); x = np.zeros((len(raw), 4), np.uint8); x[:, 4-by:] = raw; x = (x.view("<i4")[:, 0]/2**31).reshape(-1, ch).mean(1)
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1/sr); X[(f < 25) | (f > 120)] = 0; x = np.fft.irfft(X, len(x)); h = sr//100; n = len(x)//h
    return np.sqrt((x[:n*h].reshape(n, h)**2).mean(1))

def kicks(a, b):
    """A kick is a beat where the low end jumps up and then drops away again."""
    a0 = max(0.0, a-1); e = low_end(a0, b+1); cut = lambda t, u: e[max(0, int((t-a0)*100)):max(1, int((u-a0)*100))]; out = []
    for k in range(int(np.ceil(a/BEAT - 1e-6)), int(b/BEAT)+1):
        t = k*BEAT; top = cut(t+0.05, t+0.14).mean(); before = cut(t-0.03, t+0.05).min(); after = cut(t+0.15, t+0.28).min()      # the bass ducks for a moment on both sides of a kick
        if top > 0.3 and top > 1.4*max(before, after): out.append((t, float(top)))
    m = max((s for _, s in out), default=1); return [(t, s/m) for t, s in out]

def swell(t, ks):
    t = np.asarray(t, float); y = np.zeros_like(t)
    for k, s in ks: u = t-ON(k)+RISE; r = np.clip(u/RISE, 0, 1); y += s*r*r*(3-2*r)*np.exp(-np.maximum(0, u-RISE)/FALL)
    return y

def flash(t, fall=0.8):
    """The light of a drop at time 0: half on the picture of the drop, full on the next one, then it fades."""
    x = min(max((t+1/FPS)*FPS/2, 0.0), 1.0); return x*x*(3-2*x)*float(np.exp(-max(t, 0.0)/fall))

if __name__ == "__main__":
    for t, s in kicks(60, 90): print(f"{t:8.3f}  {s:.2f}")
