"""The one place that says which song file is used.
SOUND: the artist's full Master v6, exported 26 December 14:58 (48 kHz, 180 s, same timing as v5). Heard in the video and used to time the lyrics.
MOVES: what the kicks are read from. It stays Master v5, so scenes that are already approved cannot change.
The song is shorter than the video (187.5 s), so silence is added at the end (apad)."""
import os
A = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets"); wav = lambda v: os.path.join(A, f"It's Okay - Zephyr Remix (Master {v}).wav"); MOVES, SOUND = wav("v5"), wav("v6")
