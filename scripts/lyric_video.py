"""Lays the lyrics over a finished video, with the times the artist tapped (assets/lyrics_times.json).
  python3 scripts/lyric_video.py IN.mp4 OUT.mp4 [--height 720]      1080 for the final
Beside the flower when one side of the picture is free, otherwise low in the middle. In 0.4 s, out 0.6 s. The sound is copied."""
import json, os, re, subprocess, sys
import numpy as np
from PIL import Image, ImageFilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lyric_styles import words, part, ROOT, THIN, W, H, INK, PEACH
av = sys.argv[1:]; src, out = av[0], av[1]; OH = int(av[av.index("--height")+1]) if "--height" in av else 720; OW = OH*16//9; FPS = 24
L = json.load(open(os.path.join(ROOT, "assets/lyrics_times.json")))
WF = os.path.join(ROOT, "assets/lyrics_words.json"); TAP = json.load(open(WF)) if os.path.exists(WF) else []; LAG = 0.07      # a finger is this late after the ear
for l in L: l["text"] = l["line"].replace("\u2019", "'").translate({ord(c): None for c in ",.?!\"-"})
def under(t0, t1):
    """The brightness under a line while it is on: 4 pictures, at 1/10 of 1920 x 1080."""
    out = []
    for t in np.linspace(t0+0.1, max(t0+0.1, t1-0.1), 4):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", src, "-frames:v", "1", "-vf", "scale=192:108,format=gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        out.append(np.frombuffer(raw, np.uint8).reshape(108, 192))
    return np.stack(out)
def busy(g, spec):
    """Share of the place of a line (and a little round it) where petals are."""
    rows, size, x, y, _ = spec; wd = max(words(r, size, 0, 0, "l")[1][-1][1] for r in rows); a, b = int((x-wd/2-40)/10), int((x+wd/2+40)/10)+1
    return float((g[:, max(0, int((y-25)/10)):int((y+len(rows)*size*1.18+25)/10)+1, max(0, a):b] > 60).mean())
def syllables(w):
    """About how many beats of the mouth a word takes: groups of vowels, without a silent e at the end."""
    w = w.lower().split("'")[0]; n = len(re.findall("[aeiouy]+", w)); return max(1, n - (n > 1 and w.endswith("e") and not w.endswith("le")))
def wrap(text, size, width):
    rows = [[]]
    for w in text.split():
        if rows[-1] and words(" ".join(rows[-1]+[w]), size, 0, 0, "l")[1][-1][1] > width: rows.append([])
        rows[-1].append(w)
    return [" ".join(r) for r in rows]
def small(m): return np.asarray(m.resize((OW, OH), Image.LANCZOS), np.float32)/255
def build(rows, size, x, y, side):
    """One mask for each word of a line, with its place in the picture cut out."""
    out = []
    for n, row in enumerate(rows):
        m, pos = words(row, size, x, y+int(n*size*1.18), side)
        out += [(part(m, a, b), syllables(w)) for (a, b), w in zip(pos, row.split())]
    full = Image.new("L", (W, H))
    for m, _ in out: full.paste(255, (0, 0), m)
    x0, y0, x1, y1 = full.getbbox(); box = (max(0, x0-50), max(0, y0-50), min(W, x1+50), min(H, y1+50)); k = OW/W; B = tuple(int(v*k) for v in box)
    cut = lambda im: small(im)[B[1]:B[3], B[0]:B[2]]
    return B, [(cut(m), cut(m.filter(ImageFilter.GaussianBlur(18))), n) for m, n in out], (np.clip(cut(full.filter(ImageFilter.GaussianBlur(5)))*2.4, 0, 1), np.clip(cut(full.filter(ImageFilter.GaussianBlur(24)))*3.5, 0, 1))      # words, then two shadows: close round the letters, and wide
prev = None; shown = []
for i, l in enumerate(L):
    first = lambda j: min([L[j]["start"]] + [x for x in (TAP[j] if j < len(TAP) and TAP[j] else []) if x is not None]); t0 = first(i)-0.15; t1 = min(l["end"]+0.4, first(i+1)-0.15 if i+1 < len(L) else 1e9); g = under(t0, t1); sides = {}
    for s_, x in (("l", 390), ("r", 1530)):
        rows = wrap(l["text"], 67, 560)
        if len(rows) <= 4: sides[s_] = (rows, 67, x, 540-int(len(rows)*67*1.18/2), "m")
    ok = {k: busy(g, v) for k, v in sides.items()}; ok = {k: v for k, v in ok.items() if v < 0.07}
    side = None if not ok else prev if prev in ok else min(ok, key=ok.get)
    if side: spec = sides[side]
    else: rows = wrap(l["text"], 55, 1640); spec = (rows, 55, 960, 950-int((len(rows)-1)*55*1.18), "m")
    prev = side; bright = min(1.0, busy(g, spec)*2); shown.append((t0, t1, *build(*spec), bright, not side))
    print(f"[lyrics] line {i+1:2d} {l['start']:5.1f}s {'left' if side == 'l' else 'right' if side else 'low'}", flush=True)
ink, peach, warm = (np.array(c, np.float32) for c in (INK, PEACH, (255, 110, 70)))
ease = lambda x: (lambda x: x*x*(3-2*x))(min(max(x, 0.0), 1.0))
floor = (np.clip((np.arange(OH)/OH-0.66)/0.30, 0, 1)**1.3).astype(np.float32)[:, None, None]      # the foot of the picture, where the low lines are
def draw(pic, t):
    band = max([min(max((t-t0+0.3)/0.6, 0), 1)*min(max((t1+0.5-t)/0.7, 0), 1)*b for t0, t1, B, ws, sh, b, low in shown if low] + [0])      # it stays from one line to the next, so it never pumps
    if band > 0: n = int(OH*0.66); pic[n:] = (pic[n:]*(1-0.52*band*floor[n:])).astype(np.uint8)
    for i, (t0, t1, B, ws, (near, wide), bright, low) in enumerate(shown):
        if not t0 <= t < t1: continue
        fall = min(0.6, 0.45*(t1-t0)); k = ease((t-t0)/0.4)*ease((t1-t)/fall); dy = int(round(8*(1-ease((t-t0)/0.6))*OH/1080))
        x0, y0, x1, y1 = B; y0 += dy; y1 = min(OH, y1+dy); h = y1-y0; area = pic[y0:y1, x0:x1].astype(np.float32); area *= 1 - k*np.maximum((0.20 + 0.55*bright)*near[:h], (0.10 + 0.42*bright)*wide[:h])[..., None]
        start, end = L[i]["start"], L[i]["end"]; total = sum(n for *_, n in ws); at = start
        tap = TAP[i] if i < len(TAP) and TAP[i] and len(TAP[i]) == len(ws) and None not in TAP[i] else None
        when = [x-LAG for x in tap] if tap else [start + (end-start)*0.92*sum(n for *_, n in ws[:j])/total for j in range(len(ws))]
        off = [*when[1:], max(end if not tap else when[-1]+0.6, when[-1]+0.25)]
        for (m, g, n), at, to in zip(ws, when, off):
            lit = ease((t-at+0.03)/0.10)*(1-ease((t-to+0.03)/0.10)); been = ease((t-at+0.03)/0.10)
            col = ink + (peach-ink)*lit; a = (k*(0.62 + 0.18*bright + (0.33 - 0.13*bright)*been)*m[:h])[..., None]; area += a*(col-area)
            if lit > 0: area += (255-area)*(warm/255)*(0.20*k*lit*g[:h])[..., None]
        pic[y0:y1, x0:x1] = np.clip(area, 0, 255).astype(np.uint8)
    return pic
r = subprocess.Popen(["ffmpeg", "-v", "error", "-i", src, "-vf", f"scale={OW}:{OH}:flags=lanczos", "-r", str(FPS), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
w = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OW}x{OH}", "-r", str(FPS), "-i", "-", "-i", src, "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-crf", "15" if OH >= 1080 else "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
f = 0
while True:
    buf = r.stdout.read(OW*OH*3)
    if len(buf) < OW*OH*3: break
    w.stdin.write(draw(np.frombuffer(buf, np.uint8).reshape(OH, OW, 3).copy(), f/FPS).tobytes()); f += 1
w.stdin.close(); assert w.wait() == 0 and r.wait() == 0; print(f"[lyrics] {f} pictures -> {out}")
