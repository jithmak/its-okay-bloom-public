"""The three 9:16 clips for the phone, cut from the lossless pictures of the final render. final_v1.mp4 is not touched.
  python3 scripts/vertical_clips.py teaser|release|singing OUT.mp4 [--clean]        --clean leaves the title out
  python3 scripts/vertical_clips.py teaser|release|singing OUT.jpg --sheet          a few pictures to look at first
No words in the picture, only the title and credit at the end (the artist, 27 December). Every cut sits on a beat (128 BPM). The quiet part ends before 85.9 s, where the voice comes back."""
import os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lyric_styles as L
from song import SOUND
ROOT, FPS, W, H, CW = L.ROOT, 24, 1080, 1920, 608; L.W, L.H = W, H      # the letters are drawn on the tall picture
PARTS = [("1_grow", 0, 804), ("2_into", 804, 1260), ("3_bloom", 360, 720), ("4_break", 12, 462), ("5_return", 0, 1080), ("6_drop", 12, 732), ("7_warm", 0, 630)]      # as in render_final.py
def source(g):
    for n, a, b in PARTS:
        if g < b-a: return os.path.join(ROOT, "video/frames/final", n, f"f{a+g:04d}.png")
        g -= b-a
# where the middle of the tall picture is in the wide one: (picture, x). Same picture twice = a cut there, otherwise it glides
MIDDLE = [(878, 975), (985, 1005), (1100, 1005), (1175, 1030), (1260, 1030), (1260, 1165), (1350, 1165), (1575, 1032), (1710, 1032), (1710, 1010), (1845, 1010), (1845, 975), (1980, 962), (2064, 962), (3105, 1045), (3200, 1060), (3340, 1025), (3420, 1015)]
def middle(g):
    for (a, x), (b, y) in zip(MIDDLE, MIDDLE[1:]):
        if a <= g < b: k = (g-a)/(b-a); return x+(y-x)*k*k*(3-2*k)
    return MIDDLE[-1][1]
def text(rows, size, y): return [L.words(r, size, W/2, y+int(n*size*1.25), "m")[0] for n, r in enumerate(rows)]
def art(name, width, y):
    im = Image.open(os.path.join(ROOT, "assets", name)).convert("RGBA"); a = im.getchannel("A"); a = a.crop(a.getbbox()); a = a.resize((width, round(a.height*width/a.width)), Image.LANCZOS)
    m = Image.new("L", (W, H)); m.paste(a, ((W-width)//2, y)); return m
def date(size, y):
    """30th December, with a small raised th."""
    big, up = ImageFont.truetype(L.THIN, size), ImageFont.truetype(L.THIN, round(size*0.52)); run = [(c, big, 0) for c in "30"] + [(c, up, 0.06) for c in "th"] + [(None, big, 0)] + [(c, big, 0) for c in "December"]
    step = lambda c, f: size*0.42 if c is None else f.getlength(c)+f.size*0.04
    m = Image.new("L", (W, H)); d = ImageDraw.Draw(m); x = W/2-sum(step(c, f) for c, f, _ in run)/2
    for c, f, down in run:
        if c: d.text((x, y+size*down), c, font=f, fill=255)
        x += step(c, f)
    return m
asset = lambda k: next(f for f in sorted(os.listdir(os.path.join(ROOT, "assets"))) if k(f))
TITLE, NAMES, LOGO = asset(lambda f: f.endswith("Tittle_new.png")), asset(lambda f: f.startswith("Audien")), asset(lambda f: f.startswith("jithm"))
def credit(y): return [art(TITLE, 500, y), art(NAMES, 560, y+92), *text(["remix by"], 32, y+140), art(LOGO, 250, y+184)]
# pieces of the song in pictures; then masks, seconds in, seconds out (of the clip), colour. All stays above y 1550: below that the apps lay their own text over the picture
CLIPS = {"teaser": ([(1575, 2058)], lambda: [(credit(1290), 17.2, 99, L.INK), ([date(84, 330)], 17.8, 99, L.PEACH)]),
         "release": ([(3105, 3510)], lambda: [(credit(1310), 13.2, 99, L.INK)]),      # only the second drop, one take: the pause before it, then its 8 bars (the artist, 27 December)
         "singing": ([(878, 1350)], lambda: [(credit(1310), 16.0, 99, L.INK)])}      # the first chorus: from the breath before it to two bars after the last word
def sound(pieces):
    """The pieces of the song, joined with 10 ms of overlap so that nothing clicks."""
    R, X = 48000, 480; a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", SOUND, "-ac", "2", "-ar", str(R), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32).reshape(-1, 2)
    out = np.zeros((sum(e-s for s, e in pieces)*R//FPS, 2), np.float32); at = 0; up = np.linspace(0, 1, X, dtype=np.float32)[:, None]
    for i, (s, e) in enumerate(pieces):
        lead = X if i else 0; p = a[s*R//FPS-lead:e*R//FPS].copy()
        if i: p[:X] *= up; out[at-X:at] *= 1-up
        out[at-lead:at-lead+len(p)] += p; at += (e-s)*R//FPS
    n = {878: 7200, 3105: 48}.get(pieces[0][0], 240); out[:n] *= np.linspace(0, 1, n, dtype=np.float32)[:, None]      # no click at the start
    n = int((1.5 if pieces[0][0] == 3105 else 0.7)*R); out[-n:] *= np.linspace(1, 0, n, dtype=np.float32)[:, None]**1.5; return out
ease = lambda x: (lambda x: x*x*(3-2*x))(min(max(x, 0.0), 1.0))
def main():
    name, out = sys.argv[1:3]; pieces, make = CLIPS[name]; order = [g for s, e in pieces for g in range(s, e)]; N = len(order); words = []
    for ms, a, b, col in ([] if "--clean" in sys.argv else make()):
        m = np.max([np.asarray(x) for x in ms], 0); full = Image.fromarray(m); blur = lambda r, k: np.clip(np.asarray(full.filter(ImageFilter.GaussianBlur(r)), np.float32)/255*k, 0, 1)
        ys = np.where(m.any(1))[0]; y0, y1 = max(0, ys[0]-90), min(H, ys[-1]+90); words.append((m[y0:y1].astype(np.float32)/255, np.maximum(0.55*blur(7, 2.4), 0.5*blur(34, 3.2))[y0:y1], y0, y1, a, b, np.array(col, np.float32)))
    def picture(i):
        x = middle(order[i]) - CW/2; im = Image.open(source(order[i])).convert("RGB").resize((W, H), Image.LANCZOS, box=(x, 0, x+CW-0.5, 1080)); t = i/FPS
        if not any(a <= t < b for *_, a, b, _ in words): return im
        p = np.asarray(im, np.float32).copy()
        for m, sh, y0, y1, a, b, col in words:
            k = ease((t-a)/0.5)*ease((b-t)/0.5)
            if k > 0: z = p[y0:y1]; z *= 1-k*sh[..., None]; z += (0.95*k*m)[..., None]*(col-z)
        return Image.fromarray(np.clip(p, 0, 255).astype(np.uint8))
    if "--sheet" in sys.argv:
        at = sorted({0, 30, 47, 60, *range(90, N, 48), N-60, N-1, *([375, 383, 420] if name == "singing" else [])}); s = Image.new("RGB", (len(at)//2*280+280, 980), (90, 90, 90))
        for n, i in enumerate(at): s.paste(picture(i).resize((270, 480), Image.LANCZOS), (n % (len(at)//2+1)*280, n//(len(at)//2+1)*490))
        s.save(out, quality=90); return print(N, "pictures,", N/FPS, "s,", at)
    raw = out+".wav"; subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", "-", "-c:a", "pcm_s24le", raw], input=sound(pieces).tobytes(), check=True)
    w = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", raw, "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                          "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for i in range(N): w.stdin.write(picture(i).tobytes())
    w.stdin.close(); assert w.wait() == 0; os.remove(raw); print(f"[vertical] {name}: {N} pictures, {N/FPS:.2f} s -> {out}")
main()
