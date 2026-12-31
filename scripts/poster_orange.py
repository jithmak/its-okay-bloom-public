"""The finished cover picture without the peach cube and with the orange of the video's bud in the petals. Reads renders/cover_clean.png, never writes to it. Needs numpy (Blender's own Python has it) and ffmpeg.
  /Applications/Blender.app/Contents/Resources/4.4/python/bin/python3.11 scripts/poster_orange.py OUT.png [strength, 1.3 = usual]"""
import os, subprocess, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); N = 3000; DARK, LIGHT = (1.56, 0.70, 0.74), (1.47, 0.83, 0.70)      # the orange of the bud in the video, measured at 3.75 s: redder in the shade
out = sys.argv[1]; much = float((sys.argv[2:] or ["1.3"])[0])
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(ROOT, "renders/cover_clean.png"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout; im = np.frombuffer(raw, np.uint8).reshape(N, N, 3).astype(np.float32)/255
step = lambda a, b, x: (lambda q: q*q*(3-2*q))(np.clip((x-a)/(b-a), 0, 1)); yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
def blur(a, r):
    for ax in (0, 1):
        for _ in range(3): c = np.cumsum(np.pad(a, [(r+1, r) if i == ax else (0, 0) for i in range(a.ndim)], mode="edge"), axis=ax, dtype=np.float64); a = ((np.take(c, range(2*r+1, c.shape[ax]), axis=ax) - np.take(c, range(0, c.shape[ax]-2*r-1), axis=ax))/(2*r+1)).astype(np.float32)
    return a
# the peach cube goes out
cx, cy, dy, r = 704, 1972, 215, 104; y0, y1, x0, x1 = cy-r, cy+r, cx-r, cx+r; d = np.hypot(xx[y0:y1, x0:x1]-cx, yy[y0:y1, x0:x1]-cy); k = (1-step(86, 103, d))[..., None]; grain = im[y0+dy:y1+dy, x0:x1] - blur(im[y0+dy:y1+dy, x0:x1], 6)
an = np.linspace(0, 2*np.pi, 48, endpoint=False); ring = np.stack([im[int(cy+107*np.sin(a))-5:int(cy+107*np.sin(a))+6, int(cx+107*np.cos(a))-5:int(cx+107*np.cos(a))+6].mean((0, 1)) for a in an]); ok = ring.mean(1) < 1.25*np.median(ring.mean(1)); an, ring = an[ok], ring[ok]; dist = 1/(np.hypot(xx[y0:y1, x0:x1, None]-cx-107*np.cos(an), yy[y0:y1, x0:x1, None]-cy-107*np.sin(an))**2+40)
im[y0:y1, x0:x1] = im[y0:y1, x0:x1]*(1-k) + (np.einsum('ijk,kl->ijl', dist, ring)/dist.sum(2)[..., None] + grain)*k      # the dark carried in from all round the cube, so no edge is left
# the orange: strongest where the petals were pink, reaching softly into the lilac. The blue pieces, the blue right side and the dark are left alone
R, G, B = im[..., 0], im[..., 1], im[..., 2]; L = im.mean(2); top = im.max(2)+1e-4; soft = blur(np.stack([(R-B)/top, L], 2), 10); warm = step(-0.26, 0.02, soft[..., 0]); own = step(-0.34, -0.10, (R-B)/top)*(1-step(0.16, 0.34, (R-B)/top)); body = step(0.12, 0.34, soft[..., 1]); keep = (1-0.8*step(0.70, 0.93, L))*(1-0.85*step(1750, 2350, xx + 0.45*(yy-1000))); w = np.clip(warm*own*body*keep*much, 0, 1.3)      # bright edges stay white, the red line round the petals stays as it was, the right side stays lilac and aqua
fine = L - blur(L, 9); im = im + (0.55*fine*np.minimum(w, 1))[..., None]      # the veins a little clearer
q = step(0.25, 0.68, L)[..., None]; tone = np.array(DARK, np.float32)*(1-q) + np.array(LIGHT, np.float32)*q; lum = L*(0.93-0.10*np.minimum(w, 1)) + 0.10*np.minimum(w, 1)*L*(1-q[..., 0]); warmc = lum[..., None]*tone; over = np.clip(warmc.max(2)-0.97, 0, None); warmc = np.minimum(warmc, 0.97) + over[..., None]*np.array([0, 0.55, 0.40], np.float32)      # brightest places turn to light peach, as in the video
im = im + (warmc-im)*(np.minimum(w, 1)*0.92)[..., None]
im = np.clip(im, 0, 1); subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{N}x{N}", "-i", "-", "-frames:v", "1", out], input=(im*255+0.5).astype(np.uint8).tobytes(), check=True); print("saved", out, "| petals made orange:", f"{float((w > 0.3).mean())*100:.0f}% of the picture")
