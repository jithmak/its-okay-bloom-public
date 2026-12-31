"""The final render: 4,500 pictures in full HD, then the title, then the video with the song. Run it again after any stop: it carries on.
  caffeinate -is python3 scripts/render_final.py           the whole video, about 10.5 hours     -> video/final_v1.mp4
  python3 scripts/render_final.py --test                   two pictures of each part, to see that everything starts
Live bar: python3 scripts/progress.py final 4500. Every Blender draws at most 25 pictures and then a fresh one takes over (memory grows with every picture: two reached 31 and 19 GB on 27 December). Lyrics are not in yet."""
import os, subprocess, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from song import SOUND
BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender"); TEST = "--test" in sys.argv; FPS, AT_ONCE, CHUNK, STALL, MOST_GB = 24, 2, 25, 900, 9
OUT = os.path.join(ROOT, "video", "frames", "final_test" if TEST else "final")
# name, script, first and last picture (+1) as that script numbers them. In the order of the video
PARTS = [("1_grow", "grow2_clip.py", 0, 804), ("2_into", "into_clip.py", 804, 1260), ("3_bloom", "bloom_clip.py", 360, 720), ("4_break", "break_clip.py", 12, 462),
         ("5_return", "return_clip.py", 0, 1080), ("6_drop", "drop2_clip.py", 12, 732), ("7_warm", "warm_clip.py", 0, 630)]
assert sum(b-a for *_, a, b in PARTS) == 4500
if TEST: PARTS = [(n, s, (a+b)//2, (a+b)//2+2) for n, s, a, b in PARTS[:-1]] + [("7_warm", "warm_clip.py", 500, 502)]
def good(p):
    try: Image.open(p).load(); return True
    except Exception: return False
def gigabytes(pid):
    """Memory a Blender holds, compressed and swapped included."""
    m = (subprocess.run(["top", "-l", "1", "-pid", str(pid), "-stats", "mem"], capture_output=True, text=True).stdout.split() or ["0"])[-1].rstrip("+-")
    return float(m[:-1])*{"K": 1e-6, "M": 1e-3, "G": 1}[m[-1]] if m[-1:] in ("K", "M", "G") else 0
def chunk(job):
    name, script, a, b = job; out = os.path.join(OUT, name); os.makedirs(out, exist_ok=True); have = lambda: sum(os.path.exists(f"{out}/f{f:04d}.png") for f in range(a, b)); fails = 0
    while have() < b-a and fails < 4:
        before = have(); log = f"{out}/log_{a:04d}.log"
        with open(log, "w") as l:
            p = subprocess.Popen([BLENDER, "-b", "--factory-startup", "-P", os.path.join(HERE, script), "--", "--range", f"{a/FPS},{b/FPS}", "--out", out, "--res", "1920", "--samples", "24"], stdout=l, stderr=subprocess.STDOUT)
            while p.poll() is None:
                time.sleep(5)
                if time.time()-os.path.getmtime(log) > STALL: p.kill(); p.wait(); print(f"[final] {name} {a}: frozen, started again", flush=True)
                elif gigabytes(p.pid) > MOST_GB: p.kill(); p.wait(); print(f"[final] {name} {a}: took too much memory, started again", flush=True)
        for f in range(a, b):      # a Blender stopped while saving leaves half a picture, which must be drawn again
            png = f"{out}/f{f:04d}.png"
            if os.path.exists(png) and not good(png): os.remove(png); print("[final] half picture removed", png, flush=True)
        fails = 0 if have() > before else fails+1
    print(f"[final] {name} {a}-{b}: {have()} of {b-a}, {time.strftime('%H:%M')}", flush=True)
jobs = [(n, s, x, min(x+CHUNK, b)) for n, s, a, b in PARTS for x in range(a, b, CHUNK)]
for n, s, a, b in PARTS:      # a picture cut off by a stop would be taken as done, so look at them all first
    for f in range(a, b):
        p = f"{OUT}/{n}/f{f:04d}.png"
        if os.path.exists(p) and not good(p): os.remove(p); print("[final] broken picture removed", p)
with ThreadPoolExecutor(AT_ONCE) as pool: list(pool.map(chunk, jobs))
bad = [f"{n}/f{f:04d}" for n, s, a, b in PARTS for f in range(a, b) if not good(f"{OUT}/{n}/f{f:04d}.png")]
if bad: sys.exit(f"[final] NOT FINISHED, {len(bad)} pictures missing, first {bad[:5]}. Run the same command again.")
titled = os.path.join(ROOT, "video", "frames", os.path.basename(OUT)+"_title")
subprocess.run([sys.executable, os.path.join(HERE, "title_video.py"), f"{OUT}/7_warm", titled], check=True, cwd=HERE)
dirs = [(f"{OUT}/{n}", a, b-a) for n, s, a, b in PARTS[:-1]] + [(titled, PARTS[-1][2], PARTS[-1][3]-PARTS[-1][2])]
inp = sum((["-framerate", str(FPS), "-start_number", str(a), "-i", f"{d}/f%04d.png"] for d, a, n in dirs), []) + ["-i", SOUND]
flt = ";".join(f"[{i}:v]trim=end_frame={n},settb=1/{FPS},setpts=N,format=yuv420p[v{i}]" for i, (_, _, n) in enumerate(dirs)) + ";" + "".join(f"[v{i}]" for i in range(len(dirs))) + f"concat=n={len(dirs)}:v=1[v]"
mp4 = os.path.join(ROOT, "video", "final_test.mp4" if TEST else "final_v1.mp4")
subprocess.run(["ffmpeg", "-v", "error", "-y", *inp, "-filter_complex", flt, "-map", "[v]", "-map", f"{len(dirs)}:a", "-af", "apad", "-r", str(FPS), "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "320k", "-t", str(sum(n for *_, n in dirs)/FPS), "-movflags", "+faststart", mp4], check=True)
want = sum(n for *_, n in dirs); got = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", mp4], capture_output=True, text=True, check=True).stdout.strip().strip(","))
if got != want: sys.exit(f"[final] NOT FINISHED, the video has {got} pictures, not {want}")
print("[final] saved", mp4)
