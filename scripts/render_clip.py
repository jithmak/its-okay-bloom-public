"""Renders a clip and adds the song. Same command on Mac and Windows. Carries on where it stopped.

  Blender -b --factory-startup -P scripts/render_clip.py -- --script break_clip.py --range 0,19.25 --song 67.0 --name my_clip [--parts 3] [--res 640] [--samples 12] [--extra "--shot 8"]
--song: where the clip starts in the song, in seconds. --stall: a Blender that is silent for this many seconds (180) is started again. --parts: how many Blenders work at once (1 or 2 for a card with little memory).
Frames: video/frames/<name>. Clip: video/<name>.mp4, which needs ffmpeg.
"""
import bpy, sys, os, shutil, subprocess, shlex, glob, time
av = sys.argv[sys.argv.index("--")+1:]; get = lambda f, d=None: av[av.index(f)+1] if f in av else d
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); FPS = 24; name = get("--name", "clip"); out = os.path.join(ROOT, "video", "frames", name); os.makedirs(out, exist_ok=True)
a, b = (round(float(x)*FPS) for x in get("--range").split(",")); n = int(get("--parts", 2)); cuts = [a + (b-a)*i//n for i in range(n+1)]
def start(i, k):
    log = open(os.path.join(out, f"part{i}_{k}.log"), "w", encoding="utf-8")
    return subprocess.Popen([bpy.app.binary_path, "-b", "--factory-startup", "-P", os.path.join(HERE, get("--script")), "--", *shlex.split(get("--extra", "")), "--range", f"{cuts[i]/FPS},{cuts[i+1]/FPS}", "--out", out, "--res", get("--res", "640"), "--samples", get("--samples", "12")], stdout=log, stderr=subprocess.STDOUT)
STALL = float(get("--stall", 180)); have = lambda i: sum(os.path.exists(os.path.join(out, f"f{f:04d}.png")) for f in range(cuts[i], cuts[i+1]))
ps = {i: start(i, 0) for i in range(n)}; run = dict.fromkeys(ps, 0); fails = dict.fromkeys(ps, 0); had = {i: have(i) for i in ps}
while ps:                                                # watch every Blender. Code 3 = a black picture was thrown away; a silent log = frozen. Both get a fresh start, which carries on
    time.sleep(2)
    for i, p in list(ps.items()):
        code = p.poll(); log = os.path.join(out, f"part{i}_{run[i]}.log"); frozen = code is None and time.time()-os.path.getmtime(log) > STALL
        if code is None and not frozen: continue
        if frozen: p.kill(); p.wait()
        now = have(i); done = now == cuts[i+1]-cuts[i]; fails[i] = 0 if now > had[i] else fails[i]+1; had[i] = now
        if done or (not frozen and code != 3) or fails[i] >= 4: del ps[i]; continue      # finished, a real error, or four tries without one new picture
        run[i] += 1; print(f"[clip] part {i} {'was frozen' if frozen else 'gave a black picture'}, started again at {now} pictures", flush=True); ps[i] = start(i, run[i])
missing = [f for f in range(a, b) if not os.path.exists(os.path.join(out, f"f{f:04d}.png"))]; print(f"[clip] {b-a-len(missing)} of {b-a} frames in {out}", flush=True)
if missing: print("[clip] NOT FINISHED. Look in the part logs, then run the same command again."); sys.stdout.flush(); os._exit(1)
ff = shutil.which("ffmpeg"); mp4 = os.path.join(ROOT, "video", name + ".mp4")
if not ff: print("[clip] Frames are done, but ffmpeg is not installed, so there is no clip yet."); sys.stdout.flush(); os._exit(2)
sys.path.insert(0, HERE); from song import SOUND as song
r = subprocess.run([ff, "-v", "error", "-y", "-framerate", str(FPS), "-start_number", str(a), "-i", os.path.join(out, "f%04d.png"), "-ss", get("--song", "0"), "-t", str((b-a)/FPS), "-i", song, "-af", "apad", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-shortest", mp4])
print("[clip] saved", mp4) if r.returncode == 0 else print("[clip] ffmpeg failed"); sys.stdout.flush(); os._exit(r.returncode)
