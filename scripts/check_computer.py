"""Is this computer ready, how fast is it, and does it draw the same picture as the Mac?

  Blender -b --factory-startup -P scripts/check_computer.py              compare with the Mac's pictures
  Blender -b --factory-startup -P scripts/check_computer.py -- --make    make the Mac's pictures (only on the Mac)
"""
import bpy, sys, os, time, json, platform
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import break_clip as K8, video_test as VT, bloom_scene as B, risk_tests as R, cp1_composition as C, graphics_card

REF = os.path.join(C.ROOT, "video", "check"); MAKE = "--make" in sys.argv; OUT = REF if MAKE else os.path.join(REF, "this_computer"); os.makedirs(OUT, exist_ok=True)
TIMES = (0.0, 6.0, 12.0)                                 # whole flower, storm, small heart
BIG = (1920, 48)                                         # a guess at final quality, only for timing
def pixels(p):
    im = bpy.data.images.load(p); w, h = im.size; a = np.empty(w*h*4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im); a = a.reshape(h, w, 4)[:h//8*8, :w//8*8, :3]
    return a.reshape(h//8, 8, w//8, 8, 3).mean((1, 3))    # averaged in small squares, so grain does not count
at, st = K8.build(blocks=True); VT.look(640, 12); sc = bpy.context.scene; D = bpy.data.objects; D["Torn petals"].pass_index = D["Small heart"].pass_index = 1; D["Break blocks"].pass_index = 2; B.slider("Grain", 0.6)
card = graphics_card.use(sc); res = dict(computer=platform.system(), blender=bpy.app.version_string, card=card, small=[], big=[]); worst = 0
def shot(t, path):
    f = round(t*R.FPS); sc.frame_set(f); at(f/R.FPS); sc.render.filepath = path; t0 = time.time(); bpy.ops.render.render(write_still=True); return round(time.time()-t0, 1)
shot(TIMES[0], os.path.join(OUT, "warm_up.png")); os.remove(os.path.join(OUT, "warm_up.png"))      # the first picture also prepares the card, so it is not counted
for t in TIMES:
    p = os.path.join(OUT, f"small_{int(t):02d}.png"); res["small"].append(shot(t, p))
    if not MAKE: d = float(np.abs(pixels(p)-pixels(os.path.join(REF, os.path.basename(p)))).mean()); worst = max(worst, d); print(f"[check] picture at {t}s: difference from the Mac {d*100:.2f}%", flush=True)
sc.render.resolution_x, sc.render.resolution_y = BIG[0], BIG[0]*9//16; sc.cycles.samples = BIG[1]
for t in TIMES: res["big"].append(shot(t, os.path.join(OUT, f"big_{int(t):02d}.png")))
json.dump(res, open(os.path.join(OUT, "result.json"), "w", encoding="utf-8"), indent=1); m = sum(res["big"])/len(TIMES)
print(f"[check] Blender {res['blender']}, {card}"); print(f"[check] small pictures: {res['small']} s   full HD pictures: {res['big']} s"); print(f"[check] whole video, 4,500 frames in full HD: about {m*4500/3600:.0f} hours at this quality, one picture at a time")
if not MAKE:
    mac = json.load(open(os.path.join(REF, "result.json"), encoding="utf-8")); mm = sum(mac["big"])/len(mac["big"]); print(f"[check] speed: {mm/m:.1f} times the Mac's")
    if bpy.app.version[:2] != (4, 4): print("[check] WARNING: use Blender 4.4.3, the look was made in that version")
    print("[check] LOOK: " + ("same as the Mac" if worst < 0.01 else "DIFFERENT from the Mac. Compare the pictures in video/check and video/check/this_computer"), flush=True)
