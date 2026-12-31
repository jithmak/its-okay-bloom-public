"""0:35 to 0:52.5 as one take: the camera goes from the whole flower in to its glowing heart, drifts round it while the last petals grow, and draws back to the wide view of shot 05. No cut at 37.5 and none at 45.
grow2_clip.py moves everything before 37.5, bloom_clip.py everything after; here only the camera and the light of the heart are joined. Time is in song seconds.

  Blender -b --factory-startup -P scripts/into_clip.py -- --range 33.5,52.5 --out DIR [--res 640] [--samples 12]      ... --stills 36,38      ... --check
"""
import bpy, sys, os, math, time
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bloom_scene as B, video_test as VT, risk_tests as R, cp1_composition as C, bloom_clip as BL, grow2_clip as G2, picture_story as PS
CORE, lerp, unit, sm = G2.CORE, G2.lerp, G2.unit, G2.sm; JOIN, END = 37.5, 52.5
GO = 35.2; IN, OUT = (35.2, 41.9), (42.4, 49.4)                        # on the way in, and on the way out again. They overlap, so the camera never stands still
WIDE = {}                                                   # the camera of shot 05, set by build()

def near(t):
    """Close to the heart, drifting slowly round it."""
    x = float(np.clip((t-38)/9, 0, 1)); return PS.frame_cam(lerp(np.array([0.02, -1, 0.62]), np.array([0.34, -1, 0.40]), x), lerp(3.5, 3.1, x), 35, (lerp(0.03, -0.05, x), lerp(-0.02, -0.08, x)), 0.7)
def camera_at(t):
    """Place, direction, lens, f-stop, distance of the sharp part."""
    k = lambda w: float(BL.soft(min(max((t-w[0])/(w[1]-w[0]), 0), 1)))
    a = tuple(G2.camera_at(min(t, G2.LEN+2.9))[:4]); cam = PS.between(a, near(t), k(IN)) if t < OUT[1] else None
    if t > OUT[0]: w = WIDE["at"](t-JOIN if t-JOIN >= BL.CUT5 else BL.CUT5)[:4]; cam = PS.between(cam, w, k(OUT)) if cam is not None else w
    c = np.asarray(cam[0], float); return c, unit(np.asarray(cam[1], float)-c), float(cam[2]), float(cam[3]), float(np.linalg.norm(CORE-c))

def build():
    at2, st = G2.build(); after = st["st0"]["end_at"]; est = st["st0"]["est"]; WIDE["at"] = est["camera_at"]; cam_ = bpy.context.scene.camera; L = bpy.data.lights; now = {}
    def at(t):
        if t < JOIN: at2(t); P, gone = st["P"], st["gone"]
        else:
            if now.get("side") != 1: at2(G2.LEN)      # leaves the petals without any shade and the tip light out
            after(t-JOIN); st["passing"](t); P, gone = est["P"], est["gone"]
        now["side"] = int(t >= JOIN); c, d, lens, stop, far = camera_at(t); cam_.data.lens = lens; cam_.data.dof.aperture_fstop = stop; R.aim(cam_, c, c+d, far)
        # from far away the heart is made stronger; that goes back to the light of shot 04 while the camera comes near
        k = float(BL.soft(min(max((t-GO)/6.4, 0), 1))); near = lerp(2.4, 1, k)
        if t >= JOIN: L["Warm heart"].energy *= near; st["glow"].default_value *= lerp(2.6, 1, k)
        elif t > GO: L["Warm heart"].energy *= near/2.4; st["glow"].default_value *= lerp(2.6, 1, k)/2.6
        now.update(P=P, gone=gone, cp=c)
    return at, st, now

if __name__ == "__main__" and "--" in sys.argv:
    av = sys.argv[sys.argv.index("--")+1:]; get = lambda f, d: av[av.index(f)+1] if f in av else d
    at, st, now = build(); VT.look(int(get("--res", 640)), int(get("--samples", 12))); sc = bpy.context.scene; sc.render.fps = R.FPS; D = bpy.data.objects; D["Torn petals"].pass_index = D["Small heart"].pass_index = 1; B.slider("Grain", 0.6)
    if "--check" in av:
        ts = np.arange(33.5, END, 1/24); C_ = [camera_at(t) for t in ts]; pos = np.array([c[0] for c in C_]); d = np.array([c[1] for c in C_]); lens = np.array([c[2] for c in C_]); v = np.linalg.norm(np.diff(pos, axis=0), axis=1)*24; a = np.degrees(np.arccos(np.clip((d[1:]*d[:-1]).sum(1), -1, 1)))*24
        jerk = np.linalg.norm(np.diff(pos, n=2, axis=0), axis=1)*24; print(f"[check] camera most {v.max():.2f} a second at {ts[v.argmax()]:.2f}, turn most {a.max():.0f} degrees a second at {ts[a.argmax()]:.2f}, biggest change of speed in one picture {jerk.max():.3f} at {ts[jerk.argmax()+1]:.2f}, of turning {np.abs(np.diff(a)).max():.2f}", flush=True)
        for t in np.arange(35, 50, 1.0):
            at(t); T = BVHTree.FromPolygons(now["P"].tolist(), st["F"].tolist()); i = int(round((t-33.5)*24)); n = T.find_nearest(Vector(now["cp"]))[3]; print(f"[check] {t:5.2f}s  nearest petal {n:.2f}  speed {v[min(i, len(v)-1)]:.2f}  turn {a[min(i, len(a)-1)]:4.0f}  lens {lens[i]:.0f}  heart lamp {bpy.data.lights['Warm heart'].energy:.0f}  glow {st['glow'].default_value:.2f}", flush=True)
        at(JOIN-1e-4); a_ = now["P"].copy(); g_ = np.asarray(now["gone"], bool).copy(); l_ = {x.name: x.energy for x in bpy.data.lights}; w_ = st["glow"].default_value; at(JOIN); print(f"[check] at the join: petals move {np.linalg.norm(a_-now['P'], axis=1).max():.4f}, shown differently {int((g_ != np.asarray(now['gone'], bool)).sum())}, lights {max(abs(l_[x.name]-x.energy) for x in bpy.data.lights):.3f}, glow {abs(w_-st['glow'].default_value):.4f}", flush=True); sys.exit()
    out = get("--out", "/tmp/x"); os.makedirs(out, exist_ok=True)
    if "--range" in av: a, b = map(float, get("--range", "").split(",")); fr = [f for f in range(round(a*R.FPS), round(b*R.FPS)) if not os.path.exists(f"{out}/f{f:04d}.png")]
    else: fr = [round(float(x)*R.FPS) for x in get("--stills", "36").split(",")]
    for f in fr:
        t0 = time.time(); sc.frame_set(f); at(f/R.FPS); sc.render.filepath = f"{out}/f{f:04d}.png"; bpy.ops.render.render(write_still=True); b = R.brightness(sc.render.filepath)
        if b < 0.002: os.remove(sc.render.filepath); print("[risk] BLACK FRAME dropped", f, flush=True); os._exit(3)
        print(f"[into] frame {f} {time.time()-t0:.1f}s light {b:.4f}", flush=True)
