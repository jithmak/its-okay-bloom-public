"""The picture story: one still for each of the 20 shots around the approved break (video/ROUGH_VERSION.md, step 1).
Uses the same small petals, heart and lights as break_clip.py. Nothing moves yet.

  Blender -b --factory-startup -P scripts/picture_story.py -- --out DIR [--shots 1,2,12] [--res 640] [--samples 12]
Then: python scripts/story_sheet.py      (puts the stills on the song)
"""
import bpy, sys, os, math, time
import numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp1_composition as C, bloom_scene as B, video_test as VT, risk_tests as R, break_clip as BC

CORE, AX, SIDE, lerp = BC.CORE, BC.AX, BC.SIDE, BC.lerp
unit = lambda a: a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)

def frame_cam(d, far, lens, at=(0, 0), fstop=0.6):
    """Camera in direction d from the heart. at: where the heart sits in the picture (0, 0 = middle, 1 = edge)."""
    d = unit(np.array(d, float)); r, u = BC.view(-d); h = 18/lens*far
    return CORE + d*far, CORE - r*at[0]*h - u*at[1]*h*9/16, lens, fstop

def between(a, b, k):
    """A camera on the way from camera a to camera b, round the heart: direction, distance, lens and the heart's place in the picture each go smoothly over. Exactly a at k = 0 and b at k = 1."""
    if k <= 0: return a
    if k >= 1: return b
    def parts(c):
        cp, look = np.asarray(c[0], float), np.asarray(c[1], float); d = cp-CORE; far = np.linalg.norm(d); d = d/far; v = look-cp; L = cp + v*(((CORE-cp) @ d)/(v @ d)) - CORE; r, u = BC.view(-d); h = 18/float(c[2])*far; return d, far, float(c[2]), np.array([-(L @ r)/h, -(L @ u)/(h*9/16)]), float(c[3])
    (d, f, l, p, s), (e, g, m, q, w) = parts(a), parts(b); an = np.arccos(np.clip(d @ e, -1, 1)); d = (np.sin((1-k)*an)*d + np.sin(k*an)*e)/np.sin(an) if an > 1e-4 else e
    return frame_cam(d, float(np.exp((1-k)*np.log(f) + k*np.log(g))), float(np.exp((1-k)*np.log(l) + k*np.log(m))), (1-k)*p + k*q, (1-k)*s + k*w)

def spot(cam, x, y, z):
    """World point at picture place x, y (-1..1) and z times the heart's distance from the camera."""
    cp, look, lens = cam[:3]; d = unit(look-cp); r, u = BC.view(d); z = np.asarray(z, float)*((CORE-cp) @ d); h = 18/lens*z
    return cp + z[..., None]*d + (np.asarray(x)*h)[..., None]*r + (np.asarray(y)*h*9/16)[..., None]*u

class Stage:
    def __init__(s):
        _, st = BC.build(1.5); s.p = p = st["parts"]; s.n = len(p["cen"]); s.sm = p["mesh"]
        L = p["H"]-p["cen"][p["vs"]]+p["shape"]; s.loc = np.einsum("nij,nj->ni", p["axes"][p["vs"]], L)      # each small petal along its own length, width and thickness
        s.hand = np.sign(np.linalg.det(p["axes"])); s.loose = B.loose(p["cen"])
        H = p["H"]; a = np.linalg.norm(H-CORE, axis=1); s.reach = np.percentile(a, 98); B.attr(s.sm, "arrive", a/s.reach + 0.07*C.noise3(H, 51, 2.0)); s.warmth()
        print("[story] small petals", s.n, "well shaped", int(p["nice"].sum()), flush=True)
    def warmth(s):
        """Peach light that travels from the heart outward. s.W: -1 = off, about 1.6 = everywhere."""
        m = s.sm.materials[0]; t = B.Tree(m.node_tree, "sh"); W = t.n("ShaderNodeValue"); W.label = "Warmth"; s.W = W.outputs[0]; s.W.default_value = -1
        pb, tr = (next(x for x in m.node_tree.nodes if x.type == k) for k in ("BSDF_PRINCIPLED", "BSDF_TRANSLUCENT")); col = pb.inputs["Base Color"].links[0].from_socket
        ridge = t.m("POWER", t.m("ABSOLUTE", t.m("COSINE", t.m("MULTIPLY", B.shader_attr(t, "petal_u"), math.pi*13))), 6.0); x = t.m("SUBTRACT", t.m("ADD", s.W, t.m("MULTIPLY", ridge, 0.13)), B.shader_attr(t, "arrive"))
        warm = t.step(0.0, 0.55, x); front = t.m("MULTIPLY", t.step(0.0, 0.24, x), t.m("SUBTRACT", 1.0, t.step(0.24, 0.85, x)))
        new = t.mix(t.m("ADD", t.m("MULTIPLY", warm, 0.40), t.m("MULTIPLY", front, 0.55)), col, B.lin("#FFBE9A")); t.put(pb.inputs["Base Color"], new); t.put(tr.inputs[0], new)
    def show(s, cam, o=B.OPEN, home=None, free=None, heart=1.0, lead=0.0, calm=0.0, light=1.0, warm=-1.0, glow=None, lamp=None):
        """home: which small petals sit in the flower. free: (which, places, direction of the tip, size, dice)."""
        p = s.p; vs = p["vs"]; P = R.pose(o)[p["vo"]]; home = np.ones(s.n, bool) if home is None else home; seen = home.copy(); cp = cam[0]
        if free is not None:
            who, where, tip, size, rng = free; k = np.full(s.n, -1); k[who] = np.arange(len(who)); j = k[vs]; m = j >= 0; j = j[m]
            t = unit(np.asarray(tip, float)); nrm = unit(np.cross(t, rng.normal(size=t.shape))); b = np.cross(nrm, t)*s.hand[who][:, None]
            big = size*np.clip(np.linalg.norm(where-cp, axis=1)/BC.NEAR, 0.12, 1); q = s.loc[m]*big[j][:, None]; P[m] = where[j] + q[:, :1]*t[j] + q[:, 1:2]*b[j] + q[:, 2:]*nrm[j]; seen[who] = True
        me = s.sm; me.vertices.foreach_set("co", P.astype(np.float32).ravel()); me.attributes["gone"].data.foreach_set("value", (~seen[vs]).astype(np.float32)); me.update()
        c = p["cam"]; c.data.lens = cam[2]; c.data.dof.aperture_fstop = cam[3]; R.aim(c, cp, cam[1], cam[4] if len(cam) > 4 else float(np.linalg.norm(CORE-cp)))
        p["heart"](heart, lead); shut = float(BC.ease((1-heart)/0.8))
        for nm, e in p["base"].items(): bpy.data.lights[nm].energy = e*light*math.exp(lerp(0, math.log(p["final"][nm]), calm))
        w = bpy.data.lights["Warm heart"]; w.energy = lamp if lamp is not None else lerp(20, 14, calm); bpy.data.objects["Warm heart"].location = Vector(lerp(np.array(R.HEART), B.BASE + AX*0.42, shut)); p["glow"].default_value = lerp(0.35, 0.60, shut) if glow is None else glow; s.W.default_value = warm
    # ---- ways to place free petals
    def some(s, n, rng, but=None):
        """n free petals, the well shaped ones first."""
        ok = np.ones(s.n, bool) if but is None else ~but; a, b = (rng.permutation(np.where(ok & k)[0]) for k in (s.p["nice"], ~s.p["nice"])); return np.concatenate([a, b])[:n]
    def scatter(s, cam, n, rng, but=None, z=(0.75, 1.7), box=(1.0, 0.95), clear=0.30, gap=0.20, to=0.6, size=0.8, middle=(0, 0)):
        """Loose petals spread over the picture, never over the heart. to: how much their tips point home."""
        pts = []
        while len(pts) < n:
            for _ in range(400):
                q = np.array([rng.uniform(-1, 1)*box[0], rng.uniform(-1, 1)*box[1], rng.uniform(*z)])
                if np.hypot(q[0]-middle[0], (q[1]-middle[1])*9/16) > clear and all(np.hypot(q[0]-a[0], (q[1]-a[1])*9/16) > gap for a in pts): break
            else: gap *= 0.9; continue
            pts.append(q)
        w = spot(cam, *np.array(pts).T); return s.some(n, rng, but), w, unit(CORE-w)*to + unit(rng.normal(size=w.shape))*(1-to), size, rng
    def stream(s, cam, lines, n, rng, but=None, wide=0.16, size=0.8, clear=0.0):
        """Loose petals in currents. lines: picture places (x, y, z), from far away to home. clear: how much room the heart keeps in the picture."""
        w, tip = [], []
        for i, K in enumerate(lines):
            K = np.array(K, float)
            for a in rng.random(n//len(lines) + (i < n % len(lines))):
                q, q2 = R.spline(K, a*0.98), R.spline(K, a*0.98+0.02); f = wide*(1.15-0.6*a); q = q + rng.normal(size=3)*np.array([f, f*16/9, f*0.8]); m = math.hypot(q[0], q[1]*9/16); q[:2] = q[:2]*max(1, clear/max(m, 1e-3)); pt = spot(cam, *q); w.append(pt); tip.append(unit(spot(cam, *q2)-spot(cam, *R.spline(K, a*0.98))) + rng.normal(size=3)*0.35)
        who = s.some(len(w), rng, but); i = rng.permutation(len(w))[:len(who)]; return who, np.array(w)[i], np.array(tip)[i], size, rng      # never more petals than are left

def join(*fr):
    """Several groups of free petals as one. A petal can only be in one place, so later groups lose doubles."""
    who = np.concatenate([f[0] for f in fr]); i = np.sort(np.unique(who, return_index=True)[1]); return who[i], np.concatenate([f[1] for f in fr])[i], np.concatenate([f[2] for f in fr])[i], fr[0][3], fr[0][4]

# ------------------------------------------------------------------ the shots: number -> (song second of the still, function)
FRONT = np.array([0, -1, 0.03]); QUIET_CAM = (CORE + SIDE*8.0, CORE, 60, 0.9)
def s01(s, g): c = frame_cam(SIDE, 4.7, 60, fstop=0.8); s.show(c, home=np.zeros(s.n, bool), heart=0.0, calm=1.0, glow=0.30, lamp=9, free=s.scatter(c, 9, g, z=(2.2, 3.6), clear=0.42, gap=0.34, to=0.2))
def s02(s, g):
    c = frame_cam(SIDE + np.array([0.35, 0, 0.05]), 7.2, 52, (0.05, -0.05)); ids = np.unique(s.p["big"][s.p["layer"] < 0.3]); h = np.isin(s.p["big"], ids[[0, 2]])
    s.show(c, o=0.02, home=h, heart=0.05, calm=0.72, free=s.scatter(c, 26, g, h, clear=0.34, to=0.75))
def s03(s, g, d=(0.95, -0.8, 0.25), o=0.26): c = frame_cam(d, 7.6, 56, (0, -0.10)); h = s.p["layer"] < 0.55; s.show(c, o=o, home=h, heart=0.22, calm=0.45, lamp=30, free=s.scatter(c, 24, g, h, clear=0.50, to=0.75))
def s04(s, g, x=0.98):
    W = R.even4(np.load(os.path.join(C.ROOT, "video/shot04_path.npy"))); p, d = R.dir4(W, x); o = R.OPEN4(7.5*x); s.show((p, p+d, 22, 0.9, float(np.linalg.norm(CORE-p))), o=o, heart=0.8, calm=0.12, lamp=45, glow=0.8)
def edge(s, a, b): return s.loose > np.quantile(s.loose, 1-b), s.loose > np.quantile(s.loose, 1-a)      # the lower left side, where the cover comes apart
def s05(s, g): c = frame_cam([0.52, -1, 0.22], 10.6, 36, (-0.04, -0.04), 0.45); gone, _ = edge(s, 0.05, 0.15); s.show(c, o=0.68, home=~gone, lamp=13)
def s06(s, g):
    c = frame_cam([0.30, -1, -0.16], 9.8, 36, (0.10, -0.10), 0.45); gone, _ = edge(s, 0.1, 0.20); who = np.where(gone)[0]; a = g.random(len(who))**1.3; w = s.p["cen"][who] + s.p["dirn"][who]*(0.12 + 0.9*a)[:, None] + unit(B.LOOSE_DIR)*(1.9*a*a)[:, None] + g.normal(size=(len(who), 3))*(0.22*a)[:, None]
    s.show(c, home=~gone, calm=0.28, free=(who, w, s.p["axes"][who, 0] + g.normal(size=(len(who), 3))*a[:, None], 0.85, g))
def s07(s, g):
    # the loosened petals are pulled back and held just off the edge: the break starts with the flower whole
    cp, look, lens, f = BC.camera_at(-0.5); gone, _ = edge(s, 0.1, 0.20); who = np.where(gone)[0]; w = s.p["cen"][who] + s.p["dirn"][who]*g.uniform(0.04, 0.34, len(who))[:, None]; s.show((look + (cp-look)*1.06, look, lens, f), o=0.71, home=~gone, calm=0.18, free=(who, w, s.p["axes"][who, 0] + g.normal(size=w.shape)*0.12, 1.0, g))
def s12(s, g): c = frame_cam(SIDE + np.array([0.12, 0, 0]), 7.6, 60, fstop=0.9); s.show(c, home=np.zeros(s.n, bool), heart=0.18, calm=0.92, free=s.scatter(c, 9, g, z=(0.9, 1.5), clear=0.40, gap=0.36, to=0.8))
def s13(s, g): c = frame_cam(SIDE, 5.4, 60, fstop=0.9); s.show(c, home=np.zeros(s.n, bool), heart=0.18, lead=0.85, calm=0.80, free=s.scatter(c, 7, g, z=(1.3, 2.0), clear=0.50, gap=0.40, to=0.8))
def s14(s, g):
    c = frame_cam(SIDE + np.array([-0.10, -0.15, 0.05]), 7.4, 56, (0, -0.06)); ids = np.unique(s.p["big"][s.p["layer"] < 0.3]); h = np.isin(s.p["big"], ids[[0, 1, 3]]); s.show(c, o=0.40, home=h, heart=0.45, lead=0.9, calm=0.55, free=s.scatter(c, 20, g, h, clear=0.42, to=0.8))
def s15(s, g):
    c = frame_cam([-0.75, -1, 0.35], 13.0, 40, (0.05, -0.05), 0.45); h = s.p["layer"] < 0.3
    s.show(c, o=0.36, home=h, heart=0.5, calm=0.35, free=s.stream(c, [[(-1.1, -0.9, 0.8), (-0.75, -0.2, 0.9), (-0.35, 0.15, 1.05), (-0.12, 0.10, 1.0)], [(1.15, 0.9, 1.6), (0.75, 0.75, 1.4), (0.40, 0.35, 1.15), (0.16, 0.12, 1.0)], [(0.9, -1.0, 1.0), (0.65, -0.6, 1.0), (0.35, -0.4, 1.0), (0.12, -0.18, 1.0)]], 190, g, h, 0.075, 1.0))
def s16(s, g):
    c = frame_cam([-0.45, -1, 0.15], 5.2, 40, fstop=0.6); h = s.p["layer"] < 0.3; n = 130; d = unit(g.normal(size=(900, 3))); d = d[(np.linalg.norm(d - (d @ unit(c[0]-CORE))[:, None]*unit(c[0]-CORE), axis=1) > 0.55)][:n]; w = CORE + d*g.uniform(1.25, 2.5, len(d))[:, None]
    s.show(c, o=0.30, home=h, heart=0.42, calm=0.50, free=(s.some(len(d), g, h), w, -d + g.normal(size=d.shape)*0.10, 0.8, g))
RIVER = [[(-1.25, -1.1, 0.55), (-0.85, -0.65, 0.75), (-0.42, -0.45, 0.95), (-0.10, -0.12, 1.0)], [(1.2, 1.15, 1.7), (0.80, 0.85, 1.4), (0.42, 0.50, 1.1), (0.12, 0.18, 1.0)]]
def s17(s, g): c = frame_cam([0.12, -1, 0.42], 6.6, 34, (0, -0.02), 0.45); h = s.p["layer"] < 0.3; s.show(c, o=0.66, home=h, heart=0.80, lamp=16, light=1.1, free=s.stream(c, RIVER, 330, g, h, 0.15, 0.9, 0.30))
def s18(s, g):
    c = frame_cam([0.10, -1, 0.30], 8.8, 34, (0.02, -0.03), 0.45); h = (s.p["layer"] < 0.55) | ((s.p["layer"] < 0.8) & (s.loose < np.quantile(s.loose, 0.88))); s.show(c, o=0.66, home=h, heart=0.9, lamp=15, free=s.stream(c, RIVER, 230, g, h, 0.13, 0.9, 0.36))
def s19(s, g):
    cp = np.array(B.CAM_TARGET) + unit(FRONT)*B.CAM_DIST; gone, _ = edge(s, 0.1, 0.32); who = np.where(gone)[0]; a = np.clip((s.loose[who]-s.loose[who].min())/np.ptp(s.loose[who]), 0, 1)*0.75 + 0.25*g.random(len(who))
    w = s.p["cen"][who] + unit(B.LOOSE_DIR)*(2.5*a**1.5)[:, None] + g.normal(size=(len(who), 3))*(0.05 + 0.40*a)[:, None]; s.show((cp, np.array(B.CAM_TARGET), 33.75, 0.45), home=~gone, free=(who, w, s.p["cen"][who]-w + g.normal(size=w.shape)*0.5, 0.75, g))
def s20(s, g):
    c = frame_cam([0.62, -1, 0.40], 10.2, 36, (-0.03, -0.04), 0.45); gone, _ = edge(s, 0.05, 0.13); who = np.where(gone)[0]; a = g.random(len(who)); w = s.p["cen"][who] + s.p["dirn"][who]*(0.15 + 1.5*a)[:, None] + g.normal(size=(len(who), 3))*(0.35*a)[:, None]; s.show(c, o=0.72, lamp=11, home=~gone, free=(who, w, s.p["cen"][who]-w + g.normal(size=w.shape)*0.2, 0.85, g))
def s21(s, g): s.show(frame_cam([0.10, -1, 0.12], 10.8, 36, (-0.03, -0.08), 0.45), o=0.78, light=1.08, lamp=13)
def s22(s, g): s.show(frame_cam([-0.22, -1, 0.34], 4.9, 40, (-0.24, -0.22), 0.7), o=0.78, warm=0.78, lamp=14, light=0.70)
def s23(s, g): s.show(frame_cam([0.40, -1, 0.26], 12.0, 36, (-0.02, -0.05), 0.45), o=0.80, warm=1.45, lamp=13, light=0.85)
def s24(s, g): s.show(frame_cam([0.28, -1, 0.26], 12.0, 40, (-0.02, 0.10), 0.5), o=0.56, heart=0.8, warm=1.30, calm=0.45, lamp=16)
SHOTS = {1: (4, s01), 2: (15, s02), 3: (30, s03), 4: (44.8, s04), 5: (48.75, s05), 6: (56.25, s06), 7: (65.6, s07), 12: (94, s12), 13: (105, s13), 14: (112.5, s14), 15: (120, s15), 16: (129.4, s16), 17: (133, s17), 18: (140, s18), 19: (144, s19), 20: (149, s20), 21: (157.5, s21), 22: (165, s22), 23: (173, s23), 24: (185, s24)}
if __name__ == "__main__" and "--" in sys.argv:
    av = sys.argv[sys.argv.index("--")+1:]; get = lambda f, d: av[av.index(f)+1] if f in av else d
    s = Stage(); VT.look(int(get("--res", 640)), int(get("--samples", 12))); D = bpy.data.objects; D["Torn petals"].pass_index = D["Small heart"].pass_index = 1; B.slider("Grain", 0.6); sc = bpy.context.scene; out = os.path.abspath(get("--out", os.path.join(C.ROOT, "video", "story"))); os.makedirs(out, exist_ok=True)
    for k in [int(x) for x in get("--shots", ",".join(map(str, SHOTS))).split(",")]:
        t0 = time.time(); SHOTS[k][1](s, np.random.default_rng(100+k)); sc.render.filepath = os.path.join(out, f"shot{k:02d}.png"); bpy.ops.render.render(write_still=True); b = R.brightness(sc.render.filepath)
        print(f"[story] shot {k} {time.time()-t0:.1f}s light {b:.3f}" + ("  BLACK" if b < 0.002 else ""), flush=True)
