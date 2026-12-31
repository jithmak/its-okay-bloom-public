"""Shots 17 to 21 in one piece: Drop 2. Everything hangs still, then two streams of petals spiral in round the heart and rebuild the flower from the inside out.
It is not the break played backwards: petals surge home on every kick, and the flower closes in a little on each one.

  Blender -b --factory-startup -P scripts/drop2_clip.py -- --stills 0,1.5,9 --out DIR [--res 640] [--samples 12]
  ... --range 0,30.5      every frame (skips frames already on disk)      ... --check     heart in view, petals home, biggest petal step
Clip second 0 = song second 130.75. The drop (131.25) is at 0.5. T below counts from the drop.
"""
import bpy, sys, os, math, time
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp1_composition as C, bloom_scene as B, video_test as VT, risk_tests as R, break_clip as BC, picture_story as PS, kicks as KD

DROP, HOLD, LEN = 131.25, 0.5, 30.5; CUT19, CUT20, CUT21, END = 11.25, 15.0, 22.5, 30.0      # after the drop: 142.5, 146.25, 153.75 and 161.25 in the song
CORE, AX, lerp, unit, ease, sm = BC.CORE, BC.AX, BC.lerp, PS.unit, BC.ease, C.smoothstep
E1 = unit(np.cross(AX, [0, 0, 1.0])); E2 = np.cross(AX, E1)      # the plane the streams turn in, facing out of the flower

def camera_at(T):
    if T < CUT20:                                             # 17 to 19 are one take: a long pull back that comes to rest on the view from the cover
        x = float(ease((T-0.1)/9.4)); a = PS.frame_cam([-0.30, -1, 0.26], 5.8, 34, (0, -0.02), 0.45); return lerp(a[0], np.array(B.CAM_TARGET) + unit(PS.FRONT)*B.CAM_DIST, x), lerp(a[1], np.array(B.CAM_TARGET), x), lerp(34, 33.75, x), 0.45
    if T < CUT21: x = float(ease((T-CUT20+0.8)/(CUT21-CUT20+1.6))); return PS.frame_cam(lerp(np.array([0.62, -1, -0.04]), np.array([0.92, -1, 0.40]), x), lerp(8.0, 9.8, x), 36, (lerp(0.12, -0.03, x), lerp(-0.20, -0.06, x)), 0.45)      # 20: slow rising turn
    x = float(ease((T-CUT21+1.0)/(END-CUT21+2.0))); wide = PS.frame_cam([0.34, -1, 0.56], lerp(3.8, 10.6, x), 36, (0, lerp(0, -0.03, x)), 0.5)      # 21: close to the heart, straight into the open flower, then wider
    return PS.between(wide, near_heart(T-END), float(ease((T-BACK)/(END-BACK)))) if T > BACK else wide      # and back in to the heart, where shot 22 goes on without a cut

BACK = 24.6
def near_heart(t):
    """Shot 22 (warm_clip.py): stays near the heart and slides along the petals. t = seconds after 161.25."""
    x = 0.6*float(ease(t/7.5)) + 0.4*t/7.5; return PS.frame_cam(lerp(np.array([0.32, -1, 0.52]), np.array([-0.02, -1, 0.36]), x), lerp(3.3, 3.9, x), 40, (lerp(0.0, -0.36, x), lerp(-0.02, -0.20, x)), 0.7)

def cool_foot():
    """The outside foot of the open bud turns to cool shadow, so that only the real heart is warm. Returns the slider, 0..1."""
    m = bpy.data.objects["Small heart"].data.materials[0]; t = B.Tree(m.node_tree, "sh"); K = t.n("ShaderNodeValue"); K.label = "Cool foot"; ly, v = B.shader_attr(t, "layer"), B.shader_attr(t, "petal_v")
    k = t.m("MULTIPLY", K.outputs[0], t.m("MULTIPLY", t.step(0.19, 0.24, ly), t.m("SUBTRACT", 1.0, t.step(0.45, 0.85, v))))
    for n in [x for x in m.node_tree.nodes if x.type in ("BSDF_PRINCIPLED", "BSDF_TRANSLUCENT")]: i = n.inputs[0]; t.put(i, t.mix(k, i.links[0].from_socket, B.lin("#26377F")))
    e = next(x for x in m.node_tree.nodes if x.type == "EMISSION"); t.put(e.inputs[1], t.m("MULTIPLY", e.inputs[1].links[0].from_socket, t.m("SUBTRACT", 1.0, k))); K.outputs[0].default_value = 0; return K.outputs[0]

def glint(mesh, mine):
    """A soft light on one single petal as it turns into place. Returns the slider."""
    B.attr(mesh, "glint", mine.astype(float)); m = mesh.materials[0]; t = B.Tree(m.node_tree, "sh"); G = t.n("ShaderNodeValue"); G.label = "Glint"; e = next(x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED").inputs["Emission Strength"]
    t.put(e, t.m("ADD", e.links[0].from_socket, t.m("MULTIPLY", G.outputs[0], B.shader_attr(t, "glint")))); G.outputs[0].default_value = 0; return G.outputs[0]

def quiet(mesh):
    """Lets single petals be a little darker, so the far stream under the lamp does not outshine the flower. The amount is the mesh attribute "dim", 0..1."""
    B.attr(mesh, "dim", np.zeros(len(mesh.vertices))); m = mesh.materials[0]; t = B.Tree(m.node_tree, "sh"); k = B.shader_attr(t, "dim")
    for n in [x for x in m.node_tree.nodes if x.type in ("BSDF_PRINCIPLED", "BSDF_TRANSLUCENT")]: i = n.inputs[0]; t.put(i, t.mix(k, i.links[0].from_socket if i.links else tuple(i.default_value), B.lin("#05060F")))

def openness(T, beat=0.0):
    """How open the flower is: opens as it grows, and closes in a little on each kick."""
    return lerp(0.32, 0.70, 0.6*float(ease((T+0.05)/3.0)) + 0.4*float(ease((T+0.2)/11.0))) + 0.08*float(ease((T-CUT20)/8.0)) - 0.022*beat

def blunt(V):
    """0 = both ends run to a point, 1 = as wide at the ends as in the middle."""
    x, y = V[:, 0], V[:, 1]; q = (x-x.min())/max(np.ptp(x), 1e-6); wide = lambda a, b: np.ptp(y[(q >= a) & (q <= b)]) if ((q >= a) & (q <= b)).sum() > 1 else 0.0; return min(1.0, max(wide(0, 0.12), wide(0.88, 1))/max(wide(0.35, 0.65), 1e-6))

def last_petal(p, ok, vs, loc, up):
    """Marks for the petal that comes home last: in plain view of the camera of shot 20, as far to the lower left as possible."""
    T = 20.0; P = R.pose(openness(T))[p["vo"]]; cp = np.array(camera_at(T)[0]); F = np.asarray(p["F"]); tree = BVHTree.FromPolygons(P.tolist(), F.tolist()); out = np.zeros(len(ok)); side = unit(np.cross(CORE-cp, [0, 0, 1.0]))
    for i, k in enumerate(ok):
        V = P[vs == k]; V = V[::max(1, len(V)//24)]; see = 0
        for v in V: hit = tree.ray_cast(Vector(cp), Vector(v-cp)); see += hit[2] is not None and vs[F[hit[2]][0]] == k
        d = V.mean(0)-CORE; span = np.sort(np.linalg.eigvalsh(np.cov((P[vs == k]-V.mean(0)).T)))[1]**0.5; out[i] = min(see/len(V), 0.6)*4 - 0.5*(d @ side) - 0.35*d[2] + 9*min(span, 0.14) - 4*blunt(loc[vs == k]) + 3*min(up[k], 0.85)      # at the tip of its big petal, so it leaves an open edge and not a hole; a full petal with a tip, not a splinter and not a square

    return out

def build():
    s = PS.Stage(); p = s.p; n = s.n; vs, vo, first, cnt = p["vs"], p["vo"], p["first"], p["cnt"][:, None]; g = np.random.default_rng(217); lay, loose, cen = p["layer"], s.loose, p["cen"]
    mean = lambda a: np.stack([np.add.reduceat(a[:, i], first) for i in range(3)], 1)/cnt
    hits = [(t-DROP, k) for t, k in KD.kicks(DROP-0.1, DROP+END+1)]; grid = np.arange(0, END+1, 0.01); sw = KD.swell(grid, hits); run = np.cumsum(0.45 + 0.55*sw/sw.mean())*0.01      # the petals' own clock: it runs faster on each kick
    def clock(T):
        """One picture ahead at the drop, so the first burst is seen ON it. The head start fades within a few seconds."""
        x = T + math.exp(-max(T, 0.0))/R.FPS; return float(np.interp(x, grid, run)) if x > 1e-6 else 0.0
    # when each small petal lands: inner rings first. Ring 1 is there from the start; the lower left edge waits, as on the cover
    ring = np.select([lay < 0.3, lay < 0.55, lay < 0.8], [1, 2, 3], 4); wait = (loose > np.quantile(loose, 0.68)) & (ring > 2)
    lo, hi = np.array([0, 0, 1.0, 3.0, 5.6])[ring], np.array([0, 0, 4.6, 8.6, 10.8])[ring]; foot = np.linalg.norm(cen-B.BASE, axis=1); up = np.zeros(n)
    for k in np.unique(p["big"]): i = p["big"] == k; up[i] = foot[i].argsort().argsort()/max(i.sum()-1, 1)      # every big petal grows from its foot to its tip, so no piece hangs loose and the heart's base stays covered
    land = lo + (hi-lo)*np.clip(0.8*up + 0.2*g.random(n), 0, 1); land[wait] = g.uniform(6.8, 10.8, int(wait.sum())); fly = g.uniform(4.2, 6.2, n); set_ = ring == 1
    # start of the way: two arms, one from low in front, one from high behind
    cyl = lambda c: (lambda d: (np.hypot(d @ E1, d @ E2), np.arctan2(d @ E2, d @ E1), d @ AX))(c-CORE)
    arm0 = math.atan2(B.LOOSE_DIR @ E2, B.LOOSE_DIR @ E1); _, ph, _ = cyl(cen); turns = np.stack([(arm0 + a - ph - 0.5) % (2*math.pi) + 0.5 for a in (0, math.pi)], 1); arm = turns.argmin(1); swirl = turns.min(1) + g.normal(size=n)*0.13
    far0 = g.uniform(4.0, 8.0, n); lift = np.where(arm == 0, 0.5, -1.3) + g.normal(size=n)*0.45; roll, rate = g.uniform(-1.2, 1.2, n), g.uniform(0.3, 0.9, n)*g.choice([-1, 1], n); slack = g.normal(size=(n, 3))*0.22
    # the edge that hangs loose in the cover view, and comes home last
    a = np.clip((loose-np.quantile(loose, 0.68))/np.ptp(loose[wait]), 0, 1)*0.75 + 0.25*g.random(n); hang = (unit(B.LOOSE_DIR)*(2.5*a**1.5)[:, None] + g.normal(size=(n, 3))*(0.05 + 0.40*a)[:, None])*wait[:, None]
    back = 15.0 + 3.6*np.clip(a, 0, 1) + g.uniform(-0.2, 0.5, n); early = g.random(n) < 0.22; back[early] = g.uniform(11.2, 14.6, int(early.sum()));      # a few already drift home in the cover view, so it never stalls
    trip = g.uniform(1.6, 2.6, n); back = np.minimum(back, 19.6-trip); ok = np.where(wait & p["nice"])[0]; last = ok[last_petal(p, ok, vs, s.loc, up).argmax()]; hang[last] = unit(B.LOOSE_DIR)*1.5 + AX*0.3; back[last], trip[last] = 18.4, 2.7
    near = np.linalg.norm(cen-cen[last], axis=1); mates = np.flatnonzero((p["big"] == p["big"][last]) & (np.arange(n) != last) & (up > up[last]-0.12) & (near < 2.2*np.sort(near)[1:4].mean())); wait[mates] = True; land[mates] = np.minimum(land[mates], 10.8)      # the pieces round its gap come home just ahead of it, so the gap is an open edge and never a hole
    for j, k in enumerate(mates): hang[k] = hang[last]*(0.80 - 0.10*(j % 3)) + g.normal(size=3)*0.22; back[k], trip[k] = 17.5 + 0.22*(j % 4), 2.3
    for k in [last, *mates]: i = vs == k; x = s.loc[i, 0]; s.loc[i, 1] *= np.sin(np.pi*np.clip(0.10 + 0.86*(x-x.min())/np.ptp(x), 0, 1))**0.75; s.loc[i, 0] *= 1.25      # these fly with a real petal's point
    print("[check] last petal", last, "with", mates.tolist(), flush=True); shine = glint(s.sm, vs == last); quiet(s.sm); cool = cool_foot()      # the very last petal makes the flower whole
    hang_dir = unit(-hang + g.normal(size=(n, 3))*0.45)
    A = p["axes"]
    def centre(c, u):
        """Where the middle of each small petal is. c: its place in the flower, u: the petals' clock."""
        q = np.clip((land-u)/fly, 0, 1.6)*~set_; h = (1 - 0.12*sm(10.5, 15, u))*(1-ease((u-back)/trip))*wait; goal = c + hang*h[:, None]; r, f, z = cyl(goal); k = q**1.35
        f = f + swirl*sm(0, 0.58, q); r = r + far0*k; z = z + lift*sm(0, 0.9, q)*np.minimum(1, 0.35 + q) + 0.55*np.sin(np.pi*np.clip(q*1.6, 0, 1))      # comes in a little above the flower, then settles
        return CORE + (r*np.cos(f))[:, None]*E1 + (r*np.sin(f))[:, None]*E2 + z[:, None]*AX + slack*np.minimum(1, q*2)[:, None] - np.array([1.0, 0, 0.1])*((arm == 0)*sm(0.14, 0.45, q))[:, None], q, h      # the near stream bends out to the left
    def keep_clear(c, cp, look, loose_, room):
        """Loose petals go round the heart as the camera sees it, and round the camera itself."""
        ray = CORE-cp; q = c-cp; z = q @ ray/(ray @ ray); off = q - z[:, None]*ray; w = np.linalg.norm(off, axis=1); zz = np.clip(z, 0.05, 1); need = room*zz; c = c + off/np.maximum(w, 1e-3)[:, None]*(np.maximum(0, need-w)*(1-sm(0.95, 1.12, z))*loose_)[:, None]
        d = unit(look-cp); q = c-cp; z = q @ d; off = q - z[:, None]*d; w = np.linalg.norm(off, axis=1); return c + off/np.maximum(w, 1e-3)[:, None]*(np.maximum(0, 2.0-w)*(1-sm(1.0, 3.6, z))*loose_)[:, None]
    # the way round the heart, for every frame, made smooth in time: a petal that crosses the heart glides over it and never jumps from one side to the other
    og = np.linspace(0.26, 0.82, 15); cg = np.stack([mean(R.pose(o)[vo]) for o in og]); nf = round(LEN*R.FPS)+2; TT = np.arange(nf)/R.FPS-HOLD; push = np.zeros((nf, n, 3))
    room = lambda T, q: 0.78 + (lerp(1.35, 2.6, float(ease(T/6.5)))-0.78)*sm(0.13, 0.42, q)      # black air between the streams and the edge of the flower
    for f, T in enumerate(TT):
        o = openness(T, float(KD.swell(max(T, -1), hits))); i = min(int(np.searchsorted(og, o)), 14); k = (o-og[i-1])/(og[i]-og[i-1]); X, q, _ = centre(lerp(cg[i-1], cg[i], k), clock(T)); cp, look = camera_at(T)[:2]; push[f] = keep_clear(X, cp, look, 1.0, room(T, q))-X
    smooth = push.copy(); K = np.exp(-0.5*(np.arange(-24, 25)/8.0)**2)
    for part in (TT > 0) & (TT < CUT20), (TT >= CUT20) & (TT < CUT21), TT >= CUT21:
        j = np.flatnonzero(part); m = len(j); W = np.array([[K[y-x+24] if abs(y-x) <= 24 else 0 for y in range(m)] for x in range(m)]); smooth[j] = np.tensordot(W/W.sum(1)[:, None], push[j], 1)
    push = lerp(push, smooth, sm(0, 0.6, TT)[:, None, None])      # nothing moves before the drop
    st = {}
    def at(t):
        T = t-HOLD; cam = camera_at(T); cp, look = cam[:2]; u = clock(T); beat = float(KD.swell(max(T, -1), hits))
        o = openness(T, beat)
        P = R.pose(o)[vo]; c = mean(P); X, q, h = centre(c, u); X2 = centre(c, u+0.04)[0]; w = (1-sm(0.0, 0.17, q))*(1-sm(0.0, 0.45, h)); loose_ = 1-w; X = X + push[min(round(t*R.FPS), nf-1)]*loose_[:, None]
        tip = unit(lerp(hang_dir, unit(X2-X + 1e-6*A[:, 0]), sm(0.02, 0.25, q)[:, None]))      # flies tip first
        t_ = unit(lerp(tip, A[:, 0], w[:, None]) + A[:, 1]*(0.6*w*(1-w))[:, None]); nm = A[:, 2] - (A[:, 2]*t_).sum(1)[:, None]*t_; nm = unit(nm + 0.02*np.cross(t_, A[:, 0])); an = (roll + rate*u)*loose_; nm = nm*np.cos(an)[:, None] + np.cross(t_, nm)*np.sin(an)[:, None]; b = np.cross(nm, t_)*s.hand[:, None]
        big = 0.85*np.clip(np.linalg.norm(X-cp, axis=1)/BC.NEAR, 0.12, 1)*(1-sm(1.25, 1.55, q)); m = (loose_ > 1e-6)[vs]; j = vs[m]; own = np.einsum("nij,nj->ni", A[j], P[m]-c[j]); L = lerp(s.loc[m]*big[j][:, None], own, w[j][:, None])
        P[m] = X[j] + L[:, :1]*t_[j] + L[:, 1:2]*b[j] + L[:, 2:]*nm[j]; gone = ((q >= 1.55) | ((np.linalg.norm(X-cp, axis=1) < 0.9) & (loose_ > 0.5)))[vs]
        me = s.sm; me.vertices.foreach_set("co", P.astype(np.float32).ravel()); me.attributes["gone"].data.foreach_set("value", gone.astype(np.float32)); me.attributes["dim"].data.foreach_set("value", (0.5*(arm == 1)*sm(0.04, 0.30, q))[vs].astype(np.float32)); me.update()
        cm = p["cam"]; cm.data.lens = cam[2]; cm.data.dof.aperture_fstop = cam[3]; R.aim(cm, cp, look, float(np.linalg.norm(CORE-cp)))
        ho = lerp(0.42, 1.0, float(ease((T+0.05)/5.0))); p["heart"](ho); shut = float(ease((1-ho)/0.8)); x = max(0.0, T); pulse = KD.flash(T, 0.9); calm = 0.52*(1-float(ease((T+0.05)/2.2))); full = float(ease((T-CUT21+1)/4))
        for k, e in p["base"].items(): bpy.data.lights[k].energy = e*(1 + 0.2*pulse + 0.08*full + (0.14*beat if k == "Rim" else 0))*math.exp(lerp(0, math.log(p["final"][k]), calm))
        l = bpy.data.lights["Warm heart"]; l.energy = lerp(15, 5, float(ease(T/9))) - 3.5*float(ease((T-16)/6)) + 22*pulse; bpy.data.objects["Warm heart"].location = Vector(lerp(np.array(R.HEART), B.BASE + AX*0.42, shut)); p["glow"].default_value = lerp(0.32, 0.60, shut)
        cool.default_value = float(ease((T+0.2)/2.0)); shine.default_value = 0.42*math.exp(-((u-20.1)/0.45)**2)
        st.update(P=P, gone=gone, vs=vs, nm=nm, F=p["F"], heart=bpy.data.objects["Small heart"], cp=cp, X=X, home=float((w > 0.999).mean()), clock=u, flying=int(((w < 0.999) & (q < 1.55)).sum()))
    def faces(r): roll[last] = r; at(HOLD+19.6); return abs(st["nm"][last] @ unit(st["cp"]-st["X"][last]))
    rate[last] = 0.35; roll[last] = max(np.linspace(0, math.pi, 16, endpoint=False), key=faces)      # the last petal shows its face as it comes in, so the light has something to land on
    return at, st

if __name__ == "__main__" and "--" in sys.argv:
    av = sys.argv[sys.argv.index("--")+1:]; get = lambda f, d: av[av.index(f)+1] if f in av else d
    at, st = build(); VT.look(int(get("--res", 640)), int(get("--samples", 12))); sc = bpy.context.scene; sc.render.fps = R.FPS; D = bpy.data.objects; D["Torn petals"].pass_index = D["Small heart"].pass_index = 1; B.slider("Grain", 0.6)
    if "--steps" in av:                                      # every frame, without drawing: petals that jump further in one frame than a smooth flight would
        a, b = map(float, get("--steps", "").split(",")); old = None; was = None; pops = []
        for f in range(round(a*R.FPS), round(b*R.FPS)):
            at(f/R.FPS); on = np.zeros(len(st["X"]), bool); on[:] = np.maximum.reduceat(~st["gone"], np.flatnonzero(np.r_[True, np.diff(st["vs"]) > 0])); v = None if old is None else st["X"]-old
            if v is not None and was is not None: j = np.linalg.norm(v-was, axis=1)*on; pops += [(float(j[i]), f, int(i)) for i in np.flatnonzero(j > 0.12)]
            old, was = st["X"].copy(), v
        pops.sort(reverse=True); print(f"[check] sudden jumps: {len(pops)} in {round((b-a)*R.FPS)} frames, by {len(set(p[2] for p in pops))} petals; worst", [(round(x, 2), n, i) for x, n, i in pops[:8]], flush=True); sys.exit()
    if "--check" in av:
        for t in np.arange(*map(float, get("--check", "0,30.5,1").split(","))):
            at(t); a = st["X"].copy(); see = BC.seen(st); line = f"{st['home']*100:3.0f}% home  {st['flying']:3d} flying  clock {st['clock']:5.2f}"; at(t+1/R.FPS); print(f"[check] {t:5.2f}s heart seen {see*100:3.0f}%  {line}  biggest step {np.linalg.norm(st['X']-a, axis=1).max():.2f}", flush=True)
        sys.exit()
    out = get("--out", "/tmp/x"); os.makedirs(out, exist_ok=True)
    if "--range" in av: a, b = map(float, get("--range", "").split(",")); fr = [f for f in range(round(a*R.FPS), round(b*R.FPS)) if not os.path.exists(f"{out}/f{f:04d}.png")]
    else: fr = [round(float(x)*R.FPS) for x in get("--stills", "0").split(",")]
    for f in fr:
        t0 = time.time(); sc.frame_set(f); at(f/R.FPS); sc.render.filepath = f"{out}/f{f:04d}.png"; bpy.ops.render.render(write_still=True); b = R.brightness(sc.render.filepath)
        if b < 0.004: os.remove(sc.render.filepath); print("[risk] BLACK FRAME dropped", f, flush=True); os._exit(3)
        print(f"[drop2] frame {f} {time.time()-t0:.1f}s light {b:.3f}", flush=True)
