"""Shots 01 to 03 in one piece: the bud alone, scattered petals that find it, and the flower that grows round it and begins to open.
The end is not copied by hand: bloom_clip.py is built first, and the flower here grows into the exact flower that shot 04 starts with.

  Blender -b --factory-startup -P scripts/grow_clip.py -- --stills 0,4,9 --out DIR [--res 640] [--samples 12]
  ... --range 0,37.5      every frame (skips frames already on disk)      ... --check     is the join exact, is the heart in view
  ... --steps 0,37.5      every frame without drawing: flying petals that jump, or that appear or vanish in the picture
Clip second 0 = song second 0. No kicks here, so all is slow and smooth.
"""
import bpy, sys, os, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp1_composition as C, bloom_scene as B, video_test as VT, risk_tests as R, break_clip as BC, picture_story as PS, bloom_clip as BL

LEN = 37.5; CUT2, CUT3 = 7.5, 22.5
CORE, AX, SIDE, lerp, unit, sm, spin = BC.CORE, BC.AX, BC.SIDE, BC.lerp, PS.unit, C.smoothstep, BL.spin
ease = lambda x: float(BC.ease(x)); glide = lambda x: 0.5*ease(x) + 0.5*float(np.clip(x, 0, 1)); NU, NV = B.NU, B.NV

def camera_at(t):
    if t < CUT2: return PS.frame_cam(SIDE, 4.9, 60, (0, -0.02), 0.8)                                                                                                  # 01: still, very close
    if t < CUT3: x = ease((t-CUT2+1)/(CUT3-CUT2+2)); return PS.frame_cam(SIDE + np.array([-0.16, 0, 0.0])*(1-x) + np.array([0.42, 0, 0.12])*x, lerp(7.4, 7.0, x), 54, (0, lerp(-0.10, -0.24, x)), 0.8)      # 02: slow slide
    x = glide((t-CUT3)/(LEN-CUT3)); return PS.frame_cam(lerp(np.array([0.66, -1, 0.50]), np.array([0.34, -1, 0.44]), x), lerp(9.2, 8.6, x), 46, (0, lerp(-0.06, -0.20, x)), 0.6)      # 03: slow approach, from where the heart can be seen

def surface(S, u, v):
    """Any point of a petal: u -1..1 across, v 0..1 from foot to tip. The same as in bloom_clip.py."""
    k = math.pi/2*0.94; a = (np.arcsin(np.clip(u, -1, 1)*math.sin(k))/k + 1)/2*(NU-1); b = (1-(1-np.clip(v, 0, 1))**(1/1.7))*(NV-1); i, j = np.minimum(a.astype(int), NU-2), np.minimum(b.astype(int), NV-2); a, b = (a-i)[:, None], (b-j)[:, None]
    return (S[i, j]*(1-a) + S[i+1, j]*a)*(1-b) + (S[i, j+1]*(1-a) + S[i+1, j+1]*a)*b

def soft_petal(src):
    """The flower's petal, with a number that takes light away from it, so a petal that passes close to a lamp keeps its colour and veins."""
    m = src.copy(); m.name = "Flying petal"; t = B.Tree(m.node_tree, "sh"); k = B.shader_attr(t, "soft")
    for kind, name in (("BSDF_PRINCIPLED", "Base Color"), ("BSDF_TRANSLUCENT", 0)): n = next(x for x in m.node_tree.nodes if x.type == kind); old = n.inputs[name].links[0].from_socket; t.put(n.inputs[name], t.mix(k, B.lin("#000000"), old))
    return m

def tip_light(m):
    """A little peach light that comes through the closed tip of the bud. Returns its strength."""
    t = B.Tree(m.node_tree, "sh"); out = next(n for n in m.node_tree.nodes if n.type == "OUTPUT_MATERIAL"); old = out.inputs[0].links[0].from_socket; v = t.n("ShaderNodeValue"); v.label = "Tip light"; v.outputs[0].default_value = 0
    em = t.n("ShaderNodeEmission"); em.inputs[0].default_value = B.lin("#FF9C78"); t.put(em.inputs[1], t.m("MULTIPLY", v.outputs[0], t.step(0.30, 0.85, B.shader_attr(t, "petal_v")))); ad = t.n("ShaderNodeAddShader"); t.put(ad.inputs[0], old); t.put(ad.inputs[1], em.outputs[0]); t.put(out.inputs[0], ad.outputs[0]); return v.outputs[0]

def build():
    kept = []; Plain = PS.Stage                              # part 2 makes its own stage; keep hold of it, without changing that file
    class Keep(Plain):
        def __init__(s): super().__init__(); kept.append(s)
    PS.Stage = Keep
    try: end_at, est = BL.build()
    finally: PS.Stage = Plain
    end_at(0.0); s = kept[0]; p = s.p; n = s.n; vs, vo, first, cnt, me = p["vs"], p["vo"], p["first"], p["cnt"], s.sm; P0 = est["P"].copy(); g = np.random.default_rng(101)
    # ---- the flower: every big petal grows whole out of its foot, along its own surface, so its edge is always smooth. The ones behind the heart come first
    cen, big, lay = p["cen"], p["big"], p["layer"]; ids = np.unique(big); layer = {b: float(lay[big == b][0]) for b in ids}; mid = {b: unit(cen[big == b].mean(0)-CORE) for b in ids}; at_ = {k: VT.read(B.G["flower"].data, k) for k in ("petal_u", "petal_v")}; full = R.pose(B.OPEN)      # widths are measured as in bloom_clip.py
    late = sorted(np.unique(big[lay > 0.5]), key=lambda b: -float(s.loose[big == b].mean()))[:6]; part = dict(zip(late, (0.14, 0.24, 0.32, 0.20, 0.38, 0.44)))      # in shot 04 these six are still short
    # when each ring starts, first and last petal, and how long one petal takes
    RINGS = {0.25: (9.6, 16.2, 6.8), 0.5: (18.5, 25.5, 7.5), 0.75: (24.0, 29.2, 7.5), 1.0: (28.0, 30.3, 7.2)}; grown = []
    for l, (a, b, long_) in RINGS.items():
        face = SIDE if l < 0.4 else unit(np.array([0.5, -1, 0.47])); ring = sorted([k for k in ids if abs(layer[k]-l) < 0.1], key=lambda k: float(mid[k] @ face))
        for k, born in zip(ring, np.linspace(a, b, len(ring))):
            m = np.flatnonzero(big[vs] == k); q0 = int(vo[m[0]]//(NU*NV)); assert (vo[m]//(NU*NV) == q0).all(); i = slice(q0*NU*NV, (q0+1)*NU*NV); S = full[i].reshape(NU, NV, 3)
            grown.append(dict(m=m, i=i, u=at_["petal_u"][vo[m]]*2-1, v=at_["petal_v"][vo[m]], vv=at_["petal_v"][i].reshape(NU, NV)[NU//2], wd=np.linalg.norm(np.diff(S, axis=0), axis=2).sum(0), born=born, long=long_, end=part.get(k, 1.0), cut=k in part))
    assert sum(len(q["m"]) for q in grown) == len(vs)
    size_at = lambda q, t: q["end"] if t >= q["born"]+q["long"]-1e-6 else q["end"]*ease((t-q["born"])/q["long"])
    def grow(V, P, t):
        for q in grown:
            k = size_at(q, t)
            if k < 0.99999 or q["cut"]: thin = np.clip(np.interp(q["v"], q["vv"], q["wd"])*(0.30+0.70*k)/np.maximum(np.interp(q["v"]*k, q["vv"], q["wd"]), 1e-6), 0, 1); P[q["m"]] = surface(V[q["i"]].reshape(NU, NV, 3), q["u"]*thin, q["v"]*max(k, 1e-3))
    # ---- the flying petals: copies of the best shaped small petals, so the flower itself is never missing one
    shape = np.flatnonzero(p["nice"]); L_ = np.array([np.ptp(s.loc[first[i]:first[i]+cnt[i], 0]) for i in shape]); W_ = np.array([np.ptp(s.loc[first[i]:first[i]+cnt[i], 1]) for i in shape]); of = vs[p["F"][:, 0]]
    def whole(i):
        """How much of its own outline a petal fills. Hooked and torn shapes fill little."""
        from mathutils.geometry import convex_hull_2d
        Q = s.loc[first[i]:first[i]+cnt[i], :2]; T = Q[p["F"][of == i]-first[i]]; area = lambda K: 0.5*np.abs((K[..., 0]*np.roll(K[..., 1], -1, -1) - K[..., 1]*np.roll(K[..., 0], -1, -1)).sum(-1)); h = Q[convex_hull_2d(Q.tolist())]; return float(area(T).sum()/area(h))
    good = shape[(W_ > 0.36*L_) & (L_ > np.quantile(L_, 0.2)) & (np.array([whole(i) for i in shape]) > 0.86)]; print("[grow] well shaped petals to fly", len(good), flush=True)
    FAR, TWO, THREE = 8, 38, 46; nf = FAR + TWO + THREE; src = np.array([good[i % len(good)] for i in g.permutation(max(nf, len(good)))[:nf]]); fv = np.concatenate([np.arange(first[i], first[i]+cnt[i]) for i in src]); fs = np.repeat(np.arange(nf), cnt[src]); off = np.cumsum(np.r_[0, cnt[src]])
    faces = np.concatenate([p["F"][of == i] - first[i] + off[j] for j, i in enumerate(src)]); fm = bpy.data.meshes.new("Flying petals"); fm.from_pydata(np.zeros((len(fv), 3)).tolist(), [], faces.tolist()); fm.polygons.foreach_set("use_smooth", [True]*len(faces)); fm.materials.append(soft_petal(me.materials[0]))
    for k in ("petal_u", "petal_v", "petal_id", "rim", "layer", "tint"): B.attr(fm, k, VT.read(me, k)[fv])
    B.attr(fm, "arrive", np.full(len(fv), 9.0)); B.attr(fm, "soft", np.ones(len(fv))); fo = bpy.data.objects.new("Flying petals", fm); B.G["cols"]["Flower"].objects.link(fo); fo.pass_index = 1; loc = s.loc[fv]; hand = s.hand[src]; loc = loc/np.maximum(np.array([np.ptp(s.loc[first[i]:first[i]+cnt[i], 0]) for i in src]), 1e-3)[fs][:, None]      # all one unit long
    group = np.r_[np.zeros(FAR, int), np.ones(TWO, int), np.full(THREE, 2)]; long_ = g.uniform(0.42, 0.74, nf); roll, rate = g.uniform(-0.75, 0.75, nf), g.uniform(0.10, 0.28, nf)*g.choice([-1, 1], nf)
    # when each one lands, and on which growing petal
    land = np.full(nf, 99.0); land[group == 1] = np.r_[np.linspace(9.8, 21.9, TWO-9) + g.uniform(-0.2, 0.2, TWO-9), np.linspace(23.4, 30, 9)]; land[group == 2] = np.linspace(23.4, 36.6, THREE) + g.uniform(-0.2, 0.2, THREE)      # nine of shot 02 are still on their way at the cut
    onto = np.zeros(nf, int); su, sv = g.uniform(-0.4, 0.4, nf), g.uniform(0.40, 0.80, nf)
    for i in np.flatnonzero(group > 0): ok = [j for j, q in enumerate(grown) if q["born"]-0.6 < land[i] < q["born"]+q["long"]+2]; onto[i] = g.choice(ok) if ok else 0
    far, sw, hi = g.uniform(1.5, 2.3, nf), g.uniform(0.6, 1.4, nf), g.uniform(-1.6, 1.4, nf); a0 = np.zeros(nf)
    for k in (1, 2): i = np.flatnonzero(group == k); a0[i] = (np.arange(len(i))*0.381966*2*math.pi + g.uniform(-0.35, 0.35, len(i)))      # spread evenly round the flower
    a0[19] += 0.7                                           # this one flew straight over the heart and jumped to the other side
    AX3 = unit(np.array([0.5, -1, 0.47])); frame = {1: (*BC.view(-SIDE), SIDE), 2: (*BC.view(-AX3), AX3)}; c1 = camera_at(0.0); drift = PS.spot(c1, np.array([-0.86, -0.62, -0.90, -0.48, 0.52, 0.88, -0.20, 0.74]), np.array([0.70, -0.52, -0.12, 0.86, -0.80, -0.30, -0.90, 0.10]), np.array([2.4, 2.0, 3.0, 3.2, 2.2, 2.8, 2.9, 3.3])); dv = unit(g.normal(size=(FAR, 3)) + [0.8, 0, 0.3])*0.055
    def flying(V, t):
        """Where each flying petal is, and how many seconds until it is home."""
        X = np.zeros((nf, 3)); q = np.maximum(land-t, 0); X[:FAR] = drift + dv*(t-CUT2/2)
        x = 1-np.exp(-(q/2.4)**1.6); rad = far*x + np.where(group == 1, 0.10, 0.30)*q; a = a0 - sw*(1-np.exp(-q/6)) - 0.03*q; goal = np.tile(CORE, (nf, 1))
        for j in np.unique(onto[group > 0]): i = np.flatnonzero((onto == j) & (group > 0)); w = grown[j]; goal[i] = surface(V[w["i"]].reshape(NU, NV, 3), su[i], sv[i]*max(size_at(w, t), 0.03))
        goal = goal + 0.04*unit(goal-CORE)
        for k in (1, 2): e1, e2, e3 = frame[k]; i = group == k; X[i] = goal[i] + (1.45*rad*np.cos(a))[i, None]*e1 + (0.90*rad*np.sin(a))[i, None]*e2 + (hi*x)[i, None]*e3
        return X, q
    def keep_clear(X, cam, room, w):
        cp, look = cam[:2]; ray = CORE-cp; q = X-cp; z = q @ ray/(ray @ ray); o = q - z[:, None]*ray; m = np.linalg.norm(o, axis=1); X = X + o/np.maximum(m, 1e-3)[:, None]*(np.maximum(0, room*np.clip(z, .05, 1.6)-m)*w)[:, None]
        v = unit(look-cp); q = X-cp; z = q @ v; o = q - z[:, None]*v; m = np.linalg.norm(o, axis=1); return X + o/np.maximum(m, 1e-3)[:, None]*(np.maximum(0, 2.0-m)*(1-sm(1.0, 3.6, z))*w)[:, None]
    tip_ = tip_light(bpy.data.objects["Small heart"].data.materials[0]); lamps = [(np.array(bpy.data.objects[k].location), k) for k in ("Key", "Rim", "Top")]
    lights0 = {l.name: l.energy for l in bpy.data.lights}; st = {}
    def at(t, join=False):
        cam = camera_at(t); cp = np.asarray(cam[0], float); o = lerp(0.02, 0.15, ease((t-10)/14)) if t < CUT3 else lerp(lerp(0.02, 0.15, ease((CUT3-10)/14)), R.OPEN4(0.0), glide((t-CUT3)/(LEN-CUT3)))
        V = R.pose(o); P = V[vo]; grow(V, P, t); gone = np.zeros(len(vs), bool)
        for q in grown: gone[q["m"]] = size_at(q, t) < 0.004
        me.vertices.foreach_set("co", P.astype(np.float32).ravel()); me.attributes["gone"].data.foreach_set("value", gone.astype(np.float32)); me.update()
        # the flying petals show their face to the camera most of the time, so they never turn into thin lines
        shot = 0 if t < CUT2 else 1 if t < CUT3 else 2; show = (group == shot) & (land > t) | ((group == 1) & (shot == 2) & (land > t) & (land > CUT3)); clear = lambda t_: keep_clear(flying(V, t_)[0], cam, 1.05 if shot == 1 else lerp(1.35, 1.75, ease((t_-CUT3)/10)), sm(0.4, 2.8, np.maximum(land-t_, 0)))
        X = clear(t); q = np.maximum(land-t, 0)
        if shot == 0: X = flying(V, t)[0]; tip = unit(dv + 0.02*np.stack([np.cos(a_ := np.arange(nf)*2.4), 0*a_, np.sin(a_)], 1)[:FAR]); tip = np.r_[tip, np.tile([1.0, 0, 0], (nf-FAR, 1))]
        else: tip = unit(clear(t+0.05)-X + 1e-7*np.array([1.0, 0, 0]))
        see = unit(cp-X); tip = unit(tip - 0.55*(tip*see).sum(1)[:, None]*see); nm = unit(see - (see*tip).sum(1)[:, None]*tip); an = 0.95*np.sin(roll*2 + rate*t*2.2); b = np.cross(nm, tip); nm = nm*np.cos(an)[:, None] + b*np.sin(an)[:, None]; b = np.cross(nm, tip)*hand[:, None]
        size = long_*np.clip(np.linalg.norm(X-cp, axis=1)/BC.NEAR, 0.12, 1.25)*(1 if shot == 0 else sm(0.0, 1.4, q))*show; L = loc*size[fs][:, None]; Y = X[fs] + L[:, :1]*tip[fs] + L[:, 1:2]*b[fs] + L[:, 2:]*nm[fs]; Y[~show[fs]] = CORE; fm.vertices.foreach_set("co", Y.astype(np.float32).ravel()); fm.update()
        cm = p["cam"]; cm.data.lens = float(cam[2]); cm.data.dof.aperture_fstop = float(cam[3]); R.aim(cm, cp, cam[1], float(np.linalg.norm(CORE-cp)))
        # light: out of the dark, only the bud; then the moonlight comes up while the flower grows, and at the end it is the light of shot 04, with a stronger heart, because here it is seen from far away
        inner = ease((t-CUT3+4)/5); k3 = ease((t-CUT3+1)/(LEN-CUT3+1)); heart = lerp(0.05*ease((t-10)/12), 0.55, k3); calm = lerp(1.0, 0.70, ease((t-5)/15)) if t < CUT3 else lerp(0.70, 0.22, k3); wake = lerp(0.35, 1.0, ease(t/5.5)); breath = 1 + 0.07*math.sin(2*math.pi*t/7.5)*(1-ease((t-CUT3)/8))
        p["heart"](heart); shut = ease((1-heart)/0.8)
        for nm_, e in p["base"].items(): bpy.data.lights[nm_].energy = e*math.exp(lerp(0, math.log(p["final"][nm_]), calm))*lerp(0.55, 1.0, ease(t/6))
        bpy.data.lights["Warm heart"].energy = lerp(lerp(10, 16, ease((t-CUT2)/12)), 40, k3)*lerp(1, 2.4, inner)*wake*breath; bpy.data.objects["Warm heart"].location = lerp(np.array(R.HEART), B.BASE + AX*0.42, shut).tolist(); p["glow"].default_value = lerp(0.42, 0.62, k3)*lerp(1, 2.6, inner)*wake*breath
        tip_.default_value = 0.26*ease((t-CUT3+3)/3)*(1-ease((t-28)/(LEN-28)))
        got = lambda Q: sum(bpy.data.lights[k].energy/np.maximum(((Q-l)**2).sum(-1), 0.05) for l, k in lamps); dim = np.clip((0.9*got(CORE)/got(X))**1.5, 0.05, 1)*lerp(1, 0.65, k3); fm.attributes["soft"].data.foreach_set("value", dim[fs].astype(np.float32)); fm.update()
        st.update(P=P, gone=gone, vs=vs, F=p["F"], heart=bpy.data.objects["Small heart"], cp=cp, X=X, show=show, size=size, home=sum(size_at(q, t) >= q["end"]-1e-6 for q in grown))
    st.update(P0=P0, end_at=end_at, est=est, lights0=lights0, many=len(grown)); return at, st

if __name__ == "__main__" and "--" in sys.argv:
    av = sys.argv[sys.argv.index("--")+1:]; get = lambda f, d: av[av.index(f)+1] if f in av else d
    at, st = build(); VT.look(int(get("--res", 640)), int(get("--samples", 12))); sc = bpy.context.scene; sc.render.fps = R.FPS; D = bpy.data.objects; D["Torn petals"].pass_index = D["Small heart"].pass_index = 1; B.slider("Grain", 0.6)
    if "--steps" in av:
        a, b = (round(float(x)*R.FPS) for x in get("--steps", "").split(",")); old = was = seen_ = None; jumps, pops = [], []
        for f in range(a, b):
            if f/R.FPS in (CUT2, CUT3): old = was = seen_ = None
            at(f/R.FPS); bpy.context.view_layer.update(); c = sc.camera; M = np.array(c.matrix_world.inverted()); q = st["X"] @ M[:3, :3].T + M[:3, 3]; z = np.maximum(-q[:, 2], 0.05); h = 18/c.data.lens*z; inside = (q[:, 2] < 0) & (np.abs(q[:, 0]/h) < 1.05) & (np.abs(q[:, 1]/h) < 0.62); on = st["size"]/h > 0.004
            if seen_ is not None: pops += [(round(float((st["size"]/h)[i]), 3), f, int(i)) for i in np.flatnonzero((on != seen_) & inside & (st["size"]/h > 0.02))]
            v = None if old is None else st["X"]-old
            if v is not None and was is not None: j = np.linalg.norm(v-was, axis=1)/h*on*inside; jumps += [(round(float(j[i]), 3), f, int(i)) for i in np.flatnonzero(j > 0.006)]
            old, was, seen_ = st["X"].copy(), v, on
        jumps.sort(reverse=True); pops.sort(reverse=True); print(f"[check] frames {a}-{b}: {len(jumps)} jumps, worst {jumps[:6]}; {len(pops)} appear or vanish in view {pops[:6]}", flush=True); sys.exit()
    if "--check" in av:
        def state(): h = D["Small heart"].data; a = np.empty(len(h.vertices)*3, np.float32); h.vertices.foreach_get("co", a); return st["P"].copy(), a, {l.name: l.energy for l in bpy.data.lights}, st["gone"].copy()
        at(LEN); a = state(); st["end_at"](0.0); st["P"], st["gone"] = st["est"]["P"], st["est"]["gone"]; b = state()
        print(f"[check] join to shot 04: petals move {np.linalg.norm(a[0]-b[0], axis=1).max():.4f}, shown differently {int((a[3] != b[3]).sum())}, heart {np.abs(a[1]-b[1]).max():.4f}, lights {max(abs(a[2][k]-b[2][k]) for k in a[2]):.4f}", flush=True)
        for t in np.arange(0, LEN, 1.5): at(t); print(f"[check] {t:5.2f}s heart seen {BC.seen(st)*100:3.0f}%  flying {int(st['show'].sum())}  petals grown {st['home']} of {st['many']}", flush=True)
        sys.exit()
    out = get("--out", "/tmp/x"); os.makedirs(out, exist_ok=True)
    if "--range" in av: a, b = map(float, get("--range", "").split(",")); fr = [f for f in range(round(a*R.FPS), round(b*R.FPS)) if not os.path.exists(f"{out}/f{f:04d}.png")]
    else: fr = [round(float(x)*R.FPS) for x in get("--stills", "0").split(",")]
    for f in fr:
        t0 = time.time(); sc.frame_set(f); at(f/R.FPS); sc.render.filepath = f"{out}/f{f:04d}.png"; bpy.ops.render.render(write_still=True); b = R.brightness(sc.render.filepath)
        if b < 0.002: os.remove(sc.render.filepath); print("[risk] BLACK FRAME dropped", f, flush=True); os._exit(3)
        print(f"[grow] frame {f} {time.time()-t0:.1f}s light {b:.4f}", flush=True)
