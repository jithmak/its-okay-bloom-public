"""Cheap tests of the three risky shots in video/PLAN.md. Never writes bloom.blend.

  Blender -b --factory-startup -P scripts/risk_tests.py -- --shot 4|8|22 --stills 0,2.5,7 --out DIR [--res 640] [--samples 12]
  ... --range 0,7.5   renders every frame of those seconds (skips frames already on disk)
Seconds are counted from the start of the shot.
"""
import bpy, sys, os, math, time
import numpy as np
from mathutils import Vector, Quaternion
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp1_composition as C, bloom_scene as B, video_test as VT

FPS = 24; O = Vector(B.ONE); AX = np.array(B.AXIS); HEART = B.BASE + AX*0.62*B.SIZE
ease = lambda x: (lambda y: y*y*y*(y*(6*y-15)+10))(np.clip(x, 0, 1))
def pose(o):
    P = B.G["poses"][0]; k = B.OPEN_KEYS; i = min(max(np.searchsorted(k, o) - 1, 0), len(k)-2); f = (o-k[i])/(k[i+1]-k[i]); return P[i]*(1-f) + P[i+1]*f

def cam(name, lens, fstop):
    cd = bpy.data.cameras.new(name); ob = bpy.data.objects.new(name, cd); bpy.context.scene.collection.objects.link(ob); bpy.context.scene.camera = ob
    cd.lens = lens; cd.clip_start = 0.01; cd.dof.use_dof = True; cd.dof.aperture_fstop = fstop; ob.rotation_mode = "QUATERNION"; return ob
def aim(ob, pos, look, focus=None):
    pos, look = Vector(pos), Vector(look); ob.location = pos; ob.rotation_quaternion = (look-pos).to_track_quat("-Z", "Y"); ob.data.dof.focus_distance = focus or (look-pos).length
def spline(K, x):
    """Smooth curve through evenly spaced points K, x in 0..1."""
    K = np.asarray(K, float); n = len(K)-1; s = np.clip(x, 0, 1)*n; i = min(int(s), n-1); f = s-i; p = lambda j: K[min(max(j, 0), n)]
    a, b, c, d = p(i-1), p(i), p(i+1), p(i+2); return 0.5*(2*b + (c-a)*f + (2*a-5*b+4*c-d)*f*f + (3*b-a-3*c+d)*f**3)

def pearl_heart():
    """First half of the video: no peach inside the flower yet. It is saved for the ending."""
    for n in B.G["flower"].data.materials[0].node_tree.nodes:
        if n.type == "MIX" and n.data_type == "RGBA" and abs(n.inputs[7].default_value[0]-B.PEACH[0]) < 1e-3 and abs(n.inputs[7].default_value[2]-B.PEACH[2]) < 1e-3 and not n.inputs[7].is_linked: n.inputs[7].default_value = B.lin("#EFE8FB"); print("[risk] pearl heart")
    bpy.data.lights["Warm heart"].color = B.lin("#EBE2FF")[:3]

def heart_detail(rings=((5, 0.60, 0.36, 4, 14, -20, 0.95, 0.030), (6, 0.84, 0.46, 6, 27, -12, 0.85, 0.045))):
    """Close-ups only: the four rolled centre petals become two rings of small rounded ones. The cover keeps its own heart."""
    fl = B.G["flower"].data; ly, lo = VT.read(fl, "layer"), VT.read(fl, "loose"); lo[ly < 0.1] = 99; fl.attributes["loose"].data.foreach_set("value", lo); M = np.array(Vector((0, 0, 1)).rotation_difference(B.AXIS).to_matrix())
    def make(o):
        rng = np.random.default_rng(12); V, F, A, n = [], [], [], 0; k = 0.55 + 0.45*min(1, o/0.7)
        for ri, (c, L, W, p0, p1, fl_, cup, ruf) in enumerate(rings):
            for j in range(c):
                p, fc, at = B.petal(L*rng.uniform(0.92, 1.08), W*rng.uniform(0.92, 1.08), math.radians(p0), math.radians(p1*k*rng.uniform(0.85, 1.15)), math.radians(fl_), cup, ruf, rng); a = 2*math.pi*(j + 0.5*ri + rng.uniform(-0.12, 0.12))/c; ca, sa = math.cos(a), math.sin(a)
                V.append(p @ np.array([[ca, sa, 0], [-sa, ca, 0], [0, 0, 1]])); F.append(fc+n); n += len(p); at["petal_id"] = np.full(len(p), 40 + ri*7 + j + 0.37); at["layer"] = np.full(len(p), 0.10); A.append(at)
        return np.concatenate(V)*B.SIZE @ M.T + B.BASE, np.concatenate(F), {q: np.concatenate([a[q] for a in A]) for q in A[0]}
    V, F, A = make(B.OPEN); me = bpy.data.meshes.new("Heart petals"); me.from_pydata(V.tolist(), [], F.tolist()); me.polygons.foreach_set("use_smooth", [True]*len(F)); me.materials.append(fl.materials[0]); A["tint"] = B.tint_field(V, A)*0.5
    for q, d in A.items(): B.attr(me, q, d)
    ob = bpy.data.objects.new("Heart petals", me); B.G["cols"]["Flower"].objects.link(ob); ob.pass_index = 1
    def at(o): me.vertices.foreach_set("co", make(o)[0].astype(np.float32).ravel()); me.update()
    return me, V, at

# ------------------------------------------------------------------ shot 4: a glide between petals
OPEN4 = lambda t: 0.44 + 0.26*float(ease(t/7.5))
def field(P, lo, h, n):
    """Distance to the nearest petal on a grid, good up to about 0.55."""
    D = np.full((n, n, n), 9.0, np.float32); i = np.floor((P-lo)/h).astype(int); i = i[((i >= 0) & (i < n)).all(1)]; D[tuple(i.T)] = 0
    st = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]
    for _ in range(9):
        E = D.copy()
        for s in st:
            w = h*math.sqrt(sum(x*x for x in s))
            for g in (1, -1): E = np.minimum(E, np.roll(D, [g*x for x in s], (0, 1, 2)) + w)
        D = E
    return D
def tree(o):
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons(pose(o).tolist(), B.G["poses"][1].tolist())
def plan4(seeds=5, n_t=14, n_p=1500):
    """Search for a flight that never touches a petal: start in the gap between two outer petals, climb over a rim, end looking into the heart."""
    lo, h, n = np.array([-2.9]*3), 0.06, 97; ts = np.linspace(0, 7.5, n_t); D = [field(pose(OPEN4(t)), lo, h, n) for t in ts]; bv = [tree(OPEN4(t)) for t in np.linspace(0, 7.5, 9)]
    e1 = np.cross(AX, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(AX, e1); at = lambda k, p: D[k][tuple(np.clip(np.floor((p-lo)/h).astype(int), 0, n-1).T)]; best = None
    for seed in range(seeds):
        rng = np.random.default_rng(seed); cost = None; back, pts = [], []; az = rng.uniform(0, 2*math.pi)
        for k in range(n_t):
            x = k/(n_t-1); r = rng.uniform(0.0, 2.3, 30000); a = rng.uniform(0, 2*math.pi, 30000); z = rng.uniform(0.2, 3.0, 30000); p = B.BASE + (r*np.cos(a))[:, None]*e1 + (r*np.sin(a))[:, None]*e2 + z[:, None]*AX; c = at(k, p)
            q = 9*np.maximum(0, 0.24-c)/0.1 + (1.5*np.maximum(0, c-0.32) if x < 0.55 else 0)
            if x < 0.45: q = q + 3*(r-1.45)**2 + 3*(z-1.0)**2 + 0.5*(1-np.cos(a-az))
            if x > 0.85: q = q + 6*np.linalg.norm(p-END4, axis=1)**2
            ok = np.nonzero(c > 0.15)[0]; near = ok[np.argsort(q[ok])[:n_p//2]]; j = np.unique(np.concatenate([near, rng.choice(ok, n_p//2)])); p, q = p[j], q[j]; pts.append(p)
            if cost is None: cost = q; back.append(None); continue
            prev = pts[-2]; d = np.linalg.norm(p[:, None]-prev[None], axis=2); tr = 7*d*d + np.where(d > 0.50, 500, 0); I, J = np.nonzero(d <= 0.50)
            for f in (0.2, 0.4, 0.6, 0.8): m = prev[J]*(1-f) + p[I]*f; tr[I, J] += np.where(np.minimum(at(k-1, m), at(k, m)) < 0.13, 500, 0)
            tot = tr + cost[None]; b = tot.argmin(1); back.append(b); cost = tot[np.arange(len(p)), b] + q
        i = int(cost.argmin()); path = []
        for k in range(n_t-1, -1, -1): path.append(pts[k][i]); i = back[k][i] if k else i
        W = smooth4(np.array(path[::-1])); near, hits = check4(W); depth = view4(W, bv); score = 3*min(near, 0.2)/0.2 - 5*hits + 4*depth; print(f"[risk] path {seed}: cost {cost.min():.1f}, nearest petal {near:.2f}, petals crossed {hits}, open view {depth:.2f}")
        if best is None or score > best[0]: best = (score, W)
    return best[1]
END4 = np.array(HEART) + np.array([-0.35, -2.05, 0.30])
def smooth4(W):
    for _ in range(2): W[1:-1] = 0.25*W[:-2] + 0.5*W[1:-1] + 0.25*W[2:]
    return W
def even4(W, n=41):
    """The same flight at an even speed, with a gentle start and end."""
    P = np.array([spline(W, x) for x in np.linspace(0, 1, 400)]); a = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); a /= a[-1]
    x = np.linspace(0, 1, n); y = 0.65*x + 0.35*x*x*(3-2*x); return np.stack([np.interp(y, a, P[:, i]) for i in range(3)], 1)
def check4(W):
    near, hits, last = 9, 0, None
    for t in np.linspace(0, 7.5, 61):
        p = Vector(spline(W, t/7.5)); bv = tree(OPEN4(t)) if abs(t*2-round(t*2)) < 0.01 else bv; near = min(near, bv.find_nearest(p)[3])
        if last is not None and (p-last).length > 1e-6 and bv.ray_cast(last, (p-last).normalized(), (p-last).length)[0]: hits += 1
        last = p
    return near, hits
def dir4(W, x):
    p = spline(W, x); ahead = spline(W, min(1, x+0.2)) + (spline(W, 1)-spline(W, 0.8))*max(0, x-0.8)*5; d1 = ahead-p; d1 /= np.linalg.norm(d1)+1e-9; d2 = HEART + AX*0.35 - p; d2 /= np.linalg.norm(d2); w = 0.45 + 0.55*float(ease(x/0.7)); d = d1*(1-w) + d2*w; return p, d/np.linalg.norm(d)
def view4(W, bv):
    """Share of the picture that shows something at a pleasant distance, not a wall and not empty black."""
    g = []
    for i, x in enumerate(np.linspace(0, 1, 9)):
        p, d = dir4(W, x); q = Vector(d).to_track_quat("-Z", "Y")
        for u in np.linspace(-0.75, 0.75, 7):
            for v in np.linspace(-0.42, 0.42, 5): h = bv[i].ray_cast(Vector(p), q @ Vector((u, v, -1)).normalized()); g.append(1.0 if h[0] and 0.40 < h[3] < 3.0 else (0.35 if not h[0] else 0.0))
    return float(np.mean(g))
def shot4():
    VT.build(); f = os.path.join(C.ROOT, "video/shot04_path.npy"); W = np.load(f) if os.path.exists(f) else plan4(); np.save(f, W); W = even4(W); print("[risk] flight: nearest petal %.2f, petals crossed %d" % check4(W))
    pearl_heart(); heart = heart_detail()[2]; c = cam("Shot 04", 22, 0.9); B.slider("Break-up", 0.0); bpy.data.objects["Loose blocks"].hide_render = True
    def at(t): B.slider("Openness", OPEN4(t)); heart(OPEN4(t)); x = t/7.5; p, d = dir4(W, x); aim(c, p, p+d, 0.8 + 0.9*float(ease(x)))
    return at

# ------------------------------------------------------------------ shot 8: the flower breaks
def shot8():
    B.setup(); B.add_lights(); B.add_flower(); B.add_blocks(); B.add_one(); B.add_heart(); B.slider("Break-up", 0.0)
    for n in ("Loose blocks", "Streaks"): bpy.data.objects[n].hide_render = True
    rng = np.random.default_rng(8); F = B.G["poses"][1]; V = pose(B.OPEN); me = B.G["flower"].data; nv = len(V); at0 = {k: VT.read(me, k) for k in ("petal_u", "petal_v", "petal_id", "rim", "layer", "tint")}
    # torn strips: long pieces that follow the petal's own direction
    pid = np.floor(at0["petal_id"]).astype(int); fc = lambda a: a[F].mean(1); fp = pid[F[:, 0]]; fu, fv = fc(at0["petal_u"]), fc(at0["petal_v"]); ctr = V[F].mean(1); sh = np.zeros(len(F), int); ns = 0
    wob = 0.10*C.noise3(ctr, 31, 3.0) + 0.05*C.noise3(ctr, 32, 8.0)
    for k in np.unique(fp):
        s = fp == k; m = int(9 + 3*at0["layer"][F[s][0, 0]]*4); su, sv = rng.random(m), rng.random(m)**0.8
        sh[s] = ns + ((((fu[s]+wob[s])[:, None]-su)*2.6)**2 + (((fv[s]+wob[s]*0.7)[:, None]-sv)*1.25)**2).argmin(1); ns += m
    key = sh[:, None]*nv + F; uq, inv = np.unique(key.ravel(), return_inverse=True); vs, vo = uq//nv, uq % nv; F2 = inv.reshape(-1, 4); H = V[vo]
    N = np.empty(nv*3, np.float32); me2 = bpy.data.meshes.new("t"); me2.from_pydata(V.tolist(), [], F.tolist()); me2.vertex_normals.foreach_get("vector", N); N = N.reshape(-1, 3)
    sm = bpy.data.meshes.new("Torn petals"); sm.from_pydata(H.tolist(), [], F2.tolist()); sm.polygons.foreach_set("use_smooth", [True]*len(F2)); sm.materials.append(me.materials[0])
    for k, a in at0.items(): B.attr(sm, k, a[vo])
    B.attr(sm, "gone", np.zeros(len(H))); sm.normals_split_custom_set_from_vertices(N[vo].tolist()); so = bpy.data.objects.new("Torn petals", sm); B.G["cols"]["Flower"].objects.link(so); so.pass_index = 1
    ng, t_, I, out = B.group("Wear away", []); d = t_.n("GeometryNodeDeleteGeometry", domain="FACE"); t_.put(d.inputs[0], I["Geometry"]); c = t_.n("FunctionNodeCompare", operation="GREATER_THAN"); t_.put(c.inputs[0], t_.named("gone")); t_.put(c.inputs[1], 0.5); t_.put(d.inputs[1], c.outputs[0]); t_.put(out, d.outputs[0]); B.use_group(so, ng)
    cnt = np.maximum(np.bincount(vs, minlength=ns), 1); cen = np.stack([np.bincount(vs, H[:, i], ns)/cnt for i in range(3)], 1); nrm = np.stack([np.bincount(vs, N[vo][:, i], ns)/cnt for i in range(3)], 1)
    # when and where each strip goes: the heart first, then outward; a push along the petal, then one current past the block
    r = np.linalg.norm(cen-HEART, axis=1); rel = 0.30*(r/r.max())**1.1 + rng.uniform(-0.06, 0.16, ns); rel = np.maximum(rel, 0.02)
    ra, rb = VT.rush_paths(cen, rng); dirn = (cen-HEART)/r[:, None]; push = dirn*rng.uniform(0.55, 1.20, ns)[:, None] + nrm*rng.normal(size=ns)[:, None]*0.18 + AX*0.30
    ax = np.cross(nrm + rng.normal(size=(ns, 3))*0.3, dirn); ax /= np.linalg.norm(ax, axis=1)[:, None]; spin = rng.uniform(0.5, 1.7, ns)*rng.choice([-1, 1], ns)
    dur = rng.uniform(2.1, 4.2, ns)
    def move(P, s, t):
        dt = np.maximum(0, t-rel[s]); q = np.clip(dt/dur[s], 0, 1.15)**1.9; a = spin[s]*dt**1.25*0.8; R = P-cen[s]; k = ax[s]; ca, sa = np.cos(a)[:, None], np.sin(a)[:, None]
        R = R*ca + np.cross(k, R)*sa + k*((R*k).sum(1))[:, None]*(1-ca); jolt = dirn[s]*(0.13*(r[s]/r.max())*(1-math.exp(-max(t, 0)/0.07)))[:, None]; return cen[s] + R + jolt + push[s]*(1-np.exp(-dt/0.26))[:, None] + ra[s]*(q*q)[:, None] + rb[s]*(2*q*(1-q))[:, None], dt
    late = rng.uniform(0.0, 1.0, ns)**0.8; wear = lambda P, s: 0.40 + 1.5*late[s] + 1.3*np.clip(0.5 + 0.42*C.noise3(P, 41, 5.0) + 0.16*C.noise3(P, 42, 16.0), 0, 1)
    wv = wear(H, vs)
    # blocks are what the strips wear down to
    T3 = np.concatenate([F2[:, [0, 1, 2]], F2[:, [0, 2, 3]]]); a, b, c_ = (H[T3[:, i]] for i in range(3)); cr = np.cross(b-a, c_-a); ar = np.linalg.norm(cr, axis=1); i = rng.choice(len(T3), 90000, p=ar/ar.sum())
    r1, r2 = np.sqrt(rng.random(len(i))), rng.random(len(i)); W = np.stack([1-r1, r1*(1-r2), r1*r2], 1); p = (H[T3[i]]*W[:, :, None]).sum(1); sz = rng.uniform(0.032, 0.066, len(p)); k = C.poisson(p, sz*1.25); i, p, sz = i[k], p[k], sz[k]; bs = vs[T3[i, 0]]; wb = wear(p, bs); n = len(p)
    bn = cr[i]/(ar[i][:, None]+1e-12); g = bpy.data.meshes.new("Break blocks"); g.from_pydata(p.tolist(), [], []); rot0 = np.array([B.frame(x) for x in bn]); tum = rng.normal(size=(n, 3))*1.6; sc_ = rng.normal(size=(n, 3))*np.array([0.42, 0.42, 0.42])
    VT.attrs(g, rot=rot0, size=np.zeros((n, 3)), tint=np.clip(0.36 + 0.28*rng.normal(size=n), 0.03, 1)); bo = bpy.data.objects.new("Break blocks", g); B.G["cols"]["Loose blocks"].objects.link(bo); bo.pass_index = 2
    ng, t_, I, out = B.group("Break blocks", [("Instance", "NodeSocketObject")]); oi = t_.n("GeometryNodeObjectInfo"); t_.put(oi.inputs["Object"], I["Instance"]); e = t_.n("FunctionNodeEulerToRotation"); t_.put(e.inputs[0], t_.named("rot", "FLOAT_VECTOR"))
    ip = t_.n("GeometryNodeInstanceOnPoints"); t_.put(ip.inputs["Points"], I["Geometry"]); t_.put(ip.inputs["Instance"], oi.outputs["Geometry"]); t_.put(ip.inputs["Rotation"], e.outputs[0]); t_.put(ip.inputs["Scale"], t_.named("size", "FLOAT_VECTOR")); t_.put(out, ip.outputs[0]); B.use_group(bo, ng, Instance=bpy.data.objects["Block"])
    pearl_heart(); B.G["flower"].hide_render = True; bpy.data.objects["Block"].pass_index = 2; print("[risk] strips", ns, "blocks", n)
    cm = cam("Shot 08", 33, 0.45); cp = Vector(B.CAM_TARGET) + Vector((0, -1, 0.03)).normalized()*B.CAM_DIST; aim(cm, cp, Vector(B.CAM_TARGET) + Vector((-0.15, 0, 0.30)), 9.6); cpn = np.array(cp); ray = B.ONE-cpn; base = {l[0]: l[4] for l in B.LIGHTS}
    def clear(P, room):
        """Nothing may pass in front of the warm block."""
        rel_ = P-cpn; s = rel_ @ ray/(ray @ ray); side = rel_-s[:, None]*ray; dd = np.linalg.norm(side, axis=1); need = room*s*(s < 1.02)*(s > 0); return P + side*(np.maximum(0, need-dd)/np.maximum(dd, 1e-3))[:, None]
    room_s, room_b = rng.uniform(0.50, 0.85, ns), 0.13 + 0.42*rng.random(n)**2.2
    first = np.searchsorted(vs, np.arange(ns)); assert (np.diff(vs) >= 0).all()
    def avoid(P):
        """Whole strips slide aside, so none comes within about a block's width of the warm block in the picture."""
        rel_ = P-cpn; s = rel_ @ ray/(ray @ ray); side = (rel_-s[:, None]*ray)/np.maximum(s, 0.05)[:, None]; dd = np.where((s > 0.05) & (s < 1.30), np.linalg.norm(side, axis=1), 9)
        near = np.minimum.reduceat(dd, first); c_s = np.stack([np.add.reduceat(side[:, i], first) for i in range(3)], 1)/cnt[:, None]; u = c_s/np.maximum(np.linalg.norm(c_s, axis=1), 1e-3)[:, None]
        reach = np.minimum.reduceat((side*u[vs]).sum(1), first); depth = np.add.reduceat(s, first)/cnt; f = C.smoothstep(0, 1, (0.62-near)/0.34); return u*(f*np.maximum(0, 0.30-reach)*np.clip(depth, 0.05, 1.3))[:, None]
    def closest(P, live):
        """Smallest gap in the picture between a visible strip and the block's centre, in block widths."""
        rel_ = P[live]-cpn; s = rel_ @ ray/(ray @ ray); side = np.linalg.norm(rel_-s[:, None]*ray, axis=1)/s; k = (s > 0.05) & (s < 1.02); return side[k].min()/0.135 if k.any() else 99
    def setv(m, co, **kw):
        m.vertices.foreach_set("co", co.astype(np.float32).ravel())
        for k, x in kw.items(): m.attributes[k].data.foreach_set("vector" if x.ndim == 2 else "value", x.astype(np.float32).ravel())
        m.update()
    def at(t):
        t -= HOLD8; P, dt = move(H, vs, t); cc = move(cen, np.arange(ns), t)[0]; P = P + avoid(P)[vs]*np.clip(dt/0.35, 0, 1)[:, None]
        gone = dt > wv; setv(sm, P, gone=gone.astype(float)); print("[risk] strip gap to block: %.1f block widths" % closest(P, ~gone)) if t > 0 else None; Q, dtb = move(p, bs, t); u = np.maximum(0, dtb-wb+0.10); grow = np.clip(u/0.16, 0, 1); Q = clear(Q + sc_*(1-np.exp(-u/1.4))[:, None]*0.9, room_b)
        setv(g, Q, rot=rot0 + tum*u[:, None], size=np.stack([sz, sz, sz*0.6], 1)*grow[:, None]); x = max(0.0, t); pulse = float(ease(x/0.22))*math.exp(-x/0.9)
        for nm, e0 in base.items(): bpy.data.lights[nm].energy = e0*(1 + 0.25*pulse)*(1 - 0.35*float(ease((x-1.6)/2.2)))
        bpy.data.lights["Warm heart"].energy = 9 + 60*pulse
    return at
HOLD8 = 0.5                                       # the frozen moment before the drop

# ------------------------------------------------------------------ shot 22: warmth travels in along the petals
def shot22():
    VT.build(); B.slider("Break-up", 0.0); B.slider("Lean", 1.0); bpy.data.objects["Loose blocks"].hide_render = True
    me = B.G["flower"].data; V = pose(B.OPEN) + VT.read(me, "lean", 3); tip = np.array(B.G["tip"]); far = np.linalg.norm(HEART-tip); pid = VT.read(me, "petal_id"); own = (pid*0.618) % 1.0 - 0.5
    arr = np.linalg.norm(V-tip, axis=1)/far + 0.10*own + 0.07*C.noise3(V, 51, 2.0); B.attr(me, "arrive", arr); hm, hv, _ = heart_detail(); core = lambda P: 1 - C.smoothstep(0.55, 1.25, np.linalg.norm(P-HEART, axis=1)); B.attr(me, "core", core(V)); B.attr(hm, "core", core(hv)); B.attr(hm, "arrive", np.linalg.norm(hv-tip, axis=1)/far)
    m = me.materials[0]; t = B.Tree(m.node_tree, "sh"); W = t.n("ShaderNodeValue"); W.label = "Warmth"
    pb = next(x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED"); tr = next(x for x in m.node_tree.nodes if x.type == "BSDF_TRANSLUCENT"); col = pb.inputs["Base Color"].links[0].from_socket
    u, v = B.shader_attr(t, "petal_u"), B.shader_attr(t, "petal_v"); a = B.shader_attr(t, "arrive")
    ridge = t.m("POWER", t.m("ABSOLUTE", t.m("COSINE", t.m("MULTIPLY", u, math.pi*13))), 6.0)          # the ridges carry it a little ahead
    x = t.m("SUBTRACT", t.m("ADD", W.outputs[0], t.m("MULTIPLY", ridge, 0.13)), a); warm = t.step(0.0, 0.55, x); front = t.m("MULTIPLY", t.step(0.0, 0.24, x), t.m("SUBTRACT", 1.0, t.step(0.24, 0.85, x)))
    k = t.m("ADD", t.m("MULTIPLY", warm, t.m("ADD", 0.13, t.m("MULTIPLY", B.shader_attr(t, "core"), 0.42))), t.m("MULTIPLY", front, 0.50)); new = t.mix(k, col, B.lin("#FFBE9A")); t.put(pb.inputs["Base Color"], new); t.put(tr.inputs[0], new)
    c = cam("Shot 22", 42, 0.8); tv, hv_ = Vector(tip), Vector(HEART); K_look = [O*0.40 + tv*0.60, tv*0.72 + hv_*0.28, tv*0.32 + hv_*0.68, hv_ + B.AXIS*0.30]
    K_pos = [k + Vector(d) for k, d in zip(K_look, ((-0.45, -2.6, 0.10), (-0.50, -2.7, 0.15), (-0.45, -2.8, 0.25), (-0.35, -3.0, 0.35)))]
    hl = bpy.data.lights["Warm heart"]
    def at(s):
        x = s/7.5; W.outputs[0].default_value = -0.10 + 1.55*float(x*0.75 + 0.25*ease(x)); y = float(x*0.8 + 0.2*ease(x)); aim(c, spline(K_pos, y), spline(K_look, y)); hl.energy = 9 + 5.5*float(ease((x-0.6)/0.4))
    return at

def brightness(path):
    im = bpy.data.images.load(path); a = np.empty(len(im.pixels), np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im); return float(a.reshape(-1, 4)[:, :3].mean())
def guard(path, last):
    """The graphics card can start giving black frames in a long run. Drop such a frame and stop with code 3, so a fresh run can carry on from here."""
    b = brightness(path)
    if last is not None and last > 0.01 and b < 0.1*last: os.remove(path); print(f"[risk] BLACK FRAME dropped: {path}", flush=True); sys.stdout.flush(); os._exit(3)
    return b

if __name__ == "__main__" and "--" in sys.argv:
    av = sys.argv[sys.argv.index("--")+1:]; get = lambda f, d: av[av.index(f)+1] if f in av else d
    n = get("--shot", "4"); at = {"4": shot4, "8": shot8, "22": shot22}[n](); VT.look(int(get("--res", 640)), int(get("--samples", 12))); sc = bpy.context.scene; sc.render.fps = FPS; out = get("--out", "/tmp/x"); os.makedirs(out, exist_ok=True)
    if n == "8": bpy.data.objects["Torn petals"].pass_index = 1; bpy.data.objects["Break blocks"].pass_index = 2
    B.slider("Grain", 0.6)
    if "--range" in av: a, b = map(float, get("--range", "").split(",")); fr = [f for f in range(round(a*FPS), round(b*FPS)) if not os.path.exists(f"{out}/f{f:04d}.png")]
    else: fr = [round(float(x)*FPS) for x in get("--stills", "0").split(",")]
    last = None
    for f in fr:
        t0 = time.time(); sc.frame_set(f); at(f/FPS); sc.render.filepath = f"{out}/f{f:04d}.png"; bpy.ops.render.render(write_still=True); last = guard(sc.render.filepath, last); print(f"[risk] shot {n} frame {f} {time.time()-t0:.1f}s", flush=True)
