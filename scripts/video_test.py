"""The One That Stayed: rough silent test. Builds on bloom_scene.py and never touches bloom.blend.

  Blender -b --factory-startup -P scripts/video_test.py -- --stills 48,120 --out DIR [--res 960] [--samples 16]
  Blender -b --factory-startup -P scripts/video_test.py -- --range 1,336 --out DIR        (frames for the clip)
  add --save to write video/test_one_that_stayed.blend

New sliders on BLOOM CONTROLS:  Gather 0..1  blocks far away -> the cover picture      Lean 0..1  the nearest petal leans to the warm block
"""
import bpy, sys, os, math
import numpy as np
from mathutils import Vector, Matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp1_composition as C, bloom_scene as B

FPS = 24
T = dict(rush=4.0, petals=5.2, cover=8.4, formed=9.3, cut=9.5, lean=10.5, touch=12.9, end=14.0)      # seconds, after Astra's plan
SPAN, JIT = 1.5, 0.28                      # flight length and scatter in arrival, in units of `loose`
ONE = B.ONE; CLOSE = 0.51                  # the petal closes this share of the gap and leaves the rest open
f_ = lambda s: int(round(s*FPS)) + 1

def rush_paths(home, rng, drifters=0):
    """Bezier offsets (start, control) relative to home: one diagonal current from behind the camera, low left to high right, plus a few stray groups."""
    m = len(home); right, up, fwd = np.eye(3)[[0, 2, 1]]
    strays = np.array([[-0.95, 0.75], [0.55, -0.75], [-0.75, -0.55], [2.1, 1.7]]); g = rng.integers(0, len(strays), m); stray = rng.random(m) < 0.20
    u, w = rng.normal(size=m), rng.normal(size=m)                                  # along and across the current's ribbon
    x = np.where(stray, strays[g, 0] + 0.20*u, 0.62 + 0.62*u - 0.20*w); z = np.where(stray, strays[g, 1] + 0.20*w, 0.60 + 0.42*u + 0.24*w)
    r = np.hypot(x, z); k = np.maximum(r, 0.46)/np.maximum(r, 1e-6); x, z = x*k, z*k  # clear air round the warm block
    mid = ONE + x[:, None]*right + z[:, None]*up + rng.uniform(-0.6, 0.6, (m, 1))*fwd
    start = ONE + np.array([-4.2, -12.0, -3.0]) + (x*1.1)[:, None]*right + (z*1.1)[:, None]*up + rng.normal(size=(m, 3))*np.array([0.5, 2.0, 0.5])
    if drifters:                                                                  # a few wait far behind the block instead
        k = rng.choice(m, drifters, replace=False)
        start[k] = ONE + np.stack([rng.uniform(-3.0, 4.0, drifters), rng.uniform(2.5, 9.0, drifters), rng.uniform(-1.6, 2.2, drifters)], 1)
        mid[k] = (start[k] + home[k])/2 + rng.normal(size=(drifters, 3))*0.3
    ctrl = 2*mid - 0.5*(start + home)
    return start - home, ctrl - home

def gather_thr(t, I, lo, hi): return t.m("ADD", lo, t.m("MULTIPLY", I["Gather"], hi - lo))

def rush_group(lo, hi):
    ng, t, I, out = B.group("Rush in", [("Gather", "NodeSocketFloat")]); thr = gather_thr(t, I, lo, hi)
    late = t.m("ADD", t.named("loose"), t.m("MULTIPLY", t.named("jit"), JIT))
    p = t.m("SUBTRACT", 1.0, t.m("DIVIDE", t.m("SUBTRACT", late, thr), SPAN), clamp=True); p = t.step(0.0, 1.0, p)
    q = t.m("SUBTRACT", 1.0, p)
    off = t.vec("ADD", t.vec("SCALE", t.named("ra", "FLOAT_VECTOR"), scale=t.m("MULTIPLY", q, q)), t.vec("SCALE", t.named("rb", "FLOAT_VECTOR"), scale=t.m("MULTIPLY", 2.0, t.m("MULTIPLY", p, q))))
    sec = t.n("GeometryNodeInputSceneTime").outputs["Seconds"]; ph = t.m("MULTIPLY", t.named("jit"), 40.0); c = t.n("ShaderNodeCombineXYZ")
    for i, w in enumerate((0.45, 0.37, 0.52)): t.put(c.inputs[i], t.m("SINE", t.m("ADD", t.m("MULTIPLY", sec, w), t.m("MULTIPLY", ph, 1.0 + 0.3*i))))
    off = t.vec("ADD", off, t.vec("SCALE", c.outputs[0], scale=t.m("MULTIPLY", q, 0.22)))
    sp = t.n("GeometryNodeSetPosition"); t.put(sp.inputs["Geometry"], I["Geometry"]); t.put(sp.inputs["Offset"], off)
    cam = t.n("GeometryNodeObjectInfo", transform_space="ORIGINAL"); t.put(cam.inputs["Object"], t.n("GeometryNodeInputActiveCamera").outputs[0]); cp = cam.outputs["Location"]
    pos = t.n("GeometryNodeInputPosition").outputs[0]; ray = t.vec("SUBTRACT", tuple(ONE), cp); rel = t.vec("SUBTRACT", pos, cp)
    dot = lambda a, b: (lambda n: (t.put(n.inputs[0], a), t.put(n.inputs[1], b), n.outputs["Value"])[2])(t.n("ShaderNodeVectorMath", operation="DOT_PRODUCT"))
    s_ = t.m("DIVIDE", dot(rel, ray), dot(ray, ray)); side = t.vec("SUBTRACT", rel, t.vec("SCALE", ray, scale=s_)); dist = t.m("SQRT", dot(side, side))
    need = t.m("MULTIPLY", t.m("MULTIPLY", s_, t.m("ADD", 0.105, t.m("MULTIPLY", t.m("MULTIPLY", t.m("ABSOLUTE", t.named("jit")), t.m("ABSOLUTE", t.named("jit"))), t.m("MULTIPLY", q, 0.42)))), t.m("LESS_THAN", s_, 1.0))
    push = t.m("MAXIMUM", 0.0, t.m("SUBTRACT", need, dist)); s2 = t.n("GeometryNodeSetPosition"); t.put(s2.inputs["Geometry"], sp.outputs[0])
    t.put(s2.inputs["Offset"], t.vec("SCALE", side, scale=t.m("DIVIDE", push, t.m("MAXIMUM", dist, 0.001)))); sp = s2
    ri = t.n("GeometryNodeRotateInstances"); t.put(ri.inputs["Instances"], sp.outputs[0]); t.put(ri.inputs["Rotation"], t.vec("SCALE", t.named("tumble", "FLOAT_VECTOR"), scale=q))
    t.put(out, ri.outputs[0]); return ng

def extra_group(lo, hi):
    """Blocks that build the whole part of the flower: each one melts away once its bit of petal is there."""
    ng, t, I, out = B.group("Building blocks", [("Instance", "NodeSocketObject"), ("Gather", "NodeSocketFloat")]); thr = gather_thr(t, I, lo, hi); f = t.named("loose")
    left = t.m("SUBTRACT", 1.0, t.step(t.m("ADD", f, 0.16), t.m("ADD", f, 0.50), thr))
    oi = t.n("GeometryNodeObjectInfo"); t.put(oi.inputs["Object"], I["Instance"]); r = t.n("FunctionNodeEulerToRotation"); t.put(r.inputs[0], t.named("rot", "FLOAT_VECTOR"))
    ip = t.n("GeometryNodeInstanceOnPoints"); t.put(ip.inputs["Points"], I["Geometry"]); t.put(ip.inputs["Instance"], oi.outputs["Geometry"]); t.put(ip.inputs["Rotation"], r.outputs[0])
    t.put(ip.inputs["Selection"], t.m("GREATER_THAN", left, 0.01)); t.put(ip.inputs["Scale"], t.vec("SCALE", t.named("size", "FLOAT_VECTOR"), scale=left)); t.put(out, ip.outputs[0]); return ng

def petals_group(lo, hi):
    ng, t, I, out = B.group("Petals arrive and lean", [("Gather", "NodeSocketFloat"), ("Lean", "NodeSocketFloat")])
    sp = t.n("GeometryNodeSetPosition"); t.put(sp.inputs["Geometry"], I["Geometry"])
    # the root bends first and the tip follows a moment later
    v = t.named("petal_v"); amt = t.step(t.m("MULTIPLY", v, 0.22), t.m("ADD", 0.78, t.m("MULTIPLY", v, 0.22)), I["Lean"])
    t.put(sp.inputs["Offset"], t.vec("SCALE", t.named("lean", "FLOAT_VECTOR"), scale=amt))
    d = t.n("GeometryNodeDeleteGeometry", domain="FACE"); t.put(d.inputs[0], sp.outputs[0])
    c = t.n("FunctionNodeCompare", operation="GREATER_THAN"); t.put(c.inputs[0], t.named("loose")); t.put(c.inputs[1], t.m("SUBTRACT", gather_thr(t, I, lo, hi), 0.06)); t.put(d.inputs[1], c.outputs[0])
    t.put(out, d.outputs[0]); return ng

def attrs(me, **kw):
    for k, d in kw.items(): B.attr(me, k, np.asarray(d))

def read(me, name, dim=1):
    a = np.empty(len(me.vertices)*dim, np.float32); me.attributes[name].data.foreach_get("vector" if dim == 3 else "value", a); return a.reshape(-1, 3) if dim == 3 else a

def build():
    B.setup(); B.add_lights(); B.add_flower(); B.add_blocks(); B.add_one(); B.add_heart()
    ct = B.G["ctrl"]
    for k, v in (("Gather", 1.0), ("Lean", 0.0)): ct[k] = v; ct.id_properties_ui(k).update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0)
    bpy.data.objects["Streaks"].hide_render = True
    rng = np.random.default_rng(21); poses, F = B.G["poses"]; V = poses[B.OPEN_KEYS.index(B.OPEN)]; fl = B.G["flower"]; me = fl.data
    f = B.loose(V); lo, hi = float(f.min()) - SPAN - JIT, float(f.max()) + JIT + 0.55; B.G["range"] = (lo, hi, float(f.min()))
    # 1. the cover's own blocks fly in to their cover places
    bo = B.G["blocks"]; bm = bo.data; m = len(bm.vertices); h = np.empty(m*3, np.float32); bm.shape_keys.key_blocks[B.OPEN_KEYS.index(B.OPEN)].points.foreach_get("co", h); h = h.reshape(-1, 3)
    amt = np.clip((read(bm, "loose") - B.threshold_py(B.BREAK))/0.75, 0, 1)**1.6; home = h + read(bm, "drift", 3)*amt[:, None]
    ra, rb = rush_paths(home, rng); attrs(bm, ra=ra, rb=rb, jit=rng.uniform(-1, 1, m), tumble=rng.normal(size=(m, 3))*2.2)
    B.use_group(bo, rush_group(lo, hi))
    # 2. extra blocks build the rest of the petals
    T3 = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]); T3 = T3[B.loose(V[T3].mean(1)) < 0.05]; a, b, c = (V[T3[:, i]] for i in range(3))
    cr = np.cross(b-a, c-a); ar = np.linalg.norm(cr, axis=1); i = rng.choice(len(T3), 60000, p=ar/ar.sum()); r1, r2 = np.sqrt(rng.random(len(i))), rng.random(len(i)); W = np.stack([1-r1, r1*(1-r2), r1*r2], 1)
    p = (V[T3[i]]*W[:, :, None]).sum(1); sz = rng.uniform(0.040, 0.070, len(p)); k = C.poisson(p, sz*1.35); i, p, sz = i[k], p[k], sz[k]; m = len(p)
    n = cr[i]/(ar[i][:, None] + 1e-12); g = bpy.data.meshes.new("Building blocks"); g.from_pydata(p.tolist(), [], []); ra, rb = rush_paths(p, rng, 150); ff = B.loose(p)
    attrs(g, loose=ff, ra=ra, rb=rb, jit=rng.uniform(-1, 1, m), tumble=rng.normal(size=(m, 3))*2.2, rot=np.array([B.frame(x) for x in n]), size=np.stack([sz, sz, sz*0.6], 1), tint=np.clip(0.42 + 0.30*rng.normal(size=m), 0.05, 1))
    eo = bpy.data.objects.new("Building blocks", g); B.G["cols"]["Loose blocks"].objects.link(eo); B.use_group(eo, extra_group(lo, hi), Instance=bpy.data.objects["Block"]); B.use_group(eo, bpy.data.node_groups["Rush in"])
    # 3. the petal that leans
    lean, tip = lean_field(V, read(me, "petal_id"), read(me, "petal_v")); attrs(me, lean=lean); B.use_group(fl, petals_group(lo, hi))
    print("[test] blocks", len(h), "+", m, "| lean tip", np.round(tip, 2)); B.G["tip"] = tip

def lean_field(V, pid, v):
    """Bend the petal whose rim is nearest the warm block from deep inside; the tip softens downward and turns slightly aside."""
    best = min(np.unique(pid), key=lambda q: np.linalg.norm(V[(pid == q) & (v > 0.75)] - ONE, axis=1).min()); s = pid == best; P = V[s]; vv = v[s]
    root = P[vv < 0.03].mean(0); rim = np.nonzero(vv > 0.75)[0]; j = rim[np.linalg.norm(P[rim] - ONE, axis=1).argmin()]; near = P[j]; gap = np.linalg.norm(near - ONE) - ONE_R
    ax = np.cross(near - root, ONE - root); ax /= np.linalg.norm(ax); w = vv**CURL; long = (near - root)/np.linalg.norm(near - root)
    def bend(th):
        k = min(1.0, th/0.12)*vv**1.5; c = (ROLL*k)[:, None]; r = P - root; r = r*np.cos(c) + np.cross(long, r)*np.sin(c) + long*(r @ long)[:, None]*(1 - np.cos(c))      # roll: the soft face turns to the block
        r = r + (SOFT*k*C.smoothstep(0.72, 1.0, vv))[:, None]*(tipmean - r)      # the pointed fold at the tip eases out
        a = (th*w)[:, None]; return root + r*np.cos(a) + np.cross(ax, r)*np.sin(a) + ax*(r @ ax)[:, None]*(1 - np.cos(a)) + ax*(0.10*th*C.smoothstep(0.4, 1.0, vv))[:, None]
    tipmean = P[(vv > 0.62) & (vv < 0.80)].mean(0) - root
    th = 0.0
    while th < 1.0 and np.linalg.norm(bend(th + 0.01) - ONE, axis=1).min() - ONE_R > gap*(1 - CLOSE): th += 0.01
    q = bend(th); d = np.zeros_like(V); d[s] = q - P; e = np.linalg.norm(q - ONE, axis=1).argmin()
    print(f"[test] petal {best:.0f}: gap {gap:.2f} -> {np.linalg.norm(q[e]-ONE)-ONE_R:.2f}, lean {math.degrees(th):.0f} deg, rim from {np.round(near,2)} to {np.round(q[e],2)}"); B.G["rim0"] = near; return d, q[e]
ONE_R = 0.135*0.5*1.35

# ------------------------------------------------------------------ time
def key(prop, *pts):
    ct = B.G["ctrl"]
    for s, v in pts: ct[prop] = float(v); ct.keyframe_insert(f'["{prop}"]', frame=f_(s))

def curves(id_, kind="BEZIER", handles="AUTO_CLAMPED"):
    for fc in id_.animation_data.action.fcurves:
        for k in fc.keyframe_points: k.interpolation = kind; k.handle_left_type = k.handle_right_type = handles

def camera(name, pts, fstop):
    """pts: (second, position, look-at, lens, focus distance or None = the warm block)"""
    cd = bpy.data.cameras.new(name); cam = bpy.data.objects.new(name, cd); bpy.context.scene.collection.objects.link(cam); cd.dof.use_dof = True; cd.dof.aperture_fstop = fstop; cam.rotation_mode = "QUATERNION"; prev = None
    for s, pos, look, lens, foc in pts:
        pos, look = Vector(pos), Vector(look); cam.location = pos; q = (look - pos).to_track_quat("-Z", "Y")
        if prev and q.dot(prev) < 0: q.negate()
        prev = q; cam.rotation_quaternion = q; cd.lens = lens; cd.dof.focus_distance = foc or (Vector(ONE) - pos).length
        for path in ("location", "rotation_quaternion"): cam.keyframe_insert(path, frame=f_(s))
        cd.keyframe_insert("lens", frame=f_(s)); cd.keyframe_insert("dof.focus_distance", frame=f_(s))
    curves(cam); curves(cd); return cam

def direct():
    sc = bpy.context.scene; sc.render.fps = FPS; sc.frame_start, sc.frame_end = 1, f_(T["end"]) - 1; o = Vector(ONE); lo, hi, fl = B.G["range"]; g = lambda thr: (thr - lo)/(hi - lo)
    key("Gather", (0, 0), (T["rush"], g(fl - 1.35)), (T["petals"], g(fl)), (T["cover"] - 0.4, g(0.20)), (T["formed"], 1), (T["cut"], 1))
    key("Break-up", (0, B.BREAK), (T["cut"] - 1/FPS, B.BREAK), (T["cut"], 0.2)); key("Lean", (0, 0), (T["lean"], 0), (T["touch"], 1), (T["end"], 1)); key("Grain", (0, 0.6)); curves(B.G["ctrl"])
    for fc in B.G["ctrl"].animation_data.action.fcurves:
        if "Break" in fc.data_path: [setattr(k, "interpolation", "CONSTANT") for k in fc.keyframe_points]
    # shots 1 and 2 are one take on one lens; the last position is exactly the cover's
    cover = Vector(B.CAM_TARGET) + Vector((0, -1, 0.03)).normalized()*B.CAM_DIST; near = o + Vector((0.10, -1.02, 0.24)); a_look = o + Vector((0.13, 0, 0.045))
    a = camera("Shot 1-2", [(0, near, a_look, 33.75, None), (T["rush"], near, a_look, 33.75, None), (T["cover"], cover, B.CAM_TARGET, 33.75, 10.0), (T["cut"], cover, B.CAM_TARGET, 33.75, 10.0)], 0.30)
    tip, rim = Vector(B.G["tip"]), Vector(B.G["rim0"]); view = Vector(SHOT3).normalized(); up = view.to_track_quat("-Z", "Y") @ Vector((0, 1, 0)); mid = o*0.40 + rim*0.60 - up*0.24
    b = camera("Shot 3", [(T["cut"], mid - view*7.6, mid, 90, None)], 1.0)
    for nm, fr, c in (("Shot 1-2", 1, a), ("Shot 3", f_(T["cut"]), b)): mk = sc.timeline_markers.new(nm, frame=fr); mk.camera = c
    sc.camera = a
    def light(n, *pts):
        l = bpy.data.lights[n]
        for s, e in pts: l.energy = e; l.keyframe_insert("energy", frame=f_(s))
        curves(l)
    for n, *_, p, c in B.LIGHTS: light(n, (0, p*0.01), (1.5, p*0.02), (3.0, p*0.25), (T["rush"], p*0.35), (T["petals"] + 1, p), (T["end"], p))
    light("Warm heart", (0, 0), (T["petals"], 0), (T["cover"], 9)); C.area("Petal soft", tuple(mid - view*3.0 + Vector((-1.2, 0, 1.6))), tuple(rim), 1.8, 60, B.G["cols"]["Lights"]); bpy.data.lights["Petal soft"].color = B.lin("#E4DCFF")[:3]
    light("Petal soft", (0, 0), (T["cut"] - 1/FPS, 0), (T["cut"], 60)); [setattr(k, "interpolation", "CONSTANT") for fc in bpy.data.lights["Petal soft"].animation_data.action.fcurves for k in fc.keyframe_points]
    # one block comes close first, a hint of what follows
    h = bpy.data.objects.new("Herald", bpy.data.objects["Block"].data); B.G["cols"]["Loose blocks"].objects.link(h); h.scale = (0.055, 0.055, 0.034)
    for s, p in ((1.6, (-1.3, 0.9, -0.10)), (3.4, (0.02, 0.42, 0.33)), (4.6, (1.2, 1.3, 1.0)), (5.6, (2.0, 1.6, 1.6))): h.location = o + Vector(p); h.rotation_euler = (s*0.7, s*0.9, s*0.4); h.keyframe_insert("location", frame=f_(s)); h.keyframe_insert("rotation_euler", frame=f_(s))
    for s, v in ((0, True), (1.6, False), (5.6, True)): h.hide_render = v; h.keyframe_insert("hide_render", frame=f_(s))

CURL, ROLL, SOFT = 1.1, -0.45, 0.25           # shape of the lean
SHOT3 = (1.7, -0.8, -1.5)                  # viewing direction of shot 3

def look(res, samples):
    sc = bpy.context.scene; B.add_finish(); sc.render.resolution_x, sc.render.resolution_y = res, round(res*9/16); sc.cycles.samples = samples; sc.render.compositor_device = "GPU"
    sc.cycles.max_bounces = 4; sc.cycles.transmission_bounces = 3; sc.render.use_persistent_data = True; sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.05

if __name__ == "__main__" and "--" in sys.argv:
    import time
    av = sys.argv[sys.argv.index("--")+1:]; get = lambda f, d: av[av.index(f)+1] if f in av else d
    build(); direct(); look(int(get("--res", 960)), int(get("--samples", 16))); sc = bpy.context.scene; out = get("--out", os.path.join(C.ROOT, "video/frames")); os.makedirs(out, exist_ok=True)
    if "--save" in av: bpy.ops.wm.save_as_mainfile(filepath=os.path.join(C.ROOT, "video/test_one_that_stayed.blend"))
    fr = [int(x) for x in get("--stills", "").split(",") if x]
    if "--range" in av: a, b = map(int, get("--range", "").split(",")); fr = [x for x in range(a, b+1) if not os.path.exists(f"{out}/f{x:04d}.png")]
    for x in fr:
        t0 = time.time(); sc.frame_set(x); cam = [m.camera for m in sc.timeline_markers if m.frame <= x][-1]; sc.camera = cam
        sc.render.filepath = f"{out}/f{x:04d}.png"; bpy.ops.render.render(write_still=True); print(f"[test] frame {x} {time.time()-t0:.1f}s", flush=True)
