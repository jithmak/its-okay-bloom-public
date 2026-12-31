"""Bloom: the cover scene (Blender 4.4). Builds everything from zero.

  Blender -b --factory-startup -P scripts/bloom_scene.py -- --render cp3_flower_colour [--samples 96] [--res 800] [--save]

Sliders live on the empty "BLOOM CONTROLS" (Object properties > Custom Properties):
  Openness 0..1   bud to full flower      Break-up 0..1   whole flower to coming apart
  Block size      multiplier                Glow 0..2      soft bloom on the bright petals
  Grain 0..2      film grain                Colour split 0..2   rainbow edge on the flower only
All are driven properties, so they can be keyframed for the video.
"""
import bpy, sys, os, math
import numpy as np
from mathutils import Vector, Matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp1_composition as C

SIZE, SEED = 1.27, int(os.environ.get("BLOOM_SEED", 3))
OPEN, BREAK = 0.70, 0.82                                   # cover pose
OPEN_KEYS = (0.0, 0.18, 0.36, 0.54, 0.70, 0.85, 1.0)       # openness is stored at these poses
NU, NV = 121, 100
AXIS = Vector((0.30, -0.80, 0.50)).normalized()
BASE = np.array(-AXIS*0.75*SIZE)
LOOSE_DIR = np.array([-0.80, 0.0, -0.60])
ONE = np.array((-1.62, -1.0, -1.02))
TINT = os.environ.get("BLOOM_TINT", "soft")                 # "soft" = lilac, blush and aqua (chosen), "white" = the plain flower
CAM_TARGET, CAM_DIST, LENS = (-0.12, 0, -0.16), 10.4, 60
G = {}

def lin(h):
    c = [int(h[i:i+2], 16)/255 for i in (1, 3, 5)]
    return tuple(x/12.92 if x <= 0.04045 else ((x+0.055)/1.055)**2.4 for x in c) + (1.0,)
BLACK, BLUE, WHITE, PEACH = lin("#05060A"), lin("#16307A"), lin("#DCE6F5"), lin("#FFB48A")

# ------------------------------------------------------------------ petals
def petal(L, W, p0, p1, flare, cup, ruffle, rng):
    ph = rng.uniform(0, 6.28, 14); curl = rng.uniform(-0.03, 0.06)
    u = np.sin(np.linspace(-1, 1, NU)*math.pi/2*0.94)/math.sin(math.pi/2*0.94)     # denser near the rim
    v = 1 - (1 - np.linspace(0, 1, NV))**1.7
    U, V = np.meshgrid(u, v, indexing="ij"); S = np.tanh(5*U)
    vv = np.linspace(0, 1, 200); dv = vv[1]
    phi = p0 + (p1-p0)*vv**1.15 + flare*vv**5
    cr = np.concatenate([[0], np.cumsum(np.sin(phi[:-1])*dv)]); cz = np.concatenate([[0], np.cumsum(np.cos(phi[:-1])*dv)])
    R, H, P = np.interp(V, vv, cr), np.interp(V, vv, cz), np.interp(V, vv, phi)
    side = 1 + 0.05*np.sin(8*V + ph[1] + 2*S) + 0.018*np.sin(19*V + ph[2] + S) + 0.005*np.sin(47*V + ph[6] + 2*S)
    wid = W*(0.10 + 0.90*np.sin(V**0.9*math.pi*0.62))*np.sqrt(np.clip(1 - V**7, 0, 1))*side
    a = U*cup; sc = max(math.sin(min(cup, 1.5)), 0.2)
    lat, dep = wid*np.sin(a)/sc, wid*(1-np.cos(a))/sc
    q = lat/W
    rim = np.maximum(np.abs(U)**3*C.smoothstep(0.15, 0.7, V), C.smoothstep(0.62, 1.0, V))
    edge = np.maximum(np.abs(U)**9*C.smoothstep(0.2, 0.6, V), C.smoothstep(0.86, 1.0, V))
    r = ruffle*(0.12*V + rim)*(np.sin(4.6*q + 5*V + ph[3]) + 0.8*np.sin(8.5*q - 7*V + ph[4]) + 0.35*np.sin(17*q + 9*V + ph[5]))
    r += ruffle*0.20*edge*(np.sin(17*q + 15*V*S + ph[8]) + 0.45*np.sin(33*q - 25*V*S + ph[9]))      # fine frill
    r += curl*edge                                                                                  # rolled lip
    r += 0.0022*np.sin(44*U + 1.5*np.sin(4*V) + ph[10])*C.smoothstep(0.05, 0.4, V)*(1 - V**6)       # soft folds
    off = r - dep
    x, z = L*R + off*np.cos(P), L*H - off*np.sin(P)
    i = np.arange(NU-1)[:, None]*NV + np.arange(NV-1)[None, :]
    F = np.stack([i, i+NV, i+NV+1, i+1], -1).reshape(-1, 4)
    return np.stack([x, lat, z], -1).reshape(-1, 3), F, dict(petal_u=(U*0.5+0.5).ravel(), petal_v=V.ravel(), rim=edge.ravel())

def flower(o):
    """All petals at openness o. Vertex order never changes with o."""
    rng = np.random.default_rng(SEED); rad = math.radians; k1, k2 = min(1, o/0.6), min(1, o/0.7)
    #          n  length width  start    lean closed->open  tip          cup   ruffle
    layers = [(4, 0.86, 0.44, rad(2),  rad(3 + 13*o),   rad(-26)*o, 1.40, 0.010),
              (5, 1.18, 0.60, rad(4),  rad(7 + 32*o),   rad(-4)*o,  0.98, 0.014),
              (5, 1.62, 0.82, rad(6),  rad(10 + 56*o),  rad(6)*o,   0.95, 0.070),
              (6, 2.05, 0.98, rad(8),  rad(12 + 82*o),  rad(12)*o,  0.80, 0.085),
              (6, 2.28, 1.02, rad(10), rad(14 + 104*o), rad(10)*o,  0.70, 0.100)]
    V, F, A, n, pid = [], [], [], 0, 0
    for li, (c, L, W, p0, p1, fl, cup, ruf) in enumerate(layers):
        W, cup, ruf = W*(0.62 + 0.38*k1), cup + 0.5*(1-k2), ruf*(0.4 + 0.6*k1)
        for k in range(c):
            p, f, at = petal(L*rng.uniform(0.93, 1.08), W*rng.uniform(0.92, 1.10), p0, p1*rng.uniform(0.93, 1.07), fl, cup, ruf, rng)
            a = 2*math.pi*(k + 0.5*(li % 2) + rng.uniform(-0.12, 0.12))/c; c_, s_ = math.cos(a), math.sin(a)
            V.append(p @ np.array([[c_, s_, 0], [-s_, c_, 0], [0, 0, 1]])); F.append(f+n); n += len(p)
            at["petal_id"] = np.full(len(p), pid + 0.37); at["layer"] = np.full(len(p), li/4); pid += 1; A.append(at)
    M = np.array(Vector((0, 0, 1)).rotation_difference(AXIS).to_matrix())
    return np.concatenate(V)*SIZE @ M.T + BASE, np.concatenate(F), {k: np.concatenate([a[k] for a in A]) for k in A[0]}

def loose(p):
    """Where the flower comes apart first: high = early. Unclamped."""
    s = p @ (LOOSE_DIR/np.linalg.norm(LOOSE_DIR))
    return (s + 0.30*C.noise3(p, 4, 2.2) + 0.12*C.noise3(p, 9, 6) - 0.05)/1.70

def tint_field(p, A):
    """0 blush, 0.45 lilac, 1 aqua. Heart to rim, bent by broad slow noise; petals differ only a little."""
    ax = np.array(AXIS); d = p - BASE; r = np.linalg.norm(d - np.outer(d @ ax, ax), axis=1)/(2.0*SIZE)
    side = (p @ np.array([0.75, 0.0, -0.55]))/(2.0*SIZE)
    own = (A["petal_id"]*0.618) % 1.0 - 0.5
    return np.clip(0.02 + 0.66*r + 0.62*side + 0.18*C.noise3(p, 17, 0.9) + 0.10*own, 0, 1)

def attr(me, name, d):
    vec = d.ndim == 2
    a = me.attributes.new(name, "FLOAT_VECTOR" if vec else "FLOAT", "POINT")
    a.data.foreach_set("vector" if vec else "value", d.astype(np.float32).ravel())

def open_keys(ob, poses):
    """Absolute shape keys, so one number (eval_time) plays the opening."""
    for i, V in enumerate(poses):
        kb = ob.shape_key_add(name=f"Open {OPEN_KEYS[i]:.2f}", from_mix=False); kb.interpolation = "KEY_CARDINAL"
        kb.points.foreach_set("co", V.astype(np.float32).ravel())
    sk = ob.data.shape_keys; sk.use_relative = False
    fr = [k.frame for k in sk.key_blocks]
    # openness -> eval_time is piecewise linear between the stored poses
    d = sk.driver_add("eval_time"); drive(d, "Openness", "o")
    m = d.modifiers[0] if d.modifiers else None
    if m: d.modifiers.remove(m)
    for o, f in zip(OPEN_KEYS, fr):
        kp = d.keyframe_points.insert(o, f); kp.interpolation = "LINEAR"

def drive(fc, prop, var):
    dr = fc.driver; dr.type = "SCRIPTED"; dr.expression = var
    v = dr.variables.new(); v.name = var; v.type = "SINGLE_PROP"
    v.targets[0].id = G["ctrl"]; v.targets[0].data_path = f'["{prop}"]'

# ------------------------------------------------------------------ node helpers
class Tree:
    """Tiny wrapper so node maths reads like maths."""
    def __init__(s, nt, math_type): s.nt, s.mt = nt, math_type
    def n(s, t, **kw):
        nd = s.nt.nodes.new(t)
        for k, v in kw.items(): setattr(nd, k, v)
        return nd
    def put(s, sock, v):
        if isinstance(v, bpy.types.NodeSocket): s.nt.links.new(v, sock)
        else: sock.default_value = v
    def m(s, op, *a, clamp=False):
        nd = s.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate(a): s.put(nd.inputs[i], v)
        return nd.outputs[0]
    def step(s, lo, hi, x):                       # smoothstep
        nd = s.n("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        for k, v in (("Value", x), ("From Min", lo), ("From Max", hi)): s.put(nd.inputs[k], v)
        return nd.outputs[0]
    def vec(s, op, a, b=None, scale=None):
        nd = s.n("ShaderNodeVectorMath", operation=op); s.put(nd.inputs[0], a)
        if b is not None: s.put(nd.inputs[1], b)
        if scale is not None: s.put(nd.inputs["Scale"], scale)
        return nd.outputs[0]
    def named(s, name, t="FLOAT"):
        nd = s.n("GeometryNodeInputNamedAttribute", data_type=t); nd.inputs["Name"].default_value = name; return nd.outputs["Attribute"]
    def mix(s, f, a, b):
        nd = s.n("ShaderNodeMix", data_type="RGBA"); s.put(nd.inputs[0], f); s.put(nd.inputs[6], a); s.put(nd.inputs[7], b); return nd.outputs[2]

def group(name, sockets):
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for n, t in sockets: ng.interface.new_socket(n, in_out="INPUT", socket_type=t)
    t = Tree(ng, "geo"); gi = t.n("NodeGroupInput"); go = t.n("NodeGroupOutput")
    return ng, t, gi.outputs, go.inputs[0]

def threshold(t, b): return t.m("SUBTRACT", 1.70, t.m("MULTIPLY", b, 1.87))      # Break-up 0.70 -> 0.39
def threshold_py(b): return 1.70 - 1.87*b

def petal_group():
    ng, t, I, out = group("Petals come apart", [("Break-up", "NodeSocketFloat")])
    d = t.n("GeometryNodeDeleteGeometry", domain="FACE")
    t.put(d.inputs[0], I["Geometry"]); t.put(d.inputs[1], t.n("FunctionNodeCompare", operation="GREATER_THAN").outputs[0])
    cmp = d.inputs[1].links[0].from_node; t.put(cmp.inputs[0], t.named("loose")); t.put(cmp.inputs[1], threshold(t, I["Break-up"]))
    t.put(out, d.outputs[0]); return ng

def block_group():
    ng, t, I, out = group("Drifting blocks", [("Instance", "NodeSocketObject"), ("Break-up", "NodeSocketFloat"), ("Block size", "NodeSocketFloat")])
    thr = threshold(t, I["Break-up"]); f = t.named("loose")
    amt = t.m("POWER", t.m("DIVIDE", t.m("SUBTRACT", f, thr), 0.75, clamp=True), 1.6)
    show = t.step(t.m("SUBTRACT", thr, 0.34), t.m("SUBTRACT", thr, 0.12), t.m("ADD", f, t.m("MULTIPLY", t.named("rand"), 0.12)))
    thin = t.m("MULTIPLY", t.step(thr, t.m("ADD", thr, 0.65), f), 0.60)
    alive = t.m("MULTIPLY", t.m("GREATER_THAN", show, 0.02), t.m("GREATER_THAN", t.named("rand"), thin))
    sp = t.n("GeometryNodeSetPosition"); t.put(sp.inputs["Geometry"], I["Geometry"])
    t.put(sp.inputs["Offset"], t.vec("SCALE", t.named("drift", "FLOAT_VECTOR"), scale=amt))
    oi = t.n("GeometryNodeObjectInfo"); t.put(oi.inputs["Object"], I["Instance"])
    r1, r2 = t.n("FunctionNodeEulerToRotation"), t.n("FunctionNodeEulerToRotation")
    t.put(r1.inputs[0], t.named("rot", "FLOAT_VECTOR")); t.put(r2.inputs[0], t.vec("SCALE", t.named("spin", "FLOAT_VECTOR"), scale=amt))
    rr = t.n("FunctionNodeRotateRotation"); t.put(rr.inputs[0], r1.outputs[0]); t.put(rr.inputs[1], r2.outputs[0])
    ip = t.n("GeometryNodeInstanceOnPoints"); t.put(ip.inputs["Points"], sp.outputs[0]); t.put(ip.inputs["Selection"], alive)
    t.put(ip.inputs["Instance"], oi.outputs["Geometry"]); t.put(ip.inputs["Rotation"], rr.outputs[0])
    t.put(ip.inputs["Scale"], t.vec("SCALE", t.named("size", "FLOAT_VECTOR"), scale=t.m("MULTIPLY", show, I["Block size"])))
    t.put(out, ip.outputs[0]); return ng

def use_group(ob, ng, **vals):
    md = ob.modifiers.new(ng.name, "NODES"); md.node_group = ng
    for it in ng.interface.items_tree:
        if it.in_out != "INPUT" or it.name == "Geometry": continue
        if it.name in vals: md[it.identifier] = vals[it.name]
        else:
            md[it.identifier] = 1.0
            fc = ob.driver_add(f'modifiers["{md.name}"]["{it.identifier}"]'); drive(fc, it.name, "x")

# ------------------------------------------------------------------ materials
def material(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; m.node_tree.nodes.clear()
    t = Tree(m.node_tree, "sh"); o = t.n("ShaderNodeOutputMaterial"); return m, t, o.inputs[0]

def shader_attr(t, name, kind="GEOMETRY"):
    return t.n("ShaderNodeAttribute", attribute_type=kind, attribute_name=name).outputs["Fac"]

def petal_material():
    m, t, out = material("Petal")
    u, v, pid, rim, layer = (shader_attr(t, n) for n in ("petal_u", "petal_v", "petal_id", "rim", "layer"))
    def noise(sx, sy, scale=1.0, detail=2.0):
        c = t.n("ShaderNodeCombineXYZ"); t.put(c.inputs[0], t.m("MULTIPLY", u, sx)); t.put(c.inputs[1], t.m("MULTIPLY", v, sy)); t.put(c.inputs[2], t.m("MULTIPLY", pid, 7.3))
        n = t.n("ShaderNodeTexNoise"); t.put(n.inputs["Vector"], c.outputs[0]); n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = detail
        return n.outputs["Fac"]
    # veins run base to rim and fork: a wide set, then a finer set that starts higher up
    w = t.m("ADD", u, t.m("MULTIPLY", t.m("SUBTRACT", noise(3.0, 2.2), 0.5), 0.07))
    line = lambda freq, sharp: t.m("POWER", t.m("ABSOLUTE", t.m("COSINE", t.m("MULTIPLY", w, math.pi*freq))), sharp)
    fine = t.m("MULTIPLY", line(47, 30.0), t.m("MULTIPLY", t.step(0.15, 0.65, v), 0.45))
    vein = t.m("MULTIPLY", t.m("MAXIMUM", line(13, 90.0), fine), t.m("SUBTRACT", 1.0, t.m("MULTIPLY", rim, 0.8)), clamp=True)
    fibre = noise(95, 4.5, detail=3.0)
    # colour: blue in the throat, cold white at the rim, a breath of peach at the very heart
    ramp = t.n("ShaderNodeValToRGB"); e = ramp.color_ramp.elements; e[0].position, e[0].color = 0.10, lin("#1E3C98"); e[1].position, e[1].color = 0.86, lin("#F6F9FF")
    k = e.new(0.46); k.color = lin("#A6BBEA"); t.put(ramp.inputs[0], t.m("ADD", v, t.m("MULTIPLY", t.m("SUBTRACT", fibre, 0.5), 0.10)))
    heart = t.m("MULTIPLY", t.m("SUBTRACT", 1.0, t.step(0.0, 0.42, layer)), t.m("SUBTRACT", 1.0, t.step(0.35, 0.95, v)))
    col = t.mix(t.m("MULTIPLY", heart, 0.85), ramp.outputs[0], PEACH)
    if TINT == "soft":
        tr_ = t.n("ShaderNodeValToRGB"); tr_.color_ramp.interpolation = "EASE"; q = tr_.color_ramp.elements
        q[0].position, q[0].color = 0.05, lin("#FFBFC6"); q[1].position, q[1].color = 0.92, lin("#A6E3EE")
        for x, h in ((0.34, "#DDB6EE"), (0.58, "#BBAAF6")): q.new(x).color = lin(h)
        t.put(tr_.inputs[0], shader_attr(t, "tint"))
        soft = t.m("MULTIPLY", t.step(0.10, 0.65, v), t.m("SUBTRACT", 0.80, t.m("MULTIPLY", rim, 0.35)))      # rims stay closer to white
        col = t.mix(soft, col, tr_.outputs[0])
    col = t.mix(t.m("MULTIPLY", vein, 0.34), col, lin("#6E88CC"))
    h = t.m("ADD", t.m("MULTIPLY", vein, 1.0), t.m("MULTIPLY", fibre, 0.45))
    bp = t.n("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.30; bp.inputs["Distance"].default_value = 0.012; t.put(bp.inputs["Height"], h)
    pb = t.n("ShaderNodeBsdfPrincipled"); t.put(pb.inputs["Base Color"], col); pb.inputs["Roughness"].default_value = 0.42
    pb.inputs["Specular IOR Level"].default_value = 0.35; pb.inputs["Sheen Weight"].default_value = 0.25; t.put(pb.inputs["Normal"], bp.outputs[0])
    pb.inputs["Emission Color"].default_value = lin("#E6EEFF"); t.put(pb.inputs["Emission Strength"], t.m("MULTIPLY", t.m("POWER", rim, 2.0), 0.30))
    tr = t.n("ShaderNodeBsdfTranslucent"); t.put(tr.inputs[0], col); t.put(tr.inputs[1], bp.outputs[0])
    mx = t.n("ShaderNodeMixShader"); t.put(mx.inputs[0], t.m("SUBTRACT", 0.40, t.m("MULTIPLY", vein, 0.22))); t.put(mx.inputs[1], pb.outputs[0]); t.put(mx.inputs[2], tr.outputs[0])
    t.put(out, mx.outputs[0]); return m

def block_material():
    m, t, out = material("Block"); tint = shader_attr(t, "tint", "INSTANCER")
    ramp = t.n("ShaderNodeValToRGB"); e = ramp.color_ramp.elements; e[0].position, e[0].color = 0.0, lin("#E2DDF8" if TINT == "soft" else "#E4ECFA"); e[1].position, e[1].color = 1.0, lin("#1A3890")
    k = e.new(0.42); k.color = lin("#7D9BE0"); t.put(ramp.inputs[0], tint)
    pb = t.n("ShaderNodeBsdfPrincipled"); t.put(pb.inputs["Base Color"], ramp.outputs[0]); pb.inputs["Roughness"].default_value = 0.38
    t.put(pb.inputs["Emission Color"], ramp.outputs[0]); t.put(pb.inputs["Emission Strength"], t.m("MULTIPLY", tint, 0.07))
    t.put(out, pb.outputs[0]); return m

def glow(name, col, strength):
    m, t, out = material(name); e = t.n("ShaderNodeEmission"); e.inputs[0].default_value = col; e.inputs[1].default_value = strength
    t.put(out, e.outputs[0]); return m

# ------------------------------------------------------------------ build steps
def setup():
    G.clear()
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.lights, bpy.data.cameras,
                 bpy.data.node_groups, bpy.data.collections, bpy.data.worlds):
        for d in list(coll): coll.remove(d)
    sc = bpy.context.scene; G["cols"] = {}
    if sc.node_tree: sc.node_tree.nodes.clear()
    sc.use_nodes = False                                      # start with no leftover finishing effects
    for c in ("Controls", "Flower", "Loose blocks", "Lights", "Helpers"):
        G["cols"][c] = bpy.data.collections.new(c); sc.collection.children.link(G["cols"][c])
    ct = G["ctrl"] = bpy.data.objects.new("BLOOM CONTROLS", None); ct.empty_display_size = 0.3; ct.location = (2.6, 0, -1.9); G["cols"]["Controls"].objects.link(ct)
    for k, v, hi, tip in (("Openness", OPEN, 1.0, "0 = bud, 1 = fully open"), ("Break-up", BREAK, 1.0, "0 = whole flower, 1 = coming apart"), ("Block size", 1.0, 2.0, "1 = cover size"),
                         ("Glow", 1.0, 2.0, "Soft bloom on bright petals. 1 = cover"), ("Grain", 1.0, 2.0, "Film grain. 1 = cover"), ("Colour split", 1.0, 2.0, "Rainbow edge on the flower. 1 = cover")):
        ct[k] = v; ct.id_properties_ui(k).update(min=0.0, max=hi, soft_min=0.0, soft_max=hi, description=tip)
    cd = bpy.data.cameras.new("Camera"); cam = bpy.data.objects.new("Camera", cd); sc.collection.objects.link(cam); sc.camera = cam
    d = Vector((0, -1, 0.03)).normalized(); cam.location = Vector(CAM_TARGET) + d*CAM_DIST
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler(); cd.lens = LENS
    r = sc.render; r.resolution_x = r.resolution_y = 800
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - High Contrast"; sc.view_settings.exposure = 0.25
    w = bpy.data.worlds.new("World"); sc.world = w; w.use_nodes = True; t = Tree(w.node_tree, "sh")
    tc, mp, gr, rp = (t.n(x) for x in ("ShaderNodeTexCoord", "ShaderNodeMapping", "ShaderNodeTexGradient", "ShaderNodeValToRGB"))
    gr.gradient_type = "SPHERICAL"; mp.inputs["Location"].default_value = (-0.78, -0.85, 0); mp.inputs["Scale"].default_value = (1.5, 1.5, 0)
    rp.color_ramp.elements[0].color = tuple(x*0.55 for x in BLACK[:3])+(1,); rp.color_ramp.elements[1].color = tuple(x*0.17 for x in BLUE[:3])+(1,)
    rp.color_ramp.interpolation = "EASE"
    t.put(mp.inputs[0], tc.outputs["Window"]); t.put(gr.inputs[0], mp.outputs[0]); t.put(rp.inputs[0], gr.outputs[0]); t.put(w.node_tree.nodes["Background"].inputs[0], rp.outputs[0])

def add_flower():
    poses = [flower(o) for o in OPEN_KEYS]; V, F, A = poses[OPEN_KEYS.index(OPEN)]
    me = bpy.data.meshes.new("Flower"); me.from_pydata(poses[0][0].tolist(), [], F.tolist()); me.update()
    me.polygons.foreach_set("use_smooth", [True]*len(me.polygons)); me.materials.append(petal_material())
    A["loose"] = loose(V); A["tint"] = tint_field(V, A)
    for k, d in A.items(): attr(me, k, d)
    ob = G["flower"] = bpy.data.objects.new("Flower", me); G["cols"]["Flower"].objects.link(ob)
    open_keys(ob, [p[0] for p in poses]); use_group(ob, petal_group()); G["poses"] = ([p[0] for p in poses], F)

def off_one(q):
    """Distance from the warm block as the camera sees it."""
    cam = np.array(bpy.context.scene.camera.location); pr = lambda x: (x-cam)[..., [0, 2]]/(x-cam)[..., [1]]*(ONE-cam)[1]
    return np.linalg.norm(pr(q) - pr(ONE), axis=-1)

def add_blocks():
    rng = np.random.default_rng(7); poses, F = G["poses"]; V = poses[OPEN_KEYS.index(OPEN)]
    T = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]); T = T[loose(V[T].mean(1)) > -0.55]
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; cr = np.cross(b-a, c-a); ar = np.linalg.norm(cr, axis=1)
    i = rng.choice(len(T), 190000, p=ar/ar.sum()); r1, r2 = np.sqrt(rng.random(len(i))), rng.random(len(i))
    W = np.stack([1-r1, r1*(1-r2), r1*r2], 1)
    on = lambda P, i, W: (P[T[i]]*W[:, :, None]).sum(1)
    p = on(V, i, W); f = loose(p); sz = 0.029 + 0.045*np.clip(f, 0, 1)
    k = C.poisson(p, sz*1.10); i, W, p, f, sz = i[k], W[k], p[k], f[k], sz[k]
    n = cr[i]/(ar[i][:, None] + 1e-12); m = len(p); far = rng.random(m)**2.6; big = np.clip(f, 0, 1)
    # drift: where a block ends up when it is fully loose; some trail toward the one warm block
    d = (LOOSE_DIR*0.80 + n*0.25 + rng.normal(size=(m, 3))*0.30)*(0.05 + 1.35*far)[:, None]
    pull = (rng.random(m) < 0.60*big)*rng.random(m)**0.8
    d += (ONE + rng.normal(size=(m, 3))*0.36 - p - d)*pull[:, None]
    amt = np.clip((f - threshold_py(BREAK))/0.75, 0, 1)**1.6
    tr = rng.permutation(np.argsort(-amt)[:400])[:46]; rnd = rng.random(m); rnd[tr] = 1.0                         # a loose trail that thins out toward the warm block
    t_ = 0.25 + 0.68*rng.random(len(tr))**1.25
    d[tr] = (p[tr] + (ONE-p[tr])*t_[:, None] + rng.normal(size=(len(tr), 3))*(0.10 + 0.22*(1-t_))[:, None] - p[tr])/amt[tr][:, None]
    q = p + d*amt[:, None]
    ok = (off_one(q) > 0.19) & (q[:, 2] > -1.55) & (q[:, 0] > -2.25)       # air round the warm block, calm text area
    i, W, p, f, sz, n, far, big, d, rnd = (x[ok] for x in (i, W, p, f, sz, n, far, big, d, rnd)); m = len(p)
    rot = np.array([frame(v) for v in n]); lift = n*rng.choice([-0.010, 0.010], (m, 1))
    me = bpy.data.meshes.new("Loose blocks"); me.from_pydata((on(poses[0], i, W)+lift).tolist(), [], [])
    for k, x in dict(loose=f, rand=rnd, drift=d, rot=rot, spin=rng.normal(size=(m, 3))*1.5, size=np.stack([sz, sz, sz*0.6], 1)*(1-0.4*big*far)[:, None],
                     tint=np.clip(C.smoothstep(0.12, 1.0, f + 0.35*far*big) + rng.normal(size=m)*0.07, 0, 1)).items(): attr(me, k, x)
    ob = G["blocks"] = bpy.data.objects.new("Loose blocks", me); G["cols"]["Loose blocks"].objects.link(ob)
    open_keys(ob, [on(P, i, W)+lift for P in poses])
    cube = bpy.data.objects.new("Block", bevel_cube()); cube.data.materials.append(block_material()); hide(cube)
    ng = block_group(); use_group(ob, ng, Instance=cube)
    # a few fine streaks: long thin instances that ride on well-travelled blocks
    dist = np.linalg.norm(d, axis=1)*np.clip((f-threshold_py(BREAK))/0.75, 0, 1)**1.6
    end = p + d*(dist/np.linalg.norm(d, axis=1))[:, None]; back = end - d/np.linalg.norm(d, axis=1)[:, None]*0.9
    s = rng.permutation(np.nonzero((dist > 0.30) & (off_one(end) > 0.75) & (off_one(back) > 0.5) & (d @ LOOSE_DIR > 0.86*np.linalg.norm(d, axis=1)))[0])[:7]
    me = bpy.data.meshes.new("Streaks"); me.from_pydata((on(poses[0], i, W)+lift)[s].tolist(), [], [])
    L = np.clip(dist[s]*1.1, 0.35, 0.95)
    for k, x in dict(loose=f[s], rand=np.ones(len(s)), drift=d[s], rot=np.array([frame(-v/np.linalg.norm(v)) for v in d[s]]), spin=np.zeros((len(s), 3)),
                     size=np.stack([np.full(len(s), 0.0020)]*2 + [L], 1), tint=np.full(len(s), 0.5)).items(): attr(me, k, x)
    so = bpy.data.objects.new("Streaks", me); G["cols"]["Loose blocks"].objects.link(so); open_keys(so, [(on(P, i, W)+lift)[s] for P in poses])
    rod = bpy.data.objects.new("Streak", C.cube_mesh()); rod.data.transform(Matrix.Translation((0, 0, 0.5))); rod.data.materials.append(glow("Streak", lin("#8FB0F5"), 0.35)); hide(rod)
    use_group(so, ng, Instance=rod)
    print("[bloom] blocks stored", m, "verts", len(V))

def frame(v):
    z = Vector(v); up = Vector((0, 0, 1)) if abs(z.z) < 0.95 else Vector((1, 0, 0)); x = up.cross(z).normalized()
    return Matrix((x, z.cross(x), z)).transposed().to_euler()

def bevel_cube():
    import bmesh
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0); bmesh.ops.bevel(bm, geom=bm.edges[:], offset=0.06, segments=1, affect="EDGES")
    me = bpy.data.meshes.new("Block"); bm.to_mesh(me); bm.free(); return me

def hide(ob): G["cols"]["Helpers"].objects.link(ob); ob.hide_render = ob.hide_viewport = True

def add_one():
    ob = bpy.data.objects.new("The one block", bevel_cube()); ob.scale = (0.135,)*3; ob.location = ONE; ob.rotation_euler = (0.5, 0.35, 0.6)
    m, t, out = material("The one block"); pb = t.n("ShaderNodeBsdfPrincipled"); pb.inputs["Base Color"].default_value = PEACH; pb.inputs["Roughness"].default_value = 0.5
    pb.inputs["Emission Color"].default_value = lin("#FF7A3C"); pb.inputs["Emission Strength"].default_value = 0.55; t.put(out, pb.outputs[0])
    ob.data.materials.append(m); G["cols"]["Loose blocks"].objects.link(ob)
    l = bpy.data.lights.new("Warm light", "POINT"); l.color = lin("#FF9A62")[:3]; l.energy = 7; l.shadow_soft_size = 0.12
    lo = bpy.data.objects.new("Warm light", l); lo.location = ONE + np.array([0.05, -0.16, 0.10]); G["cols"]["Lights"].objects.link(lo)

def add_heart():
    """A breath of the same peach inside the flower."""
    l = bpy.data.lights.new("Warm heart", "POINT"); l.color = lin("#FF8A50")[:3]; l.energy = 9; l.shadow_soft_size = 0.10
    lo = bpy.data.objects.new("Warm heart", l); lo.location = Vector(BASE) + AXIS*0.62*SIZE; G["cols"]["Lights"].objects.link(lo)

LIGHTS = (("Key", (-5.2, -2.2, 2.6), (0, 0, 0), 1.8, 370, "#DCE8FF"), ("Rim", (3.0, 4.4, 3.2), (0, 0, 0.2), 2.4, 1650, "#F4F7FF"),
          ("Top", (1.4, -2.0, 4.8), (0.2, 0, 0), 2.0, 330, "#E8EFFF"), ("Blue fill", (-3.6, -2.2, -2.8), (-0.7, 0, -0.5), 2.6, 120, "#3E68E0"))
def add_lights(k=1.0):
    for n, loc, tg, s, p, c in LIGHTS:
        C.area(n, loc, tg, s, p*k, G["cols"]["Lights"]); bpy.data.lights[n].color = lin(c)[:3]

def slider(name, v):
    G["ctrl"][name] = float(v); G["ctrl"].update_tag()
    for win in bpy.context.window_manager.windows:                 # without this a scripted change is not drawn
        for a in win.screen.areas: a.tag_redraw()

def grain_image(n=3000):
    """Gaussian grain, very slightly softened, packed into the file."""
    g = np.random.default_rng(99).normal(size=(n, n)).astype(np.float32)
    g = g*0.4 + 0.15*(np.roll(g, 1, 0) + np.roll(g, -1, 0) + np.roll(g, 1, 1) + np.roll(g, -1, 1)); g = np.clip(0.5 + 0.13*g/g.std(), 0, 1)
    im = bpy.data.images.get("Grain")
    if im: bpy.data.images.remove(im)
    im = bpy.data.images.new("Grain", n, n, float_buffer=False); im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(np.stack([g, g, g, np.ones_like(g)], -1).ravel()); im.pack(); return im

def add_finish():
    """Compositor: rainbow edge (flower only) -> glow -> grain. Sizes are relative, so every resolution looks alike."""
    sc = bpy.context.scene; sc.render.engine = "CYCLES"      # the flower mask only exists in Cycles
    gpu(sc); sc.cycles.samples = 96; sc.cycles.use_denoising = True; sc.render.resolution_x = sc.render.resolution_y = 3000   # F12 = the cover
    bpy.context.view_layer.use_pass_object_index = True; bpy.context.view_layer.update()
    G["flower"].pass_index = 1; bpy.data.objects["Block"].pass_index = 2; G["blocks"].pass_index = 2; bpy.data.objects["The one block"].pass_index = 2
    sc.use_nodes = True; nt = sc.node_tree; nt.nodes.clear()
    def N(t, **kw):
        nd = nt.nodes.new("CompositorNode" + t)
        for k, v in kw.items(): setattr(nd, k, v)
        return nd
    def put(sock, v):
        if isinstance(v, bpy.types.NodeSocket): nt.links.new(v, sock)
        else: sock.default_value = v
    def M(op, a, b=0.0, clamp=False): nd = N("Math", operation=op, use_clamp=clamp); put(nd.inputs[0], a); put(nd.inputs[1], b); return nd.outputs[0]
    def mix(kind, f, a, b): nd = N("MixRGB", blend_type=kind); put(nd.inputs[0], f); put(nd.inputs[1], a); put(nd.inputs[2], b); return nd.outputs[0]
    def knob(name): nd = N("Value"); nd.label = name; drive(nd.outputs[0].driver_add("default_value"), name, "x"); return nd.outputs[0]
    def soft(a, pct): nd = N("Blur", filter_type="GAUSS", use_relative=True, factor_x=pct, factor_y=pct, aspect_correction="NONE"); put(nd.inputs["Image"], a); nd.inputs["Size"].default_value = 1.0; return nd.outputs[0]
    def move(a, x, y): nd = N("Translate", use_relative=True, interpolation="BILINEAR"); put(nd.inputs[0], a); put(nd.inputs[1], x); put(nd.inputs[2], y); return nd.outputs[0]
    rl = N("RLayers"); img = rl.outputs["Image"]; glow_k, grain_k, split_k = knob("Glow"), knob("Grain"), knob("Colour split")
    # 1. rainbow edge: red, green and blue slide apart, only in a soft band along the flower's outline
    idm = lambda i: (lambda nd: (put(nd.inputs[0], rl.outputs["IndexOB"]), nd.outputs[0])[1])(N("IDMask", index=i, use_antialiasing=True))
    flower, blocks = idm(1), idm(2); wide = soft(flower, 1.7)
    band = M("MULTIPLY", M("MULTIPLY", M("MULTIPLY", wide, M("SUBTRACT", 1.0, wide)), 6.0, True), M("SUBTRACT", 1.0, M("MULTIPLY", soft(blocks, 1.0), 3.0, True)))
    sep = lambda a, i: (lambda nd: (put(nd.inputs[0], a), nd.outputs[i])[1])(N("SeparateColor"))
    calm = mix("DARKEN", 1.0, img, (0.80, 0.80, 0.80, 1.0))                       # tame the brightest rim so the colours can fade
    def smear(ch, knots, n=11):
        """Many weighted copies slid along one diagonal, then a hair of blur: a smooth streak without steps."""
        ks = np.linspace(knots[0][0], knots[-1][0], n); ws = np.interp(ks, *zip(*knots)); ws /= ws.sum(); tot = None
        for k, w in zip(ks, ws):
            c = M("MULTIPLY", sep(move(calm, M("MULTIPLY", split_k, 0.0092*k), M("MULTIPLY", split_k, 0.0055*k)), ch), float(w)); tot = c if tot is None else M("ADD", tot, c)
        return soft(tot, 0.09)
    cm = N("CombineColor"); put(cm.inputs[3], 1.0)      # outward: white, yellow, orange, red, violet; the left side mirrors it in blue
    put(cm.inputs[0], smear(0, ((-0.25, 0.15), (0.0, 1.0), (0.5, 0.75), (1.0, 0.35), (1.5, 0.0))))
    put(cm.inputs[1], smear(1, ((-0.6, 0.0), (-0.2, 0.7), (0.0, 1.0), (0.2, 0.7), (0.6, 0.0))))
    put(cm.inputs[2], M("ADD", M("MULTIPLY", smear(2, ((-1.5, 0.0), (-1.0, 0.35), (-0.5, 0.75), (0.0, 1.0), (0.25, 0.15))), 0.92), M("MULTIPLY", smear(2, ((0.7, 0.0), (1.25, 1.0), (1.8, 0.0)), 7), 0.08)))
    out = mix("MIX", band, img, mix("LIGHTEN", 1.0, cm.outputs[0], mix("MULTIPLY", 1.0, img, (0.55, 0.55, 0.55, 1.0))))
    # 2. glow
    gl = N("Glare"); gl.glare_type = "BLOOM"; gl.quality = "HIGH"; put(gl.inputs["Image"], out)
    for k, v in (("Threshold", 0.70), ("Smoothness", 0.5), ("Saturation", 1.0), ("Size", 0.60)): gl.inputs[k].default_value = v
    put(gl.inputs["Strength"], M("MULTIPLY", glow_k, 0.20)); out = gl.outputs[0]
    # 3. grain: a little on everything, more in the light
    im = N("Image"); im.image = grain_image(); sl = N("Scale", space="RENDER_SIZE", frame_method="CROP"); put(sl.inputs[0], im.outputs[0])
    g = M("MULTIPLY", M("SUBTRACT", sep(sl.outputs[0], 0), 0.5), grain_k)
    out = mix("ADD", 1.0, mix("MULTIPLY", 1.0, out, M("ADD", 1.0, M("MULTIPLY", g, 0.42))), M("MULTIPLY", g, 0.0045))
    co, vw = N("Composite"), N("Viewer"); put(co.inputs[0], out); put(vw.inputs[0], out)
    for i, nd in enumerate(nt.nodes): nd.location = (220*(i % 9), -260*(i//9))

# ------------------------------------------------------------------ live + render
def view(engine="BLENDER_EEVEE_NEXT"):
    sc = bpy.context.scene; sc.render.engine = engine
    if engine == "CYCLES": gpu(sc); sc.cycles.preview_samples = 48; sc.cycles.use_preview_denoising = True
    for win in bpy.context.window_manager.windows:
        for a in win.screen.areas:
            if a.type == "VIEW_3D":
                sp = a.spaces.active; sp.region_3d.view_perspective = "CAMERA"; sp.shading.type = "RENDERED"; sp.overlay.show_overlays = False; sp.show_gizmo = False; sp.shading.use_compositor = "ALWAYS"
    vl = bpy.context.view_layer
    for o in vl.objects: o.select_set(False)
    G["ctrl"].select_set(True); vl.objects.active = G["ctrl"]

def live():
    """Build in the open window, then play bud -> bloom -> break-up once."""
    setup(); add_lights(); add_flower(); add_heart(); slider("Openness", 0); slider("Break-up", 0); view(); yield 1.0
    add_one(); add_blocks(); yield 2.0
    yield from play(); add_finish(); view("CYCLES"); yield 3.0

def play(up=5.0, apart=4.0):
    import time
    ease = lambda t: t*t*(3-2*t)
    slider("Openness", 0); slider("Break-up", 0); yield 1.0
    t0 = time.time()
    while (t := (time.time()-t0)/up) < 1: slider("Openness", OPEN*ease(t)); yield 0.03
    slider("Openness", OPEN); yield 0.3
    t0 = time.time()
    while (t := (time.time()-t0)/apart) < 1: slider("Break-up", 0.35 + (BREAK-0.35)*ease(t)); yield 0.03
    slider("Break-up", BREAK); yield 0.5

def gpu(sc):
    import graphics_card as card_picker
    return card_picker.use(sc)

if __name__ == "__main__" and "--" in sys.argv:
    av = sys.argv[sys.argv.index("--")+1:]; get = lambda f, d: av[av.index(f)+1] if f in av else d
    setup(); add_lights(); add_flower(); add_blocks(); add_one(); add_heart(); add_finish()
    for k in ("Openness", "Break-up", "Glow", "Grain", "Colour split"):
        o = "--" + k.replace(" ", "-")
        if o in av: slider(k, get(o, 0))
    sc = bpy.context.scene; sc.render.engine = "CYCLES"; gpu(sc); sc.cycles.samples = int(get("--samples", 96)); sc.cycles.use_denoising = True
    sc.render.resolution_x = sc.render.resolution_y = int(get("--res", 800))
    sc.render.filepath = os.path.join(get("--out", os.path.join(C.ROOT, "renders")), get("--render", "test") + ".png"); bpy.ops.render.render(write_still=True)
    if "--save" in av: bpy.ops.wm.save_as_mainfile(filepath=os.path.join(C.ROOT, "bloom.blend"))
