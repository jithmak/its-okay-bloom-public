"""Checkpoint 1, option F: the flower alone (grey). Reuses cp1_composition.py.

Background render from zero, without and with the box:
  Blender -b --factory-startup -P scripts/cp1_flower_only.py -- --render
In a live Blender window, play live() step by step (see scripts/live_link.py).
"""
import bpy, sys, os, math
import numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp1_composition as C

SIZE, OPEN, SEED = 1.27, 0.70, 11
AXIS = Vector((0.30, -0.80, 0.50)).normalized()
BASE = np.array(-AXIS*0.75*SIZE)
LOOSE_DIR = np.array([-0.80, 0.0, -0.60])          # petals come apart toward lower left
ONE = (-1.62, -1.0, -1.02)                         # the one warm block
BOX = dict(box_min=(-2.55, -1.2, -1.72), box_max=(0.75, 1.2, 1.0), box_rot=22)
CAM_TARGET, CAM_DIST, LENS = (-0.34, 0, -0.38), 10.5, 60
G = {}

def petals(o, nu, nv, upto=4):
    """Flower vertices for openness o (0..1). Same topology for every o."""
    rng = np.random.default_rng(SEED); rad = math.radians
    layers = [(5, 1.15, 0.58, rad(4),  rad(8 + 30*o),   rad(-18)*o, 1.10, 0.035),
              (5, 1.62, 0.82, rad(6),  rad(10 + 56*o),  rad(6)*o,   0.95, 0.075),
              (6, 2.05, 0.98, rad(8),  rad(12 + 86*o),  rad(18)*o,  0.80, 0.085),
              (6, 2.28, 1.02, rad(10), rad(14 + 118*o), rad(26)*o,  0.70, 0.100)]
    V, F, n = [], [], 0
    for li, (c, L, W, p0, p1, fl, cup, ruf) in enumerate(layers[:upto]):
        W, cup, ruf = W*(0.62 + 0.38*min(1, o/0.6)), cup + 0.5*(1-min(1, o/0.7)), ruf*(0.4 + 0.6*min(1, o/0.6))
        for k in range(c):
            p, f, _ = C.petal(L*rng.uniform(0.9, 1.1), W*rng.uniform(0.9, 1.12), p0, p1*rng.uniform(0.86, 1.12), fl, cup, ruf, rng, nu, nv)
            a = 2*math.pi*(k + 0.5*(li % 2) + rng.uniform(-0.13, 0.13))/c; c_, s_ = math.cos(a), math.sin(a)
            V.append(p @ np.array([[c_, s_, 0], [-s_, c_, 0], [0, 0, 1]])); F.append(f+n); n += len(p)
    M = np.array(Vector((0, 0, 1)).rotation_difference(AXIS).to_matrix())
    return np.concatenate(V)*SIZE @ M.T + BASE, np.concatenate(F)

def loose(p):
    """0 = whole petal, 1 = fully come apart."""
    s = p @ (LOOSE_DIR/np.linalg.norm(LOOSE_DIR))
    return C.smoothstep(0.05, 1.75, s + 0.30*C.noise3(p, 4, 2.2) + 0.12*C.noise3(p, 9, 6))

def set_mesh(V, F, name="Flower"):
    me = bpy.data.meshes.new(name); me.from_pydata(V.tolist(), [], F.tolist()); me.update()
    me.polygons.foreach_set("use_smooth", [True]*len(me.polygons)); me.materials.append(G["m_flow"])
    ob = G.get("flower")
    if ob: old = ob.data; ob.data = me; bpy.data.meshes.remove(old)
    else: ob = G["flower"] = bpy.data.objects.new("Flower", me); G["cols"]["Flower"].objects.link(ob)
    return me

# --------------------------------------------------------------- build steps
def setup():
    G.clear()
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.lights, bpy.data.cameras,
                 bpy.data.node_groups, bpy.data.collections, bpy.data.worlds):
        for d in list(coll): coll.remove(d)
    sc = bpy.context.scene; G["cols"] = {}
    for c in ("Flower", "Loose blocks", "Box", "Lights", "Helpers"):
        G["cols"][c] = bpy.data.collections.new(c); sc.collection.children.link(G["cols"][c])
    G["m_flow"] = C.mat_grey("Grey flower", 0.80, 0.55, 0.35)
    cd = bpy.data.cameras.new("Camera"); cam = bpy.data.objects.new("Camera", cd); sc.collection.objects.link(cam); sc.camera = cam
    d = Vector((0, -1, 0.03)).normalized(); cam.location = Vector(CAM_TARGET) + d*CAM_DIST
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler(); cd.lens = LENS
    L = G["cols"]["Lights"]
    C.area("Key", (-5.0, -4.0, 3.0), (0, 0, 0), 2.4, 230, L)
    C.area("Rim", (3.0, 4.4, 3.2), (0, 0, 0.2), 2.6, 900, L)
    C.area("Top", (0.8, -3.6, 4.2), (0, 0, 0), 2.4, 170, L)
    w = bpy.data.worlds.new("World"); sc.world = w; w.use_nodes = True; N, K = w.node_tree.nodes, w.node_tree.links
    tc, mp, gr, rp = (N.new(t) for t in ("ShaderNodeTexCoord", "ShaderNodeMapping", "ShaderNodeTexGradient", "ShaderNodeValToRGB"))
    gr.gradient_type = "SPHERICAL"; mp.inputs["Location"].default_value = (-0.72, -0.80, 0); mp.inputs["Scale"].default_value = (1.45, 1.45, 0)
    rp.color_ramp.elements[0].color = (0.0022,)*3+(1,); rp.color_ramp.elements[1].color = (0.013,)*3+(1,)
    K.new(tc.outputs["Window"], mp.inputs[0]); K.new(mp.outputs[0], gr.inputs[0]); K.new(gr.outputs[0], rp.inputs[0]); K.new(rp.outputs[0], N["Background"].inputs[0])
    r = sc.render; r.resolution_x = r.resolution_y = 800; sc.view_settings.view_transform = "Standard"

def bloom(o, nu=44, nv=36):
    V, F = petals(o, nu, nv); set_mesh(V, F)

def break_up():
    """Eat away the lower-left petals and put blocks there instead."""
    rng = np.random.default_rng(7)
    V, F = petals(OPEN, 110, 90); b = loose(V)
    T = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
    set_mesh(V, F[b[F].max(1) < 0.34])
    cube = bpy.data.objects.new("Block", C.cube_mesh()); cube.data.materials.append(C.mat_grey("Grey block", 0.62))
    G["cols"]["Helpers"].objects.link(cube); cube.hide_render = cube.hide_viewport = True
    p, n = C.sample_surface(V, T, 150000, rng); br = loose(p)
    k = rng.random(len(p)) < C.smoothstep(0.02, 0.34, br); p, n, br = p[k], n[k], br[k]
    sz = 0.030 + 0.045*br; k = C.poisson(p, sz*1.10); p, n, br, sz = p[k], n[k], br[k], sz[k]
    k = rng.random(len(p)) > 0.62*C.smoothstep(0.35, 1.0, br); p, n, br, sz = p[k], n[k], br[k], sz[k]
    m = len(p); amt = C.smoothstep(0.30, 1.0, br)**1.6; far = rng.random(m)**2.6
    d = LOOSE_DIR*0.80 + n*0.25 + rng.normal(size=(m, 3))*0.30
    q = p + d*(amt*(0.05 + 1.25*far))[:, None] + n*rng.choice([-0.012, 0.012], (m, 1))
    pull = (rng.random(m) < 0.30*amt)*rng.random(m)**1.2           # some of them trail toward the one block
    q += (np.array(ONE) + rng.normal(size=(m, 3))*0.24 - q)*pull[:, None]
    q[:, 2] = np.where(q[:, 2] < -1.75, -1.75 + 0.15*(q[:, 2] + 1.75), q[:, 2])     # leave the text area calm
    e = q - np.array(ONE); h = np.hypot(e[:, 0], e[:, 2]); c = h < 0.20
    q[c] += (e*np.array([1, 0, 1])/h[:, None]*0.20)[c]
    s3 = np.stack([sz, sz, sz*0.6], 1)*(1 - 0.45*amt*far)[:, None]
    G["blocks"] = C.add_blocks("Loose blocks", q, n, s3, 0.05 + 2.4*amt, C.block_group(cube), G["cols"]["Loose blocks"], rng)

def one_block():
    ob = bpy.data.objects.new("The one block", C.cube_mesh()); ob.scale = (0.125,)*3; ob.location = ONE; ob.rotation_euler = (0.5, 0.35, 0.6)
    ob.data.materials.append(C.mat_emit("The one block", 1, 1.6)); G["cols"]["Loose blocks"].objects.link(ob)

def box(show=False):
    segs, _ = C.box_edges(BOX, np.random.default_rng(5))
    segs = [g for g in segs if np.linalg.norm(np.array(g[1])-np.array(g[0])) > 0.6]
    C.lines("Box", segs, 0.0075, C.mat_emit("Box line", 1, 0.30), G["cols"]["Box"]); show_box(show)

def show_box(v): G["cols"]["Box"].hide_viewport = G["cols"]["Box"].hide_render = not v

# --------------------------------------------------------------- live + render
def camera_view():
    bpy.context.scene.render.engine = "BLENDER_EEVEE_NEXT"
    for win in bpy.context.window_manager.windows:
        for a in win.screen.areas:
            if a.type == "VIEW_3D":
                sp = a.spaces.active; sp.region_3d.view_perspective = "CAMERA"; sp.shading.type = "RENDERED"
                sp.overlay.show_overlays = False; sp.show_gizmo = False
                reg = next(r for r in a.regions if r.type == "WINDOW")
                with bpy.context.temp_override(window=win, area=a, region=reg): bpy.ops.view3d.view_center_camera()

def live():
    """Generator: each yield is a pause in seconds, so the build can be watched."""
    setup(); bloom(0.0); camera_view(); yield 0.8
    for i in range(1, 41):
        t = i/40; bloom(OPEN*t*t*(3-2*t)); yield 0.06
    yield 1.2
    break_up(); yield 1.5
    one_block(); yield 1.5
    box(True); yield 3.0

if __name__ == "__main__" and "--render" in sys.argv:
    out = sys.argv[sys.argv.index("--out")+1] if "--out" in sys.argv else os.path.join(C.ROOT, "renders")
    n = int(sys.argv[sys.argv.index("--samples")+1]) if "--samples" in sys.argv else 64
    setup(); break_up(); one_block(); box()
    sc = bpy.context.scene; sc.render.engine = "CYCLES"
    import graphics_card as card_picker
    card_picker.use(sc); sc.cycles.samples = n; sc.cycles.use_denoising = True
    for name, on in (("cp1_F_flower_only", False), ("cp1_F_flower_box", True)):
        show_box(on); sc.render.filepath = os.path.join(out, name + ".png"); bpy.ops.render.render(write_still=True)
