"""The small warm heart: a bud that can open. It replaces the peach cube as the thing that stays (video only, the cover keeps its own look).

make(o): o = 0 closed bud (intro), about 0.25 alone in the silence, 1 = the open centre inside the whole flower.
Each ring: count, length, width, root angle, tip angle closed -> open, tip curl closed -> open, wrap closed -> open, ruffle
"""
import sys, os, math
import numpy as np, bpy
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bloom_scene as B
RINGS = dict(
    bud=((3, .54, .20, 20, -30, 8, -14, -14, 1.50, 1.0, .004), (4, .72, .29, 31, -36, 20, -12, -12, 1.40, .95, .007), (5, .88, .40, 44, -37, 34, -10, -8, 1.30, .85, .010)),
    slim=((3, .58, .17, 16, -20, 8, -12, -14, 1.50, 1.0, .004), (4, .80, .25, 25, -21, 20, -12, -12, 1.42, .95, .007), (5, 1.00, .35, 36, -20, 34, -4, -8, 1.32, .85, .010)))
E = lambda x: x*x*(3-2*x)
def wrap(p, at, side):
    """Closed petals hug the bud: each point sits on its ring's own radius, one edge tucked under the next petal, so nothing pokes through."""
    P = p.reshape(B.NU, B.NV, 3); u = at["petal_u"].reshape(B.NU, B.NV)*2-1; v = at["petal_v"].reshape(B.NU, B.NV); m = B.NU//2; rc, zc = P[m, :, 0][None], P[m, :, 2][None]
    r = np.maximum(rc, 0.012) + 0.022*side*u*np.minimum(1, v*3); th = np.clip(1.12*P[:, :, 1]/np.maximum(rc, 0.06), -1.75, 1.75); rip = 0.010*np.abs(u)**6*np.sin(9*v + 3*u)*v
    tip = np.clip((v-0.66)/0.34, 0, 1); tip = tip*tip*(3-2*tip); r = r*(1 - 0.62*tip)      # tips curl gently inward and close the top
    return np.stack([(r+rip)*np.cos(th), (r+rip)*np.sin(th), zc - (0.05*v + 0.10*tip)*np.abs(u)**2.2], -1).reshape(-1, 3)
def make(o, kind="bud", seed=12, lead=0.0, which=4):
    """lead: how far one single outer petal (number `which`) opens ahead of the others: the first new petal."""
    rng = np.random.default_rng(seed); M = np.array(Vector((0, 0, 1)).rotation_difference(B.AXIS).to_matrix()); V, F, A, n = [], [], [], 0; rad = math.radians
    for ri, (c, L, W, p0, a0, a1, f0, f1, c0, c1, ruf) in enumerate(RINGS[kind]):
        for j in range(c):
            r = [rng.uniform(-1, 1) for _ in range(5)]; q = E(min(1, max(0, o*(1 + 0.12*r[0]) - 0.10*(len(RINGS[kind])-1-ri)*(1-o)))); q = max(q, lead) if (ri == 2 and j == which) else q
            p, f, at = B.petal(L*(1+(.05 + .045*ri)*r[1])*(1+.22*q), W*(1+.05*r[2])*(1+.25*q), rad(p0*(1-.75*q)), rad(a0*(1-q) + a1*q + 3*r[3]), rad(f0*(1-q) + f1*q), c0*(1-q) + c1*q, ruf*(1+q), rng)
            p = wrap(p, at, 1)*(1-q) + p*q
            a = 2*math.pi*(j + .5*(ri % 2) + .08*r[4])/c + .45*ri; ca, sa = math.cos(a), math.sin(a); V.append(p @ np.array([[ca, sa, 0], [-sa, ca, 0], [0, 0, 1]])); F.append(f+n); n += len(p)
            at["petal_id"] = np.full(len(p), 40 + ri*7 + j + .37); at["layer"] = np.full(len(p), .06 + .10*ri); A.append(at)
    return np.concatenate(V)*B.SIZE @ M.T + B.BASE, np.concatenate(F), {k: np.concatenate([a[k] for a in A]) for k in A[0]}

def warm_petal(src):
    """The flower's petal with its blue throat turned to peach, and more light passing through."""
    m = src.copy(); m.name = "Small heart petal"; near = lambda c, h: all(abs(a-b) < 2e-3 for a, b in zip(c, B.lin(h)))
    for n in m.node_tree.nodes:
        if n.type == "VALTORGB":
            for e in n.color_ramp.elements:
                for old, new in (("#1E3C98", "#FFAA85"), ("#A6BBEA", "#FFC3AE"), ("#F6F9FF", "#FFF3F0"), ("#FFBFC6", "#FFC4B4"), ("#DDB6EE", "#F6C3D2"), ("#BBAAF6", "#DCC0F2")):
                    if near(e.color, old): e.color = B.lin(new); break
        if n.type == "MIX" and near(n.inputs[7].default_value, "#6E88CC"): n.inputs[7].default_value = B.lin("#D9839A")
        if n.type == "MIX_SHADER":
            q = n.inputs[0].links[0].from_node; q.inputs[0].default_value = 0.62; mx = n
    # the light inside shows through like a paper lantern: strongest low in the bud, dimmer through every extra petal, darker along the veins
    t = B.Tree(m.node_tree, "sh"); v, ly, u = (B.shader_attr(t, k) for k in ("petal_v", "layer", "petal_u")); glow = t.n("ShaderNodeValue"); glow.name = glow.label = "Inner light"; glow.outputs[0].default_value = 1.0
    low = t.m("MULTIPLY", t.step(-0.35, 0.16, v), t.m("SUBTRACT", 1.0, t.step(0.28, 0.98, v))); thin = t.m("SUBTRACT", 1.0, t.m("MULTIPLY", ly, 1.9), clamp=True)
    ridge = t.m("POWER", t.m("ABSOLUTE", t.m("COSINE", t.m("MULTIPLY", u, math.pi*13))), 24.0); face = t.n("ShaderNodeLayerWeight"); face.inputs[0].default_value = 0.35
    k = t.m("MULTIPLY", t.m("MULTIPLY", low, thin), t.m("MULTIPLY", t.m("SUBTRACT", 1.0, t.m("MULTIPLY", ridge, 0.45)), t.m("SUBTRACT", 1.0, t.m("MULTIPLY", face.outputs["Facing"], 0.75))))
    em = t.n("ShaderNodeEmission"); rp = t.n("ShaderNodeValToRGB"); rp.color_ramp.elements[0].color = B.lin("#E98A8C"); rp.color_ramp.elements[1].color = B.lin("#FFC49C"); rp.color_ramp.elements[1].position = 0.55; t.put(rp.inputs[0], k)
    t.put(em.inputs[0], rp.outputs[0]); t.put(em.inputs[1], t.m("MULTIPLY", k, t.m("MULTIPLY", glow.outputs[0], 1.6))); ad = t.n("ShaderNodeAddShader"); out = next(n for n in m.node_tree.nodes if n.type == "OUTPUT_MATERIAL")
    t.put(ad.inputs[0], mx.outputs[0]); t.put(ad.inputs[1], em.outputs[0]); t.put(out.inputs[0], ad.outputs[0])
    return m

def add(mat, o=0.25, kind="bud"):
    V, F, A = make(o, kind); me = bpy.data.meshes.new("Small heart"); me.from_pydata(V.tolist(), [], F.tolist()); me.polygons.foreach_set("use_smooth", [True]*len(F)); me.materials.append(mat); A["tint"] = np.clip(.10 + .55*A["petal_v"]*A["layer"]*3, 0, .5); A["core"] = np.ones(len(V)); A["arrive"] = np.zeros(len(V)); A["loose"] = np.full(len(V), -9.0)
    for k, d in A.items(): B.attr(me, k, d)
    ob = bpy.data.objects.new("Small heart", me); B.G["cols"]["Flower"].objects.link(ob); ob.pass_index = 1
    def at(o, lead=0.0, which=4): me.vertices.foreach_set("co", make(o, kind, lead=lead, which=which)[0].astype(np.float32).ravel()); me.update()
    return ob, at
