"""Checkpoint 1: grey composition studies for "Bloom" (Blender 4.4).

Run from zero:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
      -P scripts/cp1_composition.py -- A B C [--samples 64] [--res 800] [--blend]

The head is a stand-in modelled in code. It is replaced by the licensed base
mesh at checkpoint 2. Units: 1 = 10 cm. Face looks to -X, camera sits on -Y.
"""
import bpy, sys, math, os
import numpy as np
from mathutils import Vector, Matrix, Euler
from bpy_extras.object_utils import world_to_camera_view

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ------------------------------------------------------------------ options
OPTIONS = {
    # Pure profile, box seen square-on like a room, flower opens up and right.
    "A": dict(
        name="A_profile_room",
        head_tilt=3, head_yaw=0, one=(0.10, -0.80, 2.12),
        flower_base=(1.12, 0.0, 1.98), flower_axis=(0.52, -0.72, 0.46), flower_size=1.02, openness=0.66,
        box_min=(-1.75, -1.35, -0.62), box_max=(1.55, 1.35, 2.75), box_rot=0,
        cam_dir=(0.05, -1.0, 0.0), cam_target=(0.78, 0, 1.22), cam_dist=10.5, lens=58,
    ),
    # Flower behind the head like a halo; the profile is read against white petals.
    "B": dict(
        name="B_halo",
        head_tilt=-8, head_yaw=0, one=(0.22, -0.85, 1.95),
        flower_base=(1.15, 2.35, 2.05), flower_axis=(0.16, -0.95, 0.20), flower_size=1.32, openness=0.92,
        box_min=(-2.1, -1.3, -0.60), box_max=(1.4, 1.3, 2.70), box_rot=24,
        cam_dir=(0.0, -1.0, -0.16), cam_target=(0.58, 0, 1.24), cam_dist=10.4, lens=60,
    ),
    # Close and intimate, head bowed and turned a little to us, flower streams back.
    "C": dict(
        name="C_close_turn",
        head_tilt=9, head_yaw=24, one=(0.10, -0.86, 2.05),
        flower_base=(1.12, 0.05, 1.72), flower_axis=(0.55, -0.66, 0.52), flower_size=1.20, openness=0.66,
        box_min=(-1.60, -1.25, -0.36), box_max=(1.45, 1.25, 2.62), box_rot=-16,
        cam_dir=(0.0, -1.0, 0.09), cam_target=(0.55, 0, 0.98), cam_dist=9.3, lens=66,
    ),
}

# ------------------------------------------------------------------ helpers
def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def catmull(pts, n=10, closed=True):
    P = np.array(pts, float); N = len(P); out = []
    for i in range(N if closed else N - 1):
        g = (lambda k: P[k % N]) if closed else (lambda k: P[min(max(k, 0), N - 1)])
        p0, p1, p2, p3 = g(i - 1), g(i), g(i + 1), g(i + 2)
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * (2*p1 + (p2-p0)*t + (2*p0-5*p1+4*p2-p3)*t*t + (3*p1-p0-3*p2+p3)*t**3))
    return np.array(out)

def poly_sdf(poly, X, Z):
    """Signed distance to a closed polygon, positive inside."""
    d = np.full(X.shape, 1e9); inside = np.zeros(X.shape, bool)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        e = b - a; wx, wz = X - a[0], Z - a[1]
        t = np.clip((wx*e[0] + wz*e[1]) / (e @ e + 1e-12), 0, 1)
        d = np.minimum(d, (wx - e[0]*t)**2 + (wz - e[1]*t)**2)
        if a[1] != b[1]:
            inside ^= ((a[1] > Z) != (b[1] > Z)) & (X < (b[0]-a[0])*(Z-a[1])/(b[1]-a[1]) + a[0])
    return np.where(inside, 1, -1) * np.sqrt(d)

def blur2(a, s):
    r = int(3*s); k = np.exp(-0.5*(np.arange(-r, r+1)/s)**2); k /= k.sum()
    for ax in (0, 1):
        pad = [(r, r) if i == ax else (0, 0) for i in (0, 1)]
        a = np.apply_along_axis(lambda m: np.convolve(m, k, "valid"), ax, np.pad(a, pad, mode="edge"))
    return a

def smin(a, b, k):
    h = np.clip(0.5 + 0.5*(b - a)/k, 0, 1)
    return b*(1-h) + a*h - k*h*(1-h)

def smax(a, b, k): return -smin(-a, -b, k)

def noise3(p, seed=0, freq=1.0):
    """Cheap smooth noise in about [-1, 1]: a few random sine waves."""
    r = np.random.default_rng(seed); v = 0
    for _ in range(7):
        d = r.normal(size=3); d *= freq * r.uniform(0.6, 1.8) / np.linalg.norm(d)
        v = v + np.sin(p @ d + r.uniform(0, 6.28))
    return v / 3.5

# ------------------------------------------------------------------ head
SKULL = [(0.10,2.30),(-0.33,2.24),(-0.66,2.05),(-0.86,1.78),(-0.935,1.52),(-0.955,1.37),(-0.915,1.23),
         (-0.905,1.05),(-0.925,0.85),(-0.95,0.68),(-0.985,0.60),(-1.035,0.535),(-1.02,0.497),(-0.975,0.475),
         (-1.005,0.445),(-1.012,0.40),(-0.945,0.325),(-0.955,0.22),(-0.93,0.09),(-0.80,0.02),(-0.55,0.07),
         (-0.22,0.18),(0.06,0.34),(0.30,0.50),(0.66,0.55),(0.92,0.80),(1.04,1.25),(0.97,1.75),(0.62,2.14)]
NOSE = [(-0.80,1.36),(-0.905,1.24),(-0.97,1.08),(-1.06,0.92),(-1.15,0.80),(-1.165,0.745),(-1.12,0.70),
        (-1.03,0.675),(-0.96,0.665),(-0.78,0.68),(-0.70,1.0)]

def head_mesh():
    """Stand-in head. Set BLOOM_CACHE=<folder> to reuse it between test runs."""
    import inspect, hashlib
    src = inspect.getsource(_head_arrays) + repr((SKULL, NOSE))
    cache = os.environ.get("BLOOM_CACHE")
    fn = cache and os.path.join(cache, f"head_{hashlib.md5(src.encode()).hexdigest()[:10]}.npz")
    if fn and os.path.exists(fn): d = np.load(fn); v, q = d["v"], d["q"]
    else:
        v, q = _head_arrays()
        if fn: np.savez(fn + f".{os.getpid()}.npz", v=v, q=q); os.replace(fn + f".{os.getpid()}.npz", fn)
    me = bpy.data.meshes.new("head"); me.from_pydata(v.tolist(), [], q.tolist()); me.update()
    # outward normals
    co = np.empty(len(me.polygons)*3); no = co.copy()
    me.polygons.foreach_get("center", co); me.polygons.foreach_get("normal", no)
    co = co.reshape(-1, 3) - np.array([0, 0, 1.2]); no = no.reshape(-1, 3)
    if (co*no).sum() < 0: me.flip_normals()
    return me

def _head_arrays():
    import openvdb as vdb
    vx = 0.0125
    lo = np.array([-1.35, -0.95, -1.25]); hi = np.array([1.35, 0.95, 2.45])
    n = np.ceil((hi - lo)/vx).astype(int)
    x, y, z = (lo[i] + vx*np.arange(n[i]) for i in range(3))
    X2, Z2 = np.meshgrid(x, z, indexing="ij")

    d = poly_sdf(catmull(SKULL), X2, Z2)
    d = d + (blur2(d, 9) - d) * smoothstep(0.04, 0.26, d)
    zk = [-1.3, 0.0, 0.25, 0.5, 0.95, 1.25, 1.65, 2.0, 2.4]
    wk = [0.42, 0.42, 0.52, 0.60, 0.685, 0.71, 0.77, 0.74, 0.70]
    w0 = blur2(np.interp(Z2, zk, wk), 6)
    t = np.minimum(d/0.78, 1.0)
    base = ((1 - t)**2)[:, None, :] - 1 + (y[None, :, None]/w0[:, None, :])**2
    F = base * 0.5 * w0[:, None, :]

    X, Y, Z = x[:, None, None], y[None, :, None], z[None, None, :]
    AY = np.abs(Y)
    def ell(c, r):
        q = np.sqrt(((X-c[0])/r[0])**2 + ((AY-c[1])/r[1])**2 + ((Z-c[2])/r[2])**2)
        return (q - 1) * min(r)
    # neck: tapered, leaning, flares into the shoulder line
    s = np.clip((0.8 - Z)/2.0, 0, 1)
    cx = 0.27 + 0.34*s; rx = 0.43 - 0.05*np.sin(s*math.pi) + 0.12*s**3; ry = 0.40 + 0.16*s**3
    neck = (np.sqrt(((X-cx)/rx)**2 + (Y/ry)**2) - 1)*0.45
    neck = smax(neck, Z - 0.9, 0.2)
    F = smin(F, neck, 0.10)
    # nose, with nostril wings
    dn = poly_sdf(catmull(NOSE), X2, Z2)
    wn = np.interp(Z2, [0.6, 0.76, 0.95, 1.2, 1.4], [0.17, 0.165, 0.12, 0.10, 0.13])
    tn = np.minimum(dn/0.13, 1)
    nose = (((1-tn)**2)[:, None, :] - 1 + (Y/wn[:, None, :])**2) * 0.5*wn[:, None, :]
    F = smin(F, nose, 0.07)
    F = smin(F, ell((-0.985, 0.115, 0.745), (0.085, 0.06, 0.065)), 0.04)
    # eye sockets, closed lids and the lash line as a soft downward arc
    F = smax(F, -ell((-0.97, 0.33, 1.17), (0.20, 0.22, 0.135)), 0.12)
    lid = ell((-0.735, 0.315, 1.135), (0.155, 0.17, 0.135))
    F = smin(F, lid, 0.03)
    arc = 1.085 + 1.3*(AY - 0.32)**2
    F = F + 0.022*np.exp(-((Z-arc)/0.013)**2) * (np.abs(AY-0.32) < 0.165) * (X < -0.6)
    # brow and cheekbone
    F = smin(F, ell((-0.80, 0.33, 1.345), (0.10, 0.25, 0.05)), 0.10)
    F = smin(F, ell((-0.50, 0.50, 0.93), (0.22, 0.13, 0.12)), 0.18)
    # ear: a tilted shell with a hollow
    ex = 0.13 + 0.18*(Z - 1.0)
    er = np.sqrt(((X-ex)/0.165)**2 + ((Z-1.02)/0.29)**2)
    ear = np.maximum((er-1)*0.165, np.abs(AY - (0.735 + 0.22*(X-ex))) - 0.045)
    hollow = np.maximum((er-0.66)*0.165, 0.735 + 0.22*(X-ex) - AY)
    F = smin(F, smax(ear, -hollow, 0.03), 0.035)

    F = np.clip(F, -0.08, 0.08).astype(np.float32)
    g = vdb.FloatGrid(0.08); g.copyFromArray(F, tolerance=1e-5)
    v, q = g.convertToQuads(isovalue=0.0)
    return np.asarray(v)*vx + lo, np.asarray(q).astype(int)

def mesh_arrays(me):
    me.calc_loop_triangles()
    v = np.empty(len(me.vertices)*3); me.vertices.foreach_get("co", v)
    t = np.empty(len(me.loop_triangles)*3, int); me.loop_triangles.foreach_get("vertices", t)
    return v.reshape(-1, 3), t.reshape(-1, 3)

def sample_surface(v, t, count, rng):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    cr = np.cross(b-a, c-a); ar = np.linalg.norm(cr, axis=1)
    i = rng.choice(len(t), count, p=ar/ar.sum())
    r1, r2 = np.sqrt(rng.random(count))[:, None], rng.random(count)[:, None]
    return a[i]*(1-r1) + b[i]*r1*(1-r2) + c[i]*r1*r2, cr[i]/(ar[i][:, None] + 1e-12)

def poisson(p, rad):
    """Dart throwing with a per-point radius; returns the kept indices."""
    cell = rad.max(); grid = {}; keep = []
    for i, (q, r) in enumerate(zip(p, rad)):
        k = tuple((q//cell).astype(int)); ok = True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in grid.get((k[0]+dx, k[1]+dy, k[2]+dz), ()):
                        e = p[j]-q
                        if e[0]*e[0]+e[1]*e[1]+e[2]*e[2] < r*r: ok = False; break
                    if not ok: break
                if not ok: break
            if not ok: break
        if ok: grid.setdefault(k, []).append(i); keep.append(i)
    return np.array(keep, int)

# ------------------------------------------------------------------ instancing
def cube_mesh():
    s = 0.5
    v = [(x, y, z) for x in (-s, s) for y in (-s, s) for z in (-s, s)]
    f = [(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]
    me = bpy.data.meshes.new("block"); me.from_pydata(v, [], f); me.update(); return me

def block_group(cube_ob):
    ng = bpy.data.node_groups.new("Blocks", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    oi = N.new("GeometryNodeObjectInfo"); oi.inputs["Object"].default_value = cube_ob
    ip = N.new("GeometryNodeInstanceOnPoints")
    rot = N.new("GeometryNodeInputNamedAttribute"); rot.data_type = "FLOAT_VECTOR"; rot.inputs["Name"].default_value = "rot"
    sc = N.new("GeometryNodeInputNamedAttribute"); sc.data_type = "FLOAT_VECTOR"; sc.inputs["Name"].default_value = "size"
    e2r = N.new("FunctionNodeEulerToRotation")
    L.new(gi.outputs[0], ip.inputs["Points"]); L.new(oi.outputs["Geometry"], ip.inputs["Instance"])
    L.new(rot.outputs["Attribute"], e2r.inputs[0]); L.new(e2r.outputs[0], ip.inputs["Rotation"])
    L.new(sc.outputs["Attribute"], ip.inputs["Scale"]); L.new(ip.outputs[0], go.inputs[0])
    return ng

def add_blocks(name, pos, nrm, size, spin, group, col, rng):
    """size: (n,3). spin: (n,) extra random turn in radians, 0 = follows surface."""
    rot = np.empty((len(pos), 3))
    for i, (nv, sp) in enumerate(zip(nrm, spin)):
        z = Vector(nv); up = Vector((0, 0, 1)) if abs(nv[2]) < 0.95 else Vector((1, 0, 0))
        x = up.cross(z).normalized(); y = z.cross(x)
        m = Matrix((x, y, z)).transposed()
        if sp > 0: m = Matrix.Rotation(sp*rng.uniform(-1, 1), 3, Vector(rng.normal(size=3)).normalized()) @ m
        rot[i] = m.to_euler()
    me = bpy.data.meshes.new(name); me.from_pydata(pos.tolist(), [], [])
    for an, d in (("rot", rot), ("size", size)):
        at = me.attributes.new(an, "FLOAT_VECTOR", "POINT"); at.data.foreach_set("vector", d.ravel())
    ob = bpy.data.objects.new(name, me); col.objects.link(ob)
    ob.modifiers.new("Blocks", "NODES").node_group = group
    return ob

# ------------------------------------------------------------------ flower
def petal(L, W, phi0, phi1, flare, cup, ruffle, rng, nu=110, nv=90):
    """One petal in flower space (axis +Z, leaning out along +X). Angles in rad."""
    u = np.linspace(-1, 1, nu); v = 1 - (1 - np.linspace(0, 1, nv))**1.7
    U, V = np.meshgrid(u, v, indexing="ij")
    ph = rng.uniform(0, 6.28, 8)
    vv = np.linspace(0, 1, 200)
    phi = phi0 + (phi1 - phi0)*vv**1.15 + flare*vv**5
    dv = vv[1]
    cr = np.concatenate([[0], np.cumsum(np.sin(phi[:-1])*dv)]); cz = np.concatenate([[0], np.cumsum(np.cos(phi[:-1])*dv)])
    R, H, P = np.interp(V, vv, cr), np.interp(V, vv, cz), np.interp(V, vv, phi)
    side = 1 + 0.05*np.sin(8*V + ph[1] + 2*np.sign(U)) + 0.025*np.sin(19*V + ph[2] + np.sign(U))
    wid = W*(0.10 + 0.90*np.sin(V**0.9*math.pi*0.62))*np.sqrt(np.clip(1 - V**5, 0, 1))*side
    a = U*cup
    lat = wid*np.sin(a)/max(math.sin(cup), 0.2); dep = wid*(1-np.cos(a))/max(math.sin(cup), 0.2)
    q = lat/W                                                        # ruffle uses real position, so the tip stays round
    rim = np.maximum(np.abs(U)**3*smoothstep(0.15, 0.7, V), smoothstep(0.62, 1.0, V))
    r = ruffle*(0.12*V + rim)*(np.sin(4.6*q + 5*V + ph[3]) + 0.8*np.sin(8.5*q - 7*V + ph[4]) + 0.35*np.sin(17*q + 9*V + ph[5]))
    r = r + 0.006*np.sin(44*U + 1.5*np.sin(4*V) + ph[6])*smoothstep(0.05, 0.4, V)*(1 - V**6)   # veins
    off = -dep + r                                                   # + = outward face
    nx, nz = np.cos(P), -np.sin(P)
    x = L*R + off*nx; z = L*H + off*nz
    pts = np.stack([x, lat, z], -1).reshape(-1, 3)
    i = np.arange(nu-1)[:, None]*nv + np.arange(nv-1)[None, :]
    f = np.stack([i, i+nv, i+nv+1, i+1], -1).reshape(-1, 4)
    return pts, f, V.reshape(-1)

def flower(opt, seed=11):
    rng = np.random.default_rng(seed); o = opt["openness"]; S = opt["flower_size"]
    rad = math.radians
    #        count  L     W     phi0       phi1 closed->open           flare      cup   ruffle
    layers = [(5, 1.15, 0.58, rad(4),  rad(8 + 30*o),  rad(-18),        1.10, 0.060),
              (5, 1.62, 0.82, rad(8),  rad(14 + 52*o), rad(6),          0.95, 0.075),
              (6, 2.05, 0.98, rad(14), rad(20 + 78*o), rad(18),         0.80, 0.085),
              (6, 2.28, 1.02, rad(22), rad(28 + 104*o), rad(26),        0.70, 0.100)]
    V, F, T, n = [], [], [], 0
    for li, (c, L, W, p0, p1, fl, cup, ruf) in enumerate(layers):
        for k in range(c):
            p, f, t = petal(L*rng.uniform(0.9, 1.1), W*rng.uniform(0.9, 1.12), p0, p1*rng.uniform(0.86, 1.12), fl, cup, ruf, rng)
            an = 2*math.pi*(k + 0.5*(li % 2) + rng.uniform(-0.13, 0.13))/c
            c_, s_ = math.cos(an), math.sin(an)
            p = p @ np.array([[c_, s_, 0], [-s_, c_, 0], [0, 0, 1]])
            V.append(p); F.append(f+n); T.append(t); n += len(p)
    V = np.concatenate(V)*S; F = np.concatenate(F); T = np.concatenate(T)
    ax = Vector(opt["flower_axis"]).normalized()
    M = np.array(Vector((0, 0, 1)).rotation_difference(ax).to_matrix())
    V = V @ M.T + np.array(opt["flower_base"])
    me = bpy.data.meshes.new("flower"); me.from_pydata(V.tolist(), [], F.tolist()); me.update()
    me.polygons.foreach_set("use_smooth", [True]*len(me.polygons))
    return me, V, np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]), T

# ------------------------------------------------------------------ lines
def lines(name, segs, radius, mat, col):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = radius; cu.bevel_resolution = 1
    for pts in segs:
        sp = cu.splines.new("POLY"); sp.points.add(len(pts)-1)
        for q, p in zip(sp.points, pts): q.co = (*p, 1)
    ob = bpy.data.objects.new(name, cu); cu.materials.append(mat); col.objects.link(ob); return ob

def box_edges(opt, rng):
    a, b = np.array(opt["box_min"]), np.array(opt["box_max"])
    ctr = (a+b)/2; c, s = math.cos(math.radians(opt["box_rot"])), math.sin(math.radians(opt["box_rot"]))
    def tf(p): d = p-ctr; return np.array([d[0]*c-d[1]*s, d[0]*s+d[1]*c, d[2]]) + ctr
    corner = lambda i: np.array([b[k] if i >> k & 1 else a[k] for k in range(3)])
    broken = 0b101                                  # +x, -y (near), +z: where the flower comes out
    segs = []
    for i in range(8):
        for k in range(3):
            j = i | 1 << k
            if i == j: continue
            p, q = corner(i), corner(j)
            if broken in (i, j):
                if j == broken: p, q = q, p         # p is now the broken corner
                segs.append((tf(p + (q-p)*0.52), tf(q)))
                for t0, t1 in ((0.40, 0.47), (0.27, 0.31)):      # loose fragments drifting off
                    dr = rng.normal(size=3)*0.05 + (p-ctr)*0.05
                    segs.append((tf(p + (q-p)*t0 + dr), tf(p + (q-p)*t1 + dr*1.7)))
            else: segs.append((tf(p), tf(q)))
    return segs, [tf(corner(i)) for i in range(8)]

# ------------------------------------------------------------------ materials
def mat_grey(name, v, rough=0.6, transl=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; N, L = m.node_tree.nodes, m.node_tree.links
    b = N["Principled BSDF"]; b.inputs["Base Color"].default_value = (v, v, v, 1); b.inputs["Roughness"].default_value = rough
    if transl:
        t = N.new("ShaderNodeBsdfTranslucent"); t.inputs[0].default_value = (v, v, v, 1)
        mx = N.new("ShaderNodeMixShader"); mx.inputs[0].default_value = transl
        L.new(b.outputs[0], mx.inputs[1]); L.new(t.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], N["Material Output"].inputs[0])
    return m

def mat_emit(name, v, strength):
    m = bpy.data.materials.new(name); m.use_nodes = True; N = m.node_tree.nodes
    e = N.new("ShaderNodeEmission"); e.inputs[0].default_value = (v, v, v, 1); e.inputs[1].default_value = strength
    m.node_tree.links.new(e.outputs[0], N["Material Output"].inputs[0]); return m

def area(name, loc, target, size, power, col):
    l = bpy.data.lights.new(name, "AREA"); l.size = size; l.energy = power
    ob = bpy.data.objects.new(name, l); ob.location = loc
    ob.rotation_euler = (Vector(target)-Vector(loc)).to_track_quat("-Z", "Y").to_euler(); col.objects.link(ob)

# ------------------------------------------------------------------ scene
def build(key, args):
    opt = OPTIONS[key]; rng = np.random.default_rng(5)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    cols = {}
    for c in ("Head", "Flower", "Box", "Streaks", "Lights", "Helpers"):
        cols[c] = bpy.data.collections.new(c); sc.collection.children.link(cols[c])
    m_head, m_flow = mat_grey("Grey head", 0.22), mat_grey("Grey flower", 0.80, 0.55, 0.35)
    m_block, m_pb = mat_grey("Grey block", 0.50), mat_grey("Grey petal block", 0.72)
    m_line, m_streak, m_warm = mat_emit("Box line", 1, 0.34), mat_emit("Streak", 1, 0.45), mat_emit("The one block", 1, 1.6)

    # head, posed about the base of the skull
    me = head_mesh(); piv = Vector((0.35, 0, 0.5))
    pose = Matrix.Translation(piv) @ Euler((0, math.radians(-opt["head_tilt"]), math.radians(opt["head_yaw"]))).to_matrix().to_4x4() @ Matrix.Translation(-piv)
    me.transform(pose); me.update()
    v, t = mesh_arrays(me)
    inv = np.array(pose.inverted())
    local = lambda p: p @ inv[:3, :3].T + inv[:3, 3]
    base, ax = np.array(opt["flower_base"]), np.array(Vector(opt["flower_axis"]).normalized())

    def breakup(p):
        """0 = solid face, 1 = fully loose. Runs from the ear to the back of the skull."""
        q = local(p)
        s = q[:, 0]*0.90 + (q[:, 2]-1.15)*0.42
        return np.clip(smoothstep(-0.02, 0.92, s + 0.16*noise3(q, 3, 3.2)) * smoothstep(0.05, 0.75, q[:, 2]), 0, 1)
    def fade(p):                                   # neck dissolves downward into the dark
        q = local(p); return smoothstep(-0.85, 0.05, q[:, 2] - 0.30*q[:, 0] + 0.15*noise3(q, 8, 4))

    # solid core, only where nothing has come loose yet
    b_v, f_v = breakup(v), fade(v)
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
    kill = (b_v > 0.16) | (f_v < 0.55)
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(kill)[0]], context="VERTS")
    core = bpy.data.meshes.new("Head core"); bm.to_mesh(core); bm.free()
    core.polygons.foreach_set("use_smooth", [True]*len(core.polygons))
    core.materials.append(m_head); cols["Head"].objects.link(bpy.data.objects.new("Head core", core))

    cube = bpy.data.objects.new("Block", cube_mesh()); cube.data.materials.append(m_block)
    pcube = bpy.data.objects.new("Petal block", cube_mesh()); pcube.data.materials.append(m_pb)
    for o in (cube, pcube): cols["Helpers"].objects.link(o); o.hide_render = o.hide_viewport = True
    g_head, g_pet = block_group(cube), block_group(pcube)

    p, n = sample_surface(v, t, 190000, rng)
    q = local(p); br = breakup(p)
    sz = 0.019 + 0.025*smoothstep(-0.6, 0.35, q[:, 0]) + 0.034*br
    k = poisson(p, sz*1.12); p, n, br, sz = p[k], n[k], br[k], sz[k]
    fd = fade(p); keep = (rng.random(len(p)) < fd) & (rng.random(len(p)) > 0.45*br**2)
    p, n, br, sz, fd = p[keep], n[keep], br[keep], sz[keep], fd[keep]
    m = len(p); amt = br**2.2
    drift = n*0.45 + ax*0.95 + rng.normal(size=(m, 3))*0.38
    far = rng.random(m)**2.5
    p2 = p + drift*(amt*(0.10 + 1.0*far))[:, None] + n*(0.004 + 0.03*br*rng.random(m))[:, None]
    p2[:, 2] -= (1-fd)*rng.random(m)*0.18
    pull = (rng.random(m) < 0.55*amt) * rng.random(m)**0.8            # some blocks stream into the flower base
    goal = base + ax*0.25 + rng.normal(size=(m, 3))*0.20
    p2 = p2 + (goal - p2)*pull[:, None]
    one = np.array(pose @ Vector(opt["one"]))
    e = p2 - one; clear = (np.hypot(e[:, 0], e[:, 2]) < 0.17) & (br > 0.12)      # keep air around the one block
    p2[clear] += (e*np.array([1, 0, 1])/np.hypot(e[:, 0], e[:, 2])[:, None]*0.17)[clear]
    s3 = np.stack([sz, sz, sz*0.55], 1)*(1 - 0.45*amt*far)[:, None]
    s3 *= (1 + (rng.random(m)-0.5)*0.9*br)[:, None]
    ho = add_blocks("Head blocks", p2, n, s3, 0.03 + 2.6*amt + 0.8*(1-fd), g_head, cols["Head"], rng)

    # flower, lower petals covered in blocks that thin out
    fm, fv, ft, fT = flower(opt)
    fm.materials.append(m_flow); fo = bpy.data.objects.new("Flower", fm); cols["Flower"].objects.link(fo)
    low = np.ones(len(ft), bool)
    p, n = sample_surface(fv, ft[low], 110000, rng)
    dist = np.linalg.norm(p-base, axis=1)/(2.1*opt["flower_size"])
    gate = np.array(pose @ Vector((0.45, 0, 1.75)))
    near = np.linalg.norm((p-gate)*np.array([1, 0.35, 1]), axis=1)
    dist = np.minimum(dist, 0.10 + 1.0*smoothstep(0.55, 2.0, near))
    keep = rng.random(len(p)) < 1 - smoothstep(0.16, 0.72, dist + 0.12*noise3(p, 21, 3))
    p, n, dist = p[keep], n[keep], dist[keep]
    sz = 0.066 - 0.038*smoothstep(0.1, 0.65, dist)
    k = poisson(p, sz*1.15); p, n, sz, dist = p[k], n[k], sz[k], dist[k]
    add_blocks("Petal blocks", p + n*rng.choice([-0.018, 0.018], (len(p), 1)), n, np.stack([sz, sz, sz*0.55], 1),
               0.15 + 0.7*(1-dist), g_pet, cols["Flower"], rng)

    vl = local(v); m_lash = mat_grey("Lash", 0.01, 0.9); lash = []
    for side in (-1, 1):
        pts = []
        for y in np.linspace(0.165, 0.475, 24):
            z = 1.085 + 1.3*(y-0.32)**2
            near = (np.abs(vl[:, 1]-side*y) < 0.012) & (np.abs(vl[:, 2]-z) < 0.012) & (vl[:, 0] < -0.5)
            if near.any(): i = np.nonzero(near)[0][vl[near, 0].argmin()]; pts.append(v[i] + (v[i]-np.array(piv))*0.012)
        if len(pts) > 3: lash.append(pts)
    lines("Lash lines", lash, 0.011, m_lash, cols["Head"])

    # the one warm block (grey here, only brighter): in the gap where the head opens, near side
    one = Vector(one)
    ob = bpy.data.objects.new("The one block", cube_mesh()); ob.scale = (0.105,)*3; ob.location = one
    ob.rotation_euler = (0.5, 0.35, 0.6); ob.data.materials.append(m_warm); cols["Head"].objects.link(ob)

    fxz = fv[::9][:, [0, 2]]
    def on_petal(sg): return np.linalg.norm(fxz - (np.array(sg[0])+np.array(sg[1]))[[0, 2]]/2, axis=1).min() < 0.10
    segs, corners = box_edges(opt, rng)
    segs = [g for g in segs if np.linalg.norm(np.array(g[1])-np.array(g[0])) > 0.6 or not on_petal(g)]
    lines("Box", segs, 0.0075, m_line, cols["Box"])
    # a few streaks trailing from loose blocks
    loose = np.nonzero((amt > 0.35) & (far > 0.35))[0]
    st = []
    for i in rng.choice(loose, min(24, len(loose)), replace=False):
        d = ax + rng.normal(size=3)*0.10; st.append((p2[i], p2[i] - d*rng.uniform(0.5, 1.3)))
    st = [g for g in st if not on_petal(g)][:9]
    lines("Streaks", st, 0.003, m_streak, cols["Streaks"])

    # lights: soft key at the face, strong rim behind the flower, very little fill
    fc = base + ax*0.9*opt["flower_size"]
    area("Key", (-6.0, -2.6, 2.9), (-0.5, 0, 1.1), 2.2, 560, cols["Lights"])
    area("Rim", tuple(fc + np.array([2.6, 4.2, 2.6])), tuple(fc), 2.6, 720, cols["Lights"])
    area("Flower top", tuple(fc + np.array([-0.6, -3.8, 3.6])), tuple(fc), 2.4, 230, cols["Lights"])
    area("Fill", (3.5, -7, 0.5), (0.4, 0, 1.2), 5.0, 18, cols["Lights"])

    # world: near black with a faint haze behind the head
    w = bpy.data.worlds.new("World"); sc.world = w; w.use_nodes = True; N, L = w.node_tree.nodes, w.node_tree.links
    tc, mp, gr = N.new("ShaderNodeTexCoord"), N.new("ShaderNodeMapping"), N.new("ShaderNodeTexGradient")
    gr.gradient_type = "SPHERICAL"; mp.inputs["Location"].default_value = (-0.68, -0.70, 0); mp.inputs["Scale"].default_value = (1.45, 1.45, 0)
    rp = N.new("ShaderNodeValToRGB"); rp.color_ramp.elements[0].color = (0.0022,)*3+(1,); rp.color_ramp.elements[1].color = (0.013,)*3+(1,)
    L.new(tc.outputs["Window"], mp.inputs[0]); L.new(mp.outputs[0], gr.inputs[0]); L.new(gr.outputs[0], rp.inputs[0])
    L.new(rp.outputs[0], N["Background"].inputs[0])

    cd = bpy.data.cameras.new("Camera"); cam = bpy.data.objects.new("Camera", cd); sc.collection.objects.link(cam); sc.camera = cam
    tg, dr = Vector(opt["cam_target"]), Vector(opt["cam_dir"]).normalized()
    cam.location = tg + dr*opt["cam_dist"]; cam.rotation_euler = (-dr).to_track_quat("-Z", "Y").to_euler()
    cd.lens = opt["lens"]

    r = sc.render; r.resolution_x = r.resolution_y = args["res"]; r.engine = "CYCLES"
    import graphics_card as card_picker
    card_picker.use(sc); sc.cycles.samples = args["samples"]; sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "Standard"
    bpy.context.view_layer.update()

    # framing report, as fractions of the frame (0,0 = bottom left)
    def bb(pts):
        c = np.array([world_to_camera_view(sc, cam, Vector(q))[:2] for q in pts]); return c.min(0).round(2).tolist(), c.max(0).round(2).tolist()
    lv = local(v)
    print(f"[{key}] head  ", bb(v[lv[:, 2] > 0][::60])); print(f"[{key}] flower", bb(fv[::40]))
    print(f"[{key}] box   ", bb(corners)); print(f"[{key}] blocks", len(ho.data.vertices), "one", world_to_camera_view(sc, cam, one)[:2])

    if args["blend"]: bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, "renders", f"cp1_{opt['name']}.blend"))
    r.filepath = os.path.join(args["out"], f"cp1_{opt['name']}.png"); r.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)

if __name__ == "__main__":
    av = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
    get = lambda f, d: av[av.index(f)+1] if f in av else d
    args = dict(samples=int(get("--samples", 64)), res=int(get("--res", 800)), blend="--blend" in av,
                out=get("--out", os.path.join(ROOT, "renders")))
    for k in [a for a in av if a in OPTIONS] or list(OPTIONS): build(k, args)
