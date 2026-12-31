"""Shots 08 to 11 in one piece: the flower breaks, everything leaves, the same small heart is left in the silence.

  Blender -b --factory-startup -P scripts/break_clip.py -- --stills 0,1,4 --out DIR [--res 640] [--samples 12]
  ... --range 0,19.25     every frame (skips frames already on disk)      ... --check     how much of the heart the camera can see
  ... --push 1.5          how much the petals open on every kick of the song (0 = off)
  ... --blocks            the first version, with torn strips and cubes. Only kept so check_computer.py can compare with the Mac
Clip second 0 = song second 67.0. The drop (67.5) is at 0.5. T below counts from the drop.
"""
import bpy, sys, os, math, time
import numpy as np
from mathutils import Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp1_composition as C, bloom_scene as B, video_test as VT, risk_tests as R, heart as K, kicks as KD

BAR, HOLD, LEN = 1.875, 0.5, 19.25; DROP = 67.5; DRIFT = 66; NEAR = 6.5      # closer to the camera than NEAR, a petal does not look any bigger
CUT9, CUT10, QUIET = 3.75, 9.375, 15.0                  # after the drop: 71.25, 76.875 and 82.5 in the song
AX, ease = R.AX, R.ease; CORE = B.BASE + AX*0.52         # middle of the bud
_p = np.array([0, -1.0, 0]); _p = _p - (_p @ AX)*AX; _p /= np.linalg.norm(_p); SIDE = _p*0.93 + AX*0.36; SIDE /= np.linalg.norm(SIDE)
lerp = lambda a, b, x: a + (b-a)*x

def view(d):
    """Right and up of a camera that looks along d."""
    r = np.cross(d, [0, 0, 1.0]); r /= np.linalg.norm(r); return r, np.cross(r, d)

def on_screen(cam, P=None):
    """Where a point is in the picture: 0, 0 is the middle, 1 is the right or top edge."""
    cp, look, lens = cam[:3]; d = look-cp; d = d/np.linalg.norm(d); r, u = view(d); q = (CORE if P is None else P)-cp; h = 18/lens*(q @ d); return np.array([q @ r/h, q @ u/(h*9/16)])

def middle_shot(T):
    """Shot 09. The heart starts where shot 08 leaves it and ends where shot 10 begins, so neither cut makes it jump. The camera moves in slowly."""
    x = float(ease((T-CUT9)/(CUT10-CUT9))); d = lerp(np.array([-6.5, -1.2, 0.9]), np.array([-5.6, -3.2, 0.3]), x); d /= np.linalg.norm(d); far, lens = lerp(10.0, 5.2, x), lerp(38, 43, x); at = lerp(on_screen(camera_at(CUT9-0.01)), on_screen(camera_at(CUT10)), x)
    r, u = view(-d); h = 18/lens*far; return CORE + d*far, CORE - r*at[0]*h - u*at[1]*h*9/16, lens, 0.5

def camera_at(T, first=False):
    """position, look-at, lens, f-stop. first=True: shot 09 as in the first version"""
    if CUT9 <= T < CUT10 and not first: return middle_shot(T)
    if T < CUT9: return np.array(B.CAM_TARGET) + np.array([0, -1, 0.03])*B.CAM_DIST, np.array(B.CAM_TARGET) + np.array([-0.15, 0, 0.30]), 33, 0.45
    if T < CUT10: x = (T-CUT9)/(CUT10-CUT9); return CORE + lerp(np.array([-6.5, -1.2, 0.9]), np.array([-5.6, -3.2, 0.3]), x), CORE + lerp(np.array([0, -0.7, 0.1]), np.array([0, -1.15, -0.05]), x), 38, 0.5
    x = float(ease((T-CUT10)/(QUIET-0.3-CUT10))); return CORE + SIDE*lerp(5.4, 8.0, x), CORE, 60, 0.9      # shots 10 and 11 are one take that comes to rest

def build(push=0.0, blocks=False):
    """Only the flower and its petals. push: how much the petals open on each kick, 0 = not at all, 1 = soft.
    blocks=True: the first version, with torn strips that wear down to cubes."""
    hits = [(t-DROP, s) for t, s in KD.kicks(DROP-0.1, DROP+QUIET)] if push else []; LEAD = 0 if blocks else 1/R.FPS      # LEAD: the burst is already seen on the picture of the drop, not one later
    B.setup(); B.add_lights(); B.add_flower(); B.add_blocks(); B.add_one(); B.add_heart(); D = bpy.data.objects
    for n in ("Loose blocks", "Streaks", "The one block", "Flower"): D[n].hide_render = True
    bpy.data.lights["Warm light"].energy = 0
    for l in bpy.data.lights: D[l.name].visible_camera = False
    rng = np.random.default_rng(8); F = B.G["poses"][1]; V = R.pose(B.OPEN); me = B.G["flower"].data; nv = len(V); at0 = {k: VT.read(me, k) for k in ("petal_u", "petal_v", "petal_id", "rim", "layer", "tint")}
    N = np.empty(nv*3, np.float32); me2 = bpy.data.meshes.new("t"); me2.from_pydata(V.tolist(), [], F.tolist()); me2.vertex_normals.foreach_get("vector", N); N = N.reshape(-1, 3)
    F = F[at0["layer"][F[:, 0]] > 0.1]                                   # the heart takes the place of the innermost petals
    hob, heart = K.add(K.warm_petal(me.materials[0])); glow = hob.data.materials[0].node_tree.nodes["Inner light"].outputs[0]
    # torn strips along the petal's own grain
    pid = np.floor(at0["petal_id"]).astype(int); fc = lambda a: a[F].mean(1); fp = pid[F[:, 0]]; fu, fv = fc(at0["petal_u"]), fc(at0["petal_v"]); ctr = V[F].mean(1); sh = np.zeros(len(F), int); ns = 0; wob = 0.10*C.noise3(ctr, 31, 3.0) + 0.05*C.noise3(ctr, 32, 8.0)
    for k in np.unique(fp):
        s = fp == k; ly = at0["layer"][F[s][0, 0]]; m = int(9 + 12*ly) if blocks else int(12 + 16*ly)      # how many small petals one big petal becomes
        su, sv = rng.random(m), rng.random(m)**0.8
        sh[s] = ns + ((((fu[s]+wob[s])[:, None]-su)*2.6)**2 + (((fv[s]+wob[s]*0.7)[:, None]-sv)*1.25)**2).argmin(1); ns += m
    used, sh = np.unique(sh, return_inverse=True); ns = len(used)
    uq, inv = np.unique((sh[:, None]*nv + F).ravel(), return_inverse=True); vs, vo = uq//nv, uq % nv; F2 = inv.reshape(-1, 4); H = V[vo]; Nv = N[vo]
    sm = bpy.data.meshes.new("Torn petals"); sm.from_pydata(H.tolist(), [], F2.tolist()); sm.polygons.foreach_set("use_smooth", [True]*len(F2)); sm.materials.append(me.materials[0])
    for k, a in at0.items(): B.attr(sm, k, a[vo])
    B.attr(sm, "gone", np.zeros(len(H))); sm.normals_split_custom_set_from_vertices(Nv.tolist()); so = bpy.data.objects.new("Torn petals", sm); B.G["cols"]["Flower"].objects.link(so)
    ng, t_, I, out = B.group("Wear away", []); d = t_.n("GeometryNodeDeleteGeometry", domain="FACE"); t_.put(d.inputs[0], I["Geometry"]); c = t_.n("FunctionNodeCompare", operation="GREATER_THAN"); t_.put(c.inputs[0], t_.named("gone")); t_.put(c.inputs[1], 0.5); t_.put(d.inputs[1], c.outputs[0]); t_.put(out, d.outputs[0]); B.use_group(so, ng)
    cnt = np.bincount(vs, minlength=ns); avg = lambda a: np.stack([np.bincount(vs, a[:, i], ns)/cnt for i in range(3)], 1); cen, nrm = avg(H), avg(Nv)
    # everything bursts on the drop; then the current takes it away in waves that start on the bars
    r = np.linalg.norm(cen-CORE, axis=1); dirn = (cen-CORE)/r[:, None]; rel = np.maximum(0.02, 0.30*(r/r.max())**1.1 + rng.uniform(-0.06, 0.16, ns)); wave = rng.choice(6, ns, p=(.26, .10, .22, .12, .19, .11)); wait = np.maximum(0, wave*BAR + rng.uniform(-0.10, 0.45, ns) - rel*(wave > 0)); dur = rng.uniform(2.3, 4.2, ns)
    VT.ONE = CORE; ra, rb = VT.rush_paths(cen, rng); fling = dirn*rng.uniform(0.55, 1.25, ns)[:, None] + nrm*rng.normal(size=ns)[:, None]*0.18 + AX*0.25; ax = np.cross(nrm + rng.normal(size=(ns, 3))*0.3, dirn); ax /= np.linalg.norm(ax, axis=1)[:, None]; spin = rng.uniform(0.5, 1.7, ns)*rng.choice([-1, 1], ns)
    far = r/r.max(); lean = push*0.17*(0.25+0.75*far)*np.random.default_rng(3).uniform(0.75, 1.25, ns)      # own dice, so the break itself stays the same
    if not blocks:
        # the big petal opens round its base on the drop and a little on each kick, and carries its small petals with it
        own = np.random.default_rng(5); rel = rel*0.6; big = fp[np.unique(sh, return_index=True)[1]]; pv, pi_ = at0["petal_v"], pid; ids, bi = np.unique(big, return_inverse=True)
        foot, tip = (np.array([V[(pi_ == k) & c].mean(0) for k in ids]) for c in (pv < 0.15, pv > 0.85)); swap = np.linalg.norm(foot-B.BASE, axis=1) > np.linalg.norm(tip-B.BASE, axis=1); foot, tip = np.where(swap[:, None], tip, foot), np.where(swap[:, None], foot, tip)
        out_ = tip-CORE; out_ = out_ - (out_ @ AX)[:, None]*AX; hinge = np.cross(tip-foot, out_); hinge /= np.maximum(np.linalg.norm(hinge, axis=1), 1e-6)[:, None]; grain = (tip-foot)[bi]; foot, hinge = foot[bi], hinge[bi]; wide = own.uniform(0.16, 0.26, len(ids))[bi]; bend = push*0.05
        # they let go on the kicks, most of them early, and none is left when the song goes silent
        w_ = np.exp(-np.arange(21)/3.5) + 0.05; wait = np.maximum(0, own.choice(21, ns, p=w_/w_.sum())*KD.BEAT + own.uniform(-0.04, 0.16, ns) - rel); dur = own.uniform(1.4, 2.7, ns)
        # each torn piece turns into a small petal: smooth edge, narrow foot, round tip. Only after it lets go, so the whole flower is not changed
        ed = np.sort(np.concatenate([F2[:, [i, (i+1) % 4]] for i in range(4)]), axis=1); ed, c = np.unique(ed, axis=0, return_counts=True); ed = ed[c == 1]; S = H.copy(); deg = np.bincount(ed.ravel(), minlength=len(H)); rimv = deg > 0
        for _ in range(14):
            q = np.stack([np.bincount(ed[:, 0], S[ed[:, 1], i], len(H)) + np.bincount(ed[:, 1], S[ed[:, 0], i], len(H)) for i in range(3)], 1); S[rimv] = 0.5*S[rimv] + 0.5*q[rimv]/deg[rimv][:, None]
        start_ = np.searchsorted(vs, np.arange(ns)); L = S-cen[vs]; cov = np.add.reduceat(L[:, :, None]*L[:, None, :], start_, axis=0); e = np.linalg.eigh(cov)[1]; e1, e2 = e[:, :, 2], e[:, :, 1]; e1 = e1*np.where((e1*grain).sum(1) < 0, -1, 1)[:, None]
        x1, x2 = (L*e1[vs]).sum(1), (L*e2[vs]).sum(1); lo, hi = np.minimum.reduceat(x1, start_), np.maximum.reduceat(x1, start_); x = np.clip((x1-lo[vs])/np.maximum(hi-lo, 1e-6)[vs], 0, 1); thin = np.maximum(0.07, np.sin(np.pi*x**1.35)**0.6)
        shape = S + e2[vs]*(x2*(thin-1))[:, None] - H
        # shot 10: petals that already left come back after the cut as a slow drift past the heart. Fewer and fewer, the last one is out just before the silence
        some = np.random.default_rng(11); long_ = hi-lo; broad = np.maximum.reduceat(x2, start_)-np.minimum.reduceat(x2, start_); left_ = (np.maximum(0, CUT10-rel-wait)/dur)**1.9 > 1.02
        x3 = (L*e[:, :, 0][vs]).sum(1); curl = np.maximum.reduceat(x3, start_)-np.minimum.reduceat(x3, start_); whole = cnt - np.bincount(sh, minlength=ns) - np.bincount(vs[ed[:, 0]], minlength=ns)/2 == 1      # one flat piece with no hole
        pick = some.permutation(np.where(left_ & whole & (curl < 0.33*long_) & (long_ > 0.30) & (long_ < 0.85) & (broad > 0.30*long_))[0])[:DRIFT]; nd = len(pick); rt = np.cross(-SIDE, [0, 0, 1.0]); rt /= np.linalg.norm(rt); upw = np.cross(rt, -SIDE)
        out_at = CUT10 + 0.5 + (QUIET-0.15-CUT10-0.5)*((np.arange(nd)+0.5)/nd)**0.60; dist = np.array([np.linalg.norm(camera_at(x)[0]-CORE) for x in out_at]); Ts = np.linspace(CUT10, QUIET, 34); paths = np.full((nd, len(Ts), 3), 99.0); keep = []
        for j in range(nd):                              # of 60 possible ways past the heart, take the one that stays furthest from the other petals
            m = 60; dp = some.uniform(-3.0, 1.1, m); an = np.radians(some.uniform(12, 40, m)); g2 = np.stack([np.cos(an), np.sin(an)], 1); a2 = np.stack([-g2[:, 1], g2[:, 0]], 1); mi = some.choice([-1, 1], m)*(np.where(dp > -0.4, 0.80, 0.42) + 0.65*some.random(m)); sp = some.uniform(0.62, 1.05, m)
            hw = 0.30*(dist[j]-dp); fs_ = ((np.stack([hw, hw*9/16], 1) + 0.26 - mi[:, None]*a2)/g2).min(1); s_ = fs_[:, None] - sp[:, None]*(out_at[j]-Ts); pt = np.concatenate([g2[:, None]*s_[:, :, None] + (a2*mi[:, None])[:, None], np.broadcast_to(dp[:, None, None], (m, len(Ts), 1))], 2)
            gap = np.where(Ts < out_at[j], np.linalg.norm(pt[:, None]-paths[None, :max(j, 1)], axis=3), 99).min((1, 2)); k = int(gap.argmax()); paths[j] = np.where((Ts < out_at[j])[:, None], pt[k], 99.0); keep.append((dp[k], *g2[k], *a2[k], mi[k], sp[k], fs_[k]))
        keep = np.array(keep); deep, go, across, miss, speed, far_s = keep[:, 0], keep[:, 1:3], keep[:, 3:5], keep[:, 5], keep[:, 6], keep[:, 7]
        axis = some.normal(size=(nd, 3)); axis /= np.linalg.norm(axis, axis=1)[:, None]; a0, a1 = some.uniform(0, 6.28, nd), some.uniform(0.25, 0.65, nd)*some.choice([-1, 1], nd); which = np.full(ns, -1); which[pick] = np.arange(nd); dv = which[vs]; dm = dv >= 0; dj = dv[dm]
    def turn(Q, k, a):
        ca, sa = np.cos(a)[:, None], np.sin(a)[:, None]; return Q*ca + np.cross(k, Q)*sa + k*((Q*k).sum(1))[:, None]*(1-ca)
    def opened(P, s, T):
        """How far the opening of the big petal moves its pieces: a quick opening on the drop, and a small one on each kick."""
        a = wide*(1-math.exp(-max(T+LEAD, 0)/0.10)) + (bend*KD.swell(T - 0.015*far, hits)*float(1-ease((T-3.0)/(QUIET-3.5))) if hits else 0); R0 = P-foot[s]; return turn(R0, hinge[s], a[s]) - R0
    if not blocks:
        c9 = camera_at(CUT10-1e-4); d9 = (CORE-c9[0])/np.linalg.norm(CORE-c9[0]); r9, u9 = view(d9); near9 = np.linalg.norm(CORE-c9[0]); same = 18/c9[2]*(near9-deep)/(0.30*(np.linalg.norm(camera_at(CUT10)[0]-CORE)-deep)); free = np.maximum(CUT9, (rel+wait+dur*1.03)[pick]); di = np.where(dm)[0]
    def drifting(T):
        """The drifting petals: which points move, where they are, and which have left the picture. In shot 09 they already fly on the same lines as seen on the screen, so they carry over the cut to shot 10."""
        s = far_s - speed*(out_at-T) + (0.05*push*KD.swell(T, hits) if hits else 0); xy = go*s[:, None] + across*(miss + 0.07*np.sin(0.9*T + a0))[:, None]; big_ = np.full(nd, 0.80); before = T < CUT10
        if before: xy = xy*same[:, None]; big_ = 0.80*same*C.smoothstep(0, 0.9, T-free)
        x_, y_, z_ = (r9, u9, -d9) if before else (rt, upw, SIDE); c = CORE + xy[:, :1]*x_ + xy[:, 1:]*y_ + deep[:, None]*z_; m = (T >= free)[dj] if before else np.ones(len(dj), bool); j = dj[m]
        return di[m], c[j] + turn((H-cen[vs]+shape)[di[m]]*big_[j][:, None], axis[j], (a0 + a1*T)[j]), (T > out_at)[j]
    def round_camera(P, cp, look):
        """The current parts in front of the camera, so that no petal is cut off by the lens."""
        d = look-cp; d = d/np.linalg.norm(d); c = np.stack([np.add.reduceat(P[:, i], first) for i in range(3)], 1)/cnt[:, None] - cp; z = c @ d; side = c - z[:, None]*d; w_ = np.linalg.norm(side, axis=1)
        return side/np.maximum(w_, 1e-3)[:, None]*(np.maximum(0, 2.0-w_)*(1-C.smoothstep(1.2, 4.0, z)))[:, None]
    def move(P, s, T):
        op = 0 if blocks else opened(P, s, T); dt = np.maximum(0, T-rel[s]); q = (np.maximum(0, dt-wait[s])/dur[s])**1.9; a = spin[s]*(1.25*(1-np.exp(-dt/1.4)) + 0.16*dt + 0.8*q); Q = P-cen[s] if blocks else P-cen[s] + shape*ease(dt/0.55)[:, None]; k = ax[s]; ca, sa = np.cos(a)[:, None], np.sin(a)[:, None]
        Q = Q*ca + np.cross(k, Q)*sa + k*((Q*k).sum(1))[:, None]*(1-ca); jolt = dirn[s]*((0.13 if blocks else 0.26)*(r[s]/r.max())*(1-math.exp(-max(T+LEAD, 0)/0.07)))[:, None]; q1 = np.minimum(q, 1.3)
        out = cen[s] + Q + jolt + fling[s]*(1-np.exp(-dt/0.26) + 0.13*dt)[:, None] + ra[s]*(q1*q1)[:, None] + rb[s]*(2*q1*(1-q1))[:, None]
        if hits:                                         # each piece leans outward with the kick, the outer ones a moment later, so it travels through the flower like a breath
            k = KD.swell(T - 0.015*far, hits)*lean*float(1-ease((T-3.0)/(QUIET-3.5))); out = out + dirn[s]*(k[s]*(1-np.clip(q, 0, 1)))[:, None]
        return out + op, dt, q
    late = rng.random(ns)**0.8; wear = lambda P, s: 0.40 + 1.5*late[s] + wait[s]*0.85 + 1.3*np.clip(0.5 + 0.42*C.noise3(P, 41, 5.0) + 0.16*C.noise3(P, 42, 16.0), 0, 1); wv = wear(H, vs)
    if blocks:                                           # what the strips wear down to
        T3 = np.concatenate([F2[:, [0, 1, 2]], F2[:, [0, 2, 3]]]); a, b, c_ = (H[T3[:, i]] for i in range(3)); cr = np.cross(b-a, c_-a); ar = np.linalg.norm(cr, axis=1); i = rng.choice(len(T3), 90000, p=ar/ar.sum())
        r1, r2 = np.sqrt(rng.random(len(i))), rng.random(len(i)); W = np.stack([1-r1, r1*(1-r2), r1*r2], 1); p = (H[T3[i]]*W[:, :, None]).sum(1); sz = rng.uniform(0.032, 0.066, len(p)); k = C.poisson(p, sz*1.25); i, p, sz = i[k], p[k], sz[k]; bs = vs[T3[i, 0]]; wb = wear(p, bs); n = len(p)
        g = bpy.data.meshes.new("Break blocks"); g.from_pydata(p.tolist(), [], []); rot0 = np.array([B.frame(x) for x in cr[i]/(ar[i][:, None]+1e-12)]); tum = rng.normal(size=(n, 3))*1.2; sc_ = rng.normal(size=(n, 3))*0.40
        VT.attrs(g, rot=rot0, size=np.zeros((n, 3)), tint=np.clip(0.36 + 0.28*rng.normal(size=n), 0.03, 1)); bo = bpy.data.objects.new("Break blocks", g); B.G["cols"]["Loose blocks"].objects.link(bo)
        ng, t_, I, out = B.group("Break blocks", [("Instance", "NodeSocketObject")]); oi = t_.n("GeometryNodeObjectInfo"); t_.put(oi.inputs["Object"], I["Instance"]); e = t_.n("FunctionNodeEulerToRotation"); t_.put(e.inputs[0], t_.named("rot", "FLOAT_VECTOR"))
        ip = t_.n("GeometryNodeInstanceOnPoints"); t_.put(ip.inputs["Points"], I["Geometry"]); t_.put(ip.inputs["Instance"], oi.outputs["Geometry"]); t_.put(ip.inputs["Rotation"], e.outputs[0]); t_.put(ip.inputs["Scale"], t_.named("size", "FLOAT_VECTOR")); t_.put(out, ip.outputs[0]); B.use_group(bo, ng, Instance=D["Block"])
    cm = R.cam("Break camera", 33, 0.45); w = bpy.data.lights["Warm heart"]; wo = D["Warm heart"]; w.shadow_soft_size = 0.05; base = {l[0]: l[4] for l in B.LIGHTS}; final = dict(zip(("Key", "Rim", "Top", "Blue fill"), (.10, .16, .16, .35))); first = np.searchsorted(vs, np.arange(ns)); assert (np.diff(vs) >= 0).all()
    if blocks: room = 0.16 + 0.55*rng.random(n)**1.8
    def pic(P, cp):
        """Offset from the camera-to-heart line, as seen at the heart's distance, and depth along it (1 = at the heart)."""
        ray = CORE-cp; q = P-cp; s = q @ ray/(ray @ ray); return (q-s[:, None]*ray)/np.maximum(s, 0.05)[:, None], s
    def strips_aside(P, cp, need):
        o, s = pic(P, cp); dd = np.where((s > 0.05) & (s < 1.02), np.linalg.norm(o, axis=1), 9); near = np.minimum.reduceat(dd, first); m = np.stack([np.add.reduceat(o[:, i], first) for i in range(3)], 1)/cnt[:, None]; u = m/np.maximum(np.linalg.norm(m, axis=1), 1e-3)[:, None]
        reach = np.minimum.reduceat((o*u[vs]).sum(1), first); depth = np.clip(np.add.reduceat(s, first)/cnt, 0.05, 1.3); return u*(C.smoothstep(0, 1, (need*2-near)/need)*np.maximum(0, need-reach)*depth)[:, None]
    def setv(m, co, **kw):
        m.vertices.foreach_set("co", co.astype(np.float32).ravel())
        for k, x in kw.items(): m.attributes[k].data.foreach_set("vector" if x.ndim == 2 else "value", x.astype(np.float32).ravel())
        m.update()
    st = {}
    def at(t):
        T = t-HOLD; cp, look, lens, fs = camera_at(T, blocks); cm.data.lens = lens; cm.data.dof.aperture_fstop = fs; R.aim(cm, cp, look, float(np.linalg.norm(CORE-cp)))
        P, dt, q = move(H, vs, T)
        if not blocks and T >= CUT9: di_, P_, done = drifting(T); P[di_] = P_; q[di_] = np.where(done, 9.0, 0.0)
        P = P + strips_aside(P, cp, 0.50)[vs]*ease(dt/0.30)[:, None]
        if not blocks:
            P = P + round_camera(P, cp, look)[vs]; mid = (np.stack([np.add.reduceat(P[:, i], first) for i in range(3)], 1)/cnt[:, None])[vs]; P = mid + (P-mid)*(np.clip(np.linalg.norm(mid-cp, axis=1)/NEAR, 0.12, 1)*(1-C.smoothstep(0.80, 1.02, q)))[:, None]      # never huge in front of the camera, and small at the end of the way
        gone = ((dt > wv) if blocks else False) | (q > 1.02) | (np.linalg.norm(P-cp, axis=1) < 0.9); setv(sm, P, gone=gone.astype(float)); shown = 0
        if blocks:
            Q, db, qb = move(p, bs, T); u = np.maximum(0, db-wb+0.10); Q = Q + sc_*(1-np.exp(-u/1.4))[:, None]*0.9; o, s = pic(Q, cp); dd = np.linalg.norm(o, axis=1); front = (s > 0.05)*(1-C.smoothstep(1.0, 1.25, s)); Q = Q + o*(np.maximum(0, room + 0.22 - dd)*front*np.clip(s, 0.05, 1.3)/np.maximum(dd, 1e-3))[:, None]
            grow = np.clip(u/0.16, 0, 1)*(qb < 1.02)*(np.linalg.norm(Q-cp, axis=1) > 0.5); setv(g, Q, rot=rot0 + tum*(u/(1+0.12*u))[:, None], size=np.stack([sz, sz, sz*0.6], 1)*grow[:, None]); shown = int((grow > 0).sum())
        o_ = lerp(1.0, 0.18, float(ease((T-0.4)/(QUIET-2.4)))) if T > 0 else 1.0; heart(o_); x = max(0.0, T); pulse = KD.flash(T, 0.8); calm = float(ease((T-3.0)/(QUIET-3.5))); beat = float(KD.swell(T, hits))*(1-calm)      # a little more light from behind, never on the heart
        for nm, e0 in base.items(): bpy.data.lights[nm].energy = e0*(1 + 0.2*pulse + (0.10*push*beat if nm == "Rim" else 0))*math.exp(lerp(0, math.log(final[nm]), calm))
        w.energy = lerp(20, 14, calm) + 45*pulse; wo.location = Vector(lerp(np.array(R.HEART), B.BASE + AX*0.42, float(ease((1-o_)/0.8)))); glow.default_value = lerp(0.35, 0.60, float(ease((1-o_)/0.8))); st.update(P=P, gone=gone, F=F2, heart=hob, cp=cp, left=int((~gone).sum()), blocks=shown)
    if not blocks: st["parts"] = dict(H=H, vs=vs, vo=vo, F=F2, cen=cen, cnt=cnt, first=first, shape=shape, axes=np.stack([e1, e2, e[:, :, 0]], 1), nice=whole & (curl < 0.33*long_) & (long_ > 0.30) & (long_ < 0.85) & (broad > 0.30*long_), big=big, layer=at0["layer"][vo][first], dirn=dirn, far=far, mesh=sm, heart=heart, glow=glow, cam=cm, base=base, final=final)      # for picture_story.py, not used here
    return at, st

def seen(st):
    """Share of the heart's outline, from the camera, that no torn petal covers."""
    from mathutils.bvhtree import BVHTree
    m = st["heart"].data; a = np.empty(len(m.vertices)*3, np.float32); m.vertices.foreach_get("co", a); hv = a.reshape(-1, 3); q = np.empty(len(m.polygons)*4, np.int32); m.polygons.foreach_get("vertices", q)
    cp = Vector(st["cp"]); keep = ~st["gone"][st["F"]].any(1); hb = BVHTree.FromPolygons(hv.tolist(), q.reshape(-1, 4).tolist()); pb = BVHTree.FromPolygons(st["P"].tolist(), st["F"][keep].tolist()) if keep.any() else None; hit = ok = 0
    for x in hv[::151]:
        d = (Vector(x.tolist())-cp).normalized(); h = hb.ray_cast(cp, d)[3]
        if h is None: continue
        hit += 1; p = pb.ray_cast(cp, d)[3] if pb else None; ok += p is None or p > h
    return ok/max(hit, 1)

if __name__ == "__main__" and "--" in sys.argv:
    av = sys.argv[sys.argv.index("--")+1:]; get = lambda f, d: av[av.index(f)+1] if f in av else d
    at, st = build(float(get("--push", 0 if "--blocks" in av else 1.5)), "--blocks" in av); VT.look(int(get("--res", 640)), int(get("--samples", 12))); sc = bpy.context.scene; sc.render.fps = R.FPS; D = bpy.data.objects; D["Torn petals"].pass_index = D["Small heart"].pass_index = 1; B.slider("Grain", 0.6)
    if "--blocks" in av: D["Break blocks"].pass_index = 2
    if "--check" in av:
        for t in np.arange(*map(float, get("--check", "0,16,0.5").split(","))): at(t); print(f"[check] {t:5.2f}s heart seen {seen(st)*100:3.0f}%  petals left {st['left']/len(st['P'])*100:3.0f}%  blocks {st['blocks']}", flush=True)
        sys.exit()
    out = get("--out", "/tmp/x"); os.makedirs(out, exist_ok=True); last = None
    if "--range" in av: a, b = map(float, get("--range", "").split(",")); fr = [f for f in range(round(a*R.FPS), round(b*R.FPS)) if not os.path.exists(f"{out}/f{f:04d}.png")]
    else: fr = [round(float(x)*R.FPS) for x in get("--stills", "0").split(",")]
    for f in fr:
        t0 = time.time(); sc.frame_set(f); at(f/R.FPS); sc.render.filepath = f"{out}/f{f:04d}.png"; bpy.ops.render.render(write_still=True); b = R.brightness(sc.render.filepath)
        if b < 0.004: os.remove(sc.render.filepath); print("[risk] BLACK FRAME dropped", f, flush=True); os._exit(3)
        print(f"[break] frame {f} {time.time()-t0:.1f}s light {b:.3f}", flush=True)
