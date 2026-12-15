"""Same hash, same mesh: end-to-end test of hash-consistent meshing (guide Part 17).

Builds a GDS in which the 10 ICCAD 2013 M1 clips are placed many times at scattered, odd-nm
positions (some straddling quadkey leaf-tile boundaries), plus rotated/mirrored copies and one copy
with a single polygon moved by 1 nm. Loads it through the layout database (bbo.open), then:

  A  meshes EVERY target independently (no reuse) and checks that all targets with the same
     context hash got the same mesh fingerprint;
  B  for every class with 2+ members, compares two members node for node (canonical nodes,
     triangles, flags) and checks that their chip coordinates differ by exactly the translation;
  C  runs the layout with 1, 3 and 8 threads and shuffled work orders and checks identical results;
  D  runs the exact mesh checks (positive triangles, conforming edges, area sums) on one member
     of every class;
  E  with fold_orient=True, checks rotated/mirrored copies share the hash of the original and that
     their mesh in chip coordinates is exactly the original mesh, rotated/mirrored;
  F  checks the 1 nm perturbation changes the hash (and mesh) of exactly the targets whose window
     sees the moved polygon, and of no others;
  G  puts every target's mesh on the chip and checks that together they form one mesh: no directed
     edge appears twice, every edge between two territories is matched by the neighbour's mesh, and
     the triangle area equals the area of the union of the territories (no overlap, no gap);
  H  the "ambit" case: a small target with a long neighbour entering its window, the neighbour short
     in one layout and 5 um long in the other: the target's mesh is identical, and so is every
     triangle of the neighbour's mesh whose centroid lies within face_dist (100 nm) of the target.

Run:  python tests/test_mesh_hash.py [out_dir]     (needs the built bbo package on sys.path)
"""
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import bbo  # noqa: E402
import bbo.mesh as bm  # noqa: E402
from bbo.synth import W, read_glp, RAW_DIR  # noqa: E402

HALO = 200          # territory mode needs halo >= 2 * own_dist (80 nm)
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/bbo-mesh-test"
os.makedirs(OUT, exist_ok=True)
fails = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


# ------------------------------------------------------------------ layout
clips = [read_glp(os.path.join(RAW_DIR, f"M1_test{k + 1}.glp")) for k in range(10)]
rng = random.Random(2026)
TILE = 16384           # quadkey leaf tile size used below to place copies across tile boundaries
places = []            # (clip, x, y, mirror, angle)
for k in range(10):
    for j in range(6):
        gx, gy = (k * 6 + j) % 12, (k * 6 + j) // 12
        x, y = 6000 * gx + rng.randrange(0, 1999) * 2 + 1, 6000 * gy + rng.randrange(0, 1999) * 2 + 1
        if j == 5:     # straddle a leaf tile corner
            x, y = TILE * (k + 1) - 503 + 2 * k, TILE * 3 - 497
        places.append((k, x, y, False, 0))
rot_places = [(0, 90000 + 7000 * i, 3001, m, a) for i, (m, a) in enumerate([(False, 90), (False, 180), (False, 270), (True, 0), (True, 90)])]
rot_places += [(3, 90000 + 7000 * i, 12001, m, a) for i, (m, a) in enumerate([(False, 90), (True, 0), (True, 270)])]
PERT_AT = (130001, 3001)          # clip 0 written flat with polygon 4 moved +1 nm in x
PERT_POLY = 4
REF_AT = places[0][1:3]           # an unrotated, unperturbed copy of clip 0

gds = os.path.join(OUT, "mesh_hash_test.gds")
with open(gds, "wb") as f:
    w = W(f); w.begin("MESHTEST")
    for k in range(10):
        w.cell(f"CLIP{k + 1}")
        for p in clips[k]:
            w.poly(1, p)
        w.endcell()
    w.cell("TOP")
    for k, x, y, m, a in places + rot_places:
        w.sref(f"CLIP{k + 1}", x, y, mirror=m, angle=a)
    for i, p in enumerate(clips[0]):
        dx = 1 if i == PERT_POLY else 0
        w.poly(1, [(x + PERT_AT[0] + dx, y + PERT_AT[1]) for x, y in p])
    w.endcell(); w.end()

dbpath = os.path.join(OUT, "mesh_hash_test.bbo")
bbo.build(gds, dbpath)
L = bbo.open(dbpath)
info = L.info
leaf = 2 ** (info["log2s"] - info["leaf_level"])
print(f"layout: {info['n_poly']} polygons, leaf tile {leaf} dbu, dbu {info['dbu_m']} m")
_, off, xy, _, _, _ = L.query(*info["bbox"])


def leaf_key(x, y):
    return bbo.quadkey(info["leaf_level"], (x - info["x0"]) // leaf, (y - info["y0"]) // leaf)


# ------------------------------------------------------------------ A: every target meshed independently
t = time.perf_counter()
A = bm.mesh_layout(L, layer=0, threads=4, reuse=False, halo=HALO)
tA = time.perf_counter() - t
check(A["error"] == "", f"A: all {len(A['target'])} targets hashed and meshed without error ({tA:.2f} s, 4 threads) {A['error']}")
cls = A["cls"]
n_cls = int(A["n_classes"])
sizes = np.bincount(cls, minlength=n_cls)
multi = np.nonzero(sizes >= 2)[0]
bad = [c for c in multi if len({(A["f0"][i], A["f1"][i]) for i in np.nonzero(cls == c)[0]}) != 1]
tiles_per_class = [len({leaf_key(A["ax"][i], A["ay"][i]) for i in np.nonzero(cls == c)[0]}) for c in multi]
check(len(bad) == 0, f"A: {len(multi)} classes with 2+ members ({int(sizes[multi].sum())} targets): same hash -> same mesh fingerprint in every one; members of a class sit in up to {max(tiles_per_class)} different leaf tiles")
fp = {}
for i in range(len(cls)):
    fp.setdefault((A["f0"][i], A["f1"][i]), set()).add((A["h0"][i], A["h1"][i]))
shared = sum(1 for v in fp.values() if len(v) > 1)
print(f"   {len(fp)} distinct meshes for {n_cls} hashes: {shared} meshes serve 2+ hashes (windows that differ only where the "
      "territory and size field do not look; a hash is a sufficient condition for an equal mesh, not a necessary one)")

# ------------------------------------------------------------------ B: node-for-node comparison
nb_ok, nb_pairs, nodes_total = True, 0, 0
for c in multi:
    mem = np.nonzero(cls == c)[0]
    i, j = mem[0], mem[-1]
    mi, mj = bm.mesh_target(L, A["target"][i], halo=HALO), bm.mesh_target(L, A["target"][j], halo=HALO)
    same = (np.array_equal(mi["nodes"], mj["nodes"]) and np.array_equal(mi["tris"], mj["tris"])
            and np.array_equal(mi["owned"], mj["owned"]) and np.array_equal(mi["tri_material"], mj["tri_material"]))
    if mi["orient"] == mj["orient"] == 0:
        d = (mj["nodes_chip"] - np.array(mj["anchor"])) - (mi["nodes_chip"] - np.array(mi["anchor"]))
        same = same and not np.any(d)
    nb_ok &= same
    nb_pairs += 1
    nodes_total += len(mi["nodes"])
check(nb_ok, f"B: {nb_pairs} member pairs identical node for node ({nodes_total} nodes compared); chip coordinates differ by exactly the anchor translation")

# ------------------------------------------------------------------ C: threads and work order
runs = [bm.mesh_layout(L, layer=0, threads=th, reuse=False, seed=sd, halo=HALO) for th, sd in [(1, 0), (8, 99), (3, 7)]]
keys = ["target", "h0", "h1", "cls", "rep", "f0", "f1", "n_nodes", "n_tris"]
check(all(all(np.array_equal(r[k], A[k]) for k in keys) for r in runs), "C: identical hashes, classes and mesh fingerprints with 1, 3, 4 and 8 threads and shuffled work orders")
R = bm.mesh_layout(L, layer=0, threads=8, reuse=True, seed=5, halo=HALO)
check(np.array_equal(R["f0"], A["f0"]) and np.array_equal(R["f1"], A["f1"]),
      f"C: reuse mode (mesh {int(R['meshed'].sum())} of {len(R['target'])} targets, stamp the rest) gives the same meshes as meshing every target")

# ------------------------------------------------------------------ D: exact mesh checks on every class
def min_angles(m):
    p = m["nodes"].astype(float); T = m["tris"]; a, b, c = p[T[:, 0]], p[T[:, 1]], p[T[:, 2]]; out = []
    for P, Q, R in ((a, b, c), (b, c, a), (c, a, b)):
        u, v = Q - P, R - P
        out.append(np.degrees(np.arctan2(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), (u * v).sum(1))))
    return np.min(out, 0)


msgs, amin, nn, nt, aown, a5 = [], 180.0, [], [], 180.0, []
for c in range(n_cls):
    i = np.nonzero(cls == c)[0][0]
    m = bm.mesh_target(L, A["target"][i], halo=HALO)
    if m["check"]:
        msgs.append((int(A["target"][i]), m["check"]))
    amin = min(amin, m["min_angle_deg"]); nn.append(len(m["nodes"])); nt.append(len(m["tris"]))
    ang = min_angles(m); own = m["owned"][m["tris"]].any(1)
    aown = min(aown, float(ang[own].min())); a5.append(float(np.percentile(ang, 1)))
check(not msgs, f"D: exact checks pass on all {n_cls} class meshes (positive triangles, conforming edges, triangle areas sum exactly to window and polygon areas) {msgs[:3]}")
print(f"   mesh size: nodes {min(nn)}..{max(nn)} (median {int(np.median(nn))}), triangles {min(nt)}..{max(nt)}")
print(f"   smallest angle: {amin:.1f} deg anywhere (thin neighbour slivers cut by the window), {aown:.1f} deg in triangles touching the target's own nodes; 1st percentile per mesh >= {min(a5):.1f} deg")

# ------------------------------------------------------------------ E: rotations and mirrors (fold_orient)
F = bm.mesh_layout(L, layer=0, threads=4, reuse=False, halo=HALO, fold_orient=True)
check(F["error"] == "", "E: fold_orient run without error")


def gds_xform(px, py, mirror, angle):   # GDS: mirror about x axis, then rotate
    if mirror:
        py = -py
    a = int(angle) % 360
    return {0: (px, py), 90: (-py, px), 180: (-px, -py), 270: (py, -px)}[a]


# polygon index -> (instance origin, transform): recover from vertex positions
def poly_bbox(i):
    v = xy[off[i]:off[i + 1]]
    return v.min(0), v.max(0)


tot, ok_hash, ok_geom, no_fold_diff, via_sym = 0, 0, 0, 0, 0
idx_of = {int(t): n for n, t in enumerate(F["target"])}
for k, X, Y, mir, ang in rot_places:
    # targets of this instance: polygons whose bbox lies inside the transformed clip bbox
    cl = np.concatenate([np.array(p) for p in clips[k]])
    corners = np.array([gds_xform(x, y, mir, ang) for x, y in [cl.min(0), cl.max(0), (cl.min(0)[0], cl.max(0)[1]), (cl.max(0)[0], cl.min(0)[1])]]) + (X, Y)
    lo, hi = corners.min(0), corners.max(0)
    ref = [p for p in places if p[0] == k][0]
    for pi_, p in enumerate(clips[k]):
        q = np.array([gds_xform(x, y, mir, ang) for x, y in p]) + (X, Y)
        r = np.array(p) + ref[1:3]
        # find database indices of the rotated polygon and of the reference polygon
        ti = [i for i in range(len(off) - 1) if np.array_equal(poly_bbox(i)[0], q.min(0)) and np.array_equal(poly_bbox(i)[1], q.max(0))][0]
        ri = [i for i in range(len(off) - 1) if np.array_equal(poly_bbox(i)[0], r.min(0)) and np.array_equal(poly_bbox(i)[1], r.max(0))][0]
        a, b = idx_of[ti], idx_of[ri]
        tot += 1
        same_hash = F["h0"][a] == F["h0"][b] and F["h1"][a] == F["h1"][b]
        ok_hash += same_hash
        no_fold_diff += not (A["h0"][a] == A["h0"][b] and A["h1"][a] == A["h1"][b])
        mt, mr = bm.mesh_target(L, ti, halo=HALO, fold_orient=True), bm.mesh_target(L, ri, halo=HALO, fold_orient=True)
        # map the reference mesh (nodes, triangles, labels) into the copy and compare exactly. For a
        # window that is itself symmetric the canonical frame is chosen by a fixed tie-break, so the
        # copy may receive the reference mesh through an equivalent symmetry of the pattern: accept
        # any of the 8 transforms, report how many needed one other than the instance transform.
        def tri_set(m, pts):
            return {(tuple(sorted(map(tuple, pts[t]))), int(l)) for t, l in zip(m["tris"], m["tri_material"])}
        target_set = tri_set(mt, mt["nodes_chip"])
        loc = mr["nodes_chip"] - np.array(ref[1:3])
        hit = None
        for gm, ga in [(mir, ang)] + [(gm, ga) for gm in (False, True) for ga in (0, 90, 180, 270) if (gm, ga) != (mir, ang)]:
            mp = np.array([gds_xform(x, y, gm, ga) for x, y in loc])
            mp = mp - mp.min(0) + mt["nodes_chip"].min(0)
            if tri_set(mr, mp) == target_set:
                hit = (gm, ga); break
        good = same_hash and hit is not None and mt["fingerprint"] == mr["fingerprint"]
        ok_geom += good
        via_sym += good and hit != (mir, ang)
check(ok_hash == tot, f"E: {ok_hash}/{tot} targets in 8 rotated/mirrored copies share the hash of the unrotated target (fold_orient=True)")
check(ok_geom == tot, f"E: {ok_geom}/{tot} of their meshes, in chip coordinates, are exactly the reference mesh (nodes, triangles, labels) rotated/mirrored; {via_sym} of them through an equivalent symmetry because their window is itself symmetric")
print(f"   without fold_orient, {no_fold_diff}/{tot} of those targets get a different hash (expected for asymmetric patterns)")

# ------------------------------------------------------------------ F: 1 nm perturbation
moved = np.array(clips[0][PERT_POLY]) + PERT_AT + (1, 0)
mlo, mhi = moved.min(0), moved.max(0)
changed_ok, kept_ok, n_changed, n_kept, n_mesh_changed, own_changed = True, True, 0, 0, 0, False
for pi_, p in enumerate(clips[0]):
    q = np.array(p) + PERT_AT + ((1, 0) if pi_ == PERT_POLY else (0, 0))
    r = np.array(p) + REF_AT
    ti = [i for i in range(len(off) - 1) if np.array_equal(poly_bbox(i)[0], q.min(0)) and np.array_equal(poly_bbox(i)[1], q.max(0))][0]
    ri = [i for i in range(len(off) - 1) if np.array_equal(poly_bbox(i)[0], r.min(0)) and np.array_equal(poly_bbox(i)[1], r.max(0))][0]
    a, b = idx_of[ti], idx_of[ri]
    tlo, thi = q.min(0) - HALO, q.max(0) + HALO
    sees = pi_ == PERT_POLY or not (mhi[0] < tlo[0] or mlo[0] > thi[0] or mhi[1] < tlo[1] or mlo[1] > thi[1])
    same_h = A["h0"][a] == A["h0"][b] and A["h1"][a] == A["h1"][b]
    same_f = A["f0"][a] == A["f0"][b] and A["f1"][a] == A["f1"][b]
    if sees:
        n_changed += 1; changed_ok &= not same_h; n_mesh_changed += not same_f
        if pi_ == PERT_POLY:
            own_changed = not same_f
    else:
        n_kept += 1; kept_ok &= same_h and same_f
check(changed_ok and kept_ok, f"F: moving one polygon by 1 nm changes the hash of the {n_changed} targets whose window sees it, and neither hash nor mesh of the other {n_kept}")
check(own_changed, f"F: the moved polygon's own mesh changes; {n_mesh_changed} of the {n_changed} targets that see it get a different mesh (the rest only see it beyond their territory)")


# ------------------------------------------------------------------ G: one conforming mesh over the chip
import collections  # noqa: E402
E = collections.Counter()
tri_area2, doms, n_tri = 0, [], 0
ties = 0
for k in range(len(A["target"])):
    m = bm.mesh_target(L, A["target"][k], halo=HALO)
    ties += m["n_ties"]
    q = m["q"]
    X = np.rint(m["nodes_chip"] * q).astype(np.int64)        # exact: chip coordinates on the 1/q grid
    T = m["tris"]
    p0, p1, p2 = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
    tri_area2 += int(np.sum((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])))
    n_tri += len(T)
    for a, b in ((p0, p1), (p1, p2), (p2, p0)):
        for e in zip(map(tuple, a), map(tuple, b)):
            E[e] += 1
    # territory outline in chip coordinates (same transform as the nodes)
    inv = [0, 3, 2, 1, 4, 5, 6, 7][m["orient"]]
    for Lp in m["domain"]:
        pts = []
        for x, y in Lp:
            x, y = x + m["shift"][0] * q, y + m["shift"][1] * q
            xx, yy = {0: (x, y), 1: (-y, x), 2: (-x, -y), 3: (y, -x)}[inv & 3]
            if inv >= 4:
                xx = -xx
            pts.append((m["anchor"][0] * q + xx, m["anchor"][1] * q + yy))
        doms.append(pts)
dup = sum(1 for v in E.values() if v > 1)
unmatched = [e for e in E if (e[1], e[0]) not in E]
check(dup == 0, f"G: {n_tri:,} triangles from {len(A['target'])} target meshes placed on the chip: no directed edge appears twice (no overlapping triangles along any border)")
check(ties == 0, f"G: no exact ties while building territories ({ties})")
try:
    import shapely.geometry as sgeo
    import shapely.ops as sops
    U = sops.unary_union([sgeo.Polygon(d) for d in doms])
    bnd = U.boundary
    off_b = [e for e in unmatched if bnd.distance(sgeo.Point((e[0][0] + e[1][0]) / 2, (e[0][1] + e[1][1]) / 2)) > 1e-9]
    check(len(off_b) == 0, f"G: every border between two targets is matched edge for edge by the neighbour ({len(unmatched):,} unmatched edges, all on the outer edge of the meshed area)")
    check(abs(U.area * 2 - tri_area2) < 1e-6, f"G: triangle area = area of the union of all territories ({tri_area2 / 2 / 16:,.0f} nm2): no overlap and no gap")
except ImportError:
    print("SKIP G: shapely not installed (pip install shapely) for the union-area and outer-edge checks")

# ------------------------------------------------------------------ H: ambit case (long neighbour)
S_ = [(200, 300), (500, 300), (500, 340), (200, 340)]
def bar_(x0, y0=200, x1=350):
    return [(x0, y0), (x1, y0), (x1, y0 + 40), (x0, y0 + 40)]


def near_tris(m, box, r):
    X = np.rint(m["nodes_chip"] * m["q"]).astype(np.int64)
    q_ = m["q"]
    out = set()
    for t in m["tris"]:
        p = X[t]
        c3 = p.sum(0)   # 3 x centroid
        gx = max(box[0] * q_ * 3 - c3[0], c3[0] - box[2] * q_ * 3, 0)
        gy = max(box[1] * q_ * 3 - c3[1], c3[1] - box[3] * q_ * 3, 0)
        if max(gx, gy) < r * q_ * 3:   # centroid closer than r (L-inf) to the target's box
            out.add(tuple(sorted(map(tuple, p))))
    return out


h_ok, h_cases = True, 0
for y0, x1 in ((200, 350), (190, 420), (380, 300)):          # below, below-overlapping, above the target
    ms, mb = [], []
    for x0 in (-150, -5000):
        P = [S_, bar_(x0, y0, x1)]
        ms.append(bm.mesh_polygons(P, 0, halo=HALO)); mb.append(bm.mesh_polygons(P, 1, halo=HALO))
    same_t = ms[0]["hash"] == ms[1]["hash"] and ms[0]["fingerprint"] == ms[1]["fingerprint"]
    a, b = near_tris(mb[0], (200, 300, 500, 340), 100), near_tris(mb[1], (200, 300, 500, 340), 100)
    h_ok &= same_t and a == b and len(a) > 0 and mb[0]["hash"] != mb[1]["hash"]
    h_cases += 1
    print(f"   ambit case {h_cases}: target same mesh {same_t}; neighbour (different hash) triangles within 100 nm of the target: {len(a)} vs {len(b)}, identical {len(a & b)}")
check(h_ok, f"H: in {h_cases} ambit cases the target's mesh and the long neighbour's mesh within 100 nm of the target are identical whether the neighbour is 0.5 or 5 um long")

# ------------------------------------------------------------------ summary
summary = {
    "polygons": int(info["n_poly"]), "targets": int(len(A["target"])), "classes": n_cls,
    "classes_with_2plus": int(len(multi)), "halo_dbu": HALO,
    "time_all_targets_4threads_s": round(tA, 3), "t_context_s": round(float(A["t_context"]), 3), "t_mesh_s": round(float(A["t_mesh"]), 3),
    "nodes_min_med_max": [int(min(nn)), int(np.median(nn)), int(max(nn))], "min_angle_deg": round(amin, 1), "min_angle_owned_deg": round(aown, 1),
    "failures": fails,
}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(summary))
print("ALL PASSED" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
