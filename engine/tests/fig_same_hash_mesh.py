"""Figure: the same context hash at two chip locations gives the same mesh.
Run after tests/test_mesh_hash.py (uses its .bbo).   python tests/fig_same_hash_mesh.py [out_dir]"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import bbo  # noqa: E402
import bbo.mesh as bm  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/bbo-mesh-test"
L = bbo.open(os.path.join("/tmp/bbo-mesh-test", "mesh_hash_test.bbo"))
info = L.info
leaf = 2 ** (info["log2s"] - info["leaf_level"])
R = bm.mesh_layout(L, layer=0, threads=4, reuse=False)
# pick the class with most members whose target has a neighbour, take the two members farthest apart
cls, n = np.unique(R["cls"], return_counts=True)
best = None
for c in cls[np.argsort(-n)]:
    mem = np.nonzero(R["cls"] == c)[0]
    m0 = bm.mesh_target(L, R["target"][mem[0]])
    if len(m0["loops"]) >= 3 and R["orient"][mem[0]] == 0:
        d = [(abs(R["ax"][i] - R["ax"][j]) + abs(R["ay"][i] - R["ay"][j]), i, j) for i in mem for j in mem]
        best = max(d)
        break
_, i, j = best
mi, mj = bm.mesh_target(L, R["target"][i]), bm.mesh_target(L, R["target"][j])

GREEN, DEEP, CORAL = "#7FD1AE", "#1F6E54", "#E0603A"
fig, ax = plt.subplots(1, 3, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1, 1, 1]})


def draw(a, m, title):
    p = m["nodes_chip"]
    a.tripcolor(p[:, 0], p[:, 1], m["tris"], facecolors=m["tri_material"].astype(float), cmap=matplotlib.colors.ListedColormap(["#F4FBF8", GREEN]),
                edgecolors="#2b2b2b", linewidth=0.25)
    own = m["owned"] == 1
    a.plot(p[own, 0], p[own, 1], ".", ms=2.2, color=DEEP)
    ax0, ay0 = m["anchor"]
    a.plot([ax0], [ay0], "o", color=CORAL, ms=6)
    qk = bbo.quadkey(info["leaf_level"], (ax0 - info["x0"]) // leaf, (ay0 - info["y0"]) // leaf)
    a.set_title(f"{title}\nanchor ({ax0}, {ay0}) nm, leaf tile ...{qk[-6:]}", fontsize=10)
    a.set_aspect("equal"); a.tick_params(labelsize=7)


draw(ax[0], mi, f"Location P: polygon {R['target'][i]}")
draw(ax[1], mj, f"Location Q: polygon {R['target'][j]}")
d = (mj["nodes_chip"] - np.array(mj["anchor"])) - (mi["nodes_chip"] - np.array(mi["anchor"]))
pi_ = mi["nodes_chip"] - np.array(mi["anchor"])
ax[2].triplot(pi_[:, 0], pi_[:, 1], mi["tris"], color=DEEP, lw=0.9, label="P, moved to its anchor")
pj = mj["nodes_chip"] - np.array(mj["anchor"])
ax[2].triplot(pj[:, 0], pj[:, 1], mj["tris"], color=CORAL, lw=0.35, ls="--", label="Q, moved to its anchor")
ax[2].set_aspect("equal"); ax[2].tick_params(labelsize=7)
ax[2].set_title(f"Overlay in the standard form: {len(mi['nodes'])} nodes, {len(mi['tris'])} triangles\n"
                f"largest node difference {np.abs(d).max():.2f} nm", fontsize=10)
ax[2].legend(fontsize=8, loc="upper right")
fig.suptitle(f"Same context hash {mi['hash'][:16]}…  ->  same mesh fingerprint {mi['fingerprint'][:16]}…  (Q: {mj['fingerprint'][:16]}…)",
             fontsize=11, color=DEEP)
fig.tight_layout()
os.makedirs(OUT, exist_ok=True)
path = os.path.join(OUT, "same_hash_same_mesh.png")
fig.savefig(path, dpi=150)
print(path, R["target"][i], R["target"][j], mi["hash"], mi["fingerprint"], mj["fingerprint"])
