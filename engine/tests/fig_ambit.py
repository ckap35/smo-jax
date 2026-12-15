"""Figure for the ambit case (test H): short vs long neighbour, same mesh near the target."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
import bbo.mesh as bm  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "ambit_case.png"
S = [(200, 300), (500, 300), (500, 340), (200, 340)]
fig, axs = plt.subplots(2, 1, figsize=(11, 8.6), dpi=170)
for ax, x0, title in ((axs[0], -150, "neighbour 0.5 um long"), (axs[1], -5000, "neighbour 5.35 um long (cut off on the left)")):
    P = [S, [(x0, 200), (350, 200), (350, 240), (x0, 240)]]
    for k, col in ((1, "#2f7d6d"), (0, "#c0563a")):
        m = bm.mesh_polygons(P, k, halo=200)
        X = m["nodes_chip"]
        for t, mat in zip(m["tris"], m["tri_material"]):
            p = X[t]
            g = np.maximum(np.maximum(np.maximum(200 - p[:, 0], p[:, 0] - 500), 0), np.maximum(np.maximum(300 - p[:, 1], p[:, 1] - 340), 0))
            near = k == 1 and (g <= 100).all()
            ax.fill(p[:, 0], p[:, 1], fc=("#bfe8dc" if near else ("#e9f6f2" if mat == 0 else "#d7efe8")) if k == 1 else ("#f6d5ca" if mat else "#fbeee9"),
                    ec=col, lw=0.35)
    ax.add_patch(plt.Rectangle((0, 100), 700, 440, fill=False, ls="--", ec="#555", lw=1))
    ax.text(10, 520, "ambit (target window, halo 200 nm)", fontsize=8, color="#555")
    ax.set_xlim(-420, 760); ax.set_ylim(60, 580); ax.set_aspect("equal")
    ax.set_title(f"{title}: target mesh (red) identical; neighbour mesh within 100 nm of the target (dark mint) identical", fontsize=9)
    ax.set_xlabel("x (nm)"); ax.set_ylabel("y (nm)")
fig.tight_layout()
fig.savefig(out)
print(out)
