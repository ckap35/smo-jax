"""Write every polygon of a .bbo database as a flat GDS (one cell, BOUNDARY records).
Used to measure the reader on a large flat file.   usage: python write_flat_gds.py in.bbo out.gds"""
import struct, sys
import numpy as np
import bbo
from bbo.synth import W

L = bbo.open(sys.argv[1]); I = L.info
idx, off, xy, lay, total, _ = L.query(*I["bbox"])
layers = I["layers"]
with open(sys.argv[2], "wb") as f:
    w = W(f); w.begin("FLAT"); w.cell("TOP")
    nv = np.diff(off)
    for n in np.unique(nv):
        sel = np.nonzero(nv == n)[0]
        for li, (gl, gd) in enumerate(layers):
            s = sel[lay[sel] == li]
            if not len(s): continue
            m = len(s); npt = n + 1
            # record layout: BOUNDARY(4) LAYER(6) DATATYPE(6) XY(4+8*npt) ENDEL(4)
            rec = np.zeros((m, 24 + 8 * npt), dtype=np.uint8)
            rec[:, 0:4] = np.frombuffer(struct.pack(">HBB", 4, 0x08, 0), np.uint8)
            rec[:, 4:10] = np.frombuffer(struct.pack(">HBBh", 6, 0x0D, 2, gl), np.uint8)
            rec[:, 10:16] = np.frombuffer(struct.pack(">HBBh", 6, 0x0E, 2, gd), np.uint8)
            rec[:, 16:20] = np.frombuffer(struct.pack(">HBB", 4 + 8 * npt, 0x10, 3), np.uint8)
            pts = xy[off[s].astype(np.int64)[:, None] + np.arange(int(n))[None, :]]            # m x n x 2
            pts = np.concatenate([pts, pts[:, :1]], axis=1).astype(">i4")
            rec[:, 20:20 + 8 * npt] = pts.reshape(m, -1).view(np.uint8)
            rec[:, 20 + 8 * npt:] = np.frombuffer(struct.pack(">HBB", 4, 0x11, 0), np.uint8)
            f.write(rec.tobytes())
    w.endcell(); w.end()
print("polygons", total)
