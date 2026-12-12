"""Make a large synthetic hierarchical GDS from the ICCAD 2013 M1 clips.

The chip is built like a real one, so the reader has to flatten hierarchy:
  CLIP_k   one ICCAD 2013 clip (layer 1/0) plus one via per polygon (layer 2/0), frame 1.2 um
  BLOCK_k  AREF of CLIP_k, n x n, plus vertical M2 tracks (layer 3/0)
  BITCELL  small SRAM-like cell on layers 1, 2, 3;  MEM = AREF of BITCELL
  TOP      blocks placed with rotations / mirrors, memory macros, a chip-wide power grid (long
           straps, layer 3/0) and octagonal pads (non-Manhattan, layer 4/0)

usage: python -m bbo.synth <iccad_raw_dir> <out.gds> [--chip-mm 3] [--block-clips 100]
"""
import argparse, math, os, struct, sys, random


def real8(v):
    if v == 0:
        return b"\0" * 8
    s = 0x80 if v < 0 else 0
    v = abs(v)
    e = 0
    while v >= 1:
        v /= 16; e += 1
    while v < 1 / 16:
        v *= 16; e -= 1
    m = int(v * (1 << 56) + 0.5)
    return bytes([s | (e + 64)]) + m.to_bytes(7, "big")


class W:
    def __init__(self, f):
        self.f = f

    def rec(self, rt, dt, data=b""):
        if len(data) % 2:
            data += b"\0"
        self.f.write(struct.pack(">HBB", 4 + len(data), rt, dt) + data)

    def i16(self, rt, *v): self.rec(rt, 2, struct.pack(">%dh" % len(v), *v))
    def i32(self, rt, *v): self.rec(rt, 3, struct.pack(">%di" % len(v), *v))
    def s(self, rt, t): self.rec(rt, 6, t.encode())

    def begin(self, name):
        self.i16(0x00, 600)
        self.i16(0x01, *([2026, 12, 12, 0, 0, 0] * 2))
        self.s(0x02, name)
        self.rec(0x03, 5, real8(1e-3) + real8(1e-9))  # user unit 1 um, db unit 1 nm

    def cell(self, name):
        self.i16(0x05, *([2026, 12, 12, 0, 0, 0] * 2)); self.s(0x06, name)

    def endcell(self): self.rec(0x07, 0)
    def end(self): self.rec(0x04, 0)

    def poly(self, layer, pts, dt=0):
        pts = list(pts) + [pts[0]]
        self.rec(0x08, 0); self.i16(0x0D, layer); self.i16(0x0E, dt)
        self.i32(0x10, *[c for p in pts for c in p]); self.rec(0x11, 0)

    def rect(self, layer, x0, y0, x1, y1):
        self.poly(layer, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

    def _strans(self, mirror, angle):
        if mirror or angle:
            self.rec(0x1A, 1, struct.pack(">H", 0x8000 if mirror else 0))
            if angle:
                self.rec(0x1C, 5, real8(angle))

    def sref(self, name, x, y, mirror=False, angle=0):
        self.rec(0x0A, 0); self.s(0x12, name); self._strans(mirror, angle)
        self.i32(0x10, x, y); self.rec(0x11, 0)

    def aref(self, name, x, y, cols, rows, px, py, mirror=False, angle=0):
        self.rec(0x0B, 0); self.s(0x12, name); self._strans(mirror, angle)
        self.i16(0x13, cols, rows)
        # corner points are in parent coordinates (after rotation)
        th = math.radians(angle)
        cx, cy = round(cols * px * math.cos(th)), round(cols * px * math.sin(th))
        rx, ry = round(-rows * py * math.sin(th)), round(rows * py * math.cos(th))
        self.i32(0x10, x, y, x + cx, y + cy, x + rx, y + ry); self.rec(0x11, 0)


def read_glp(path):
    polys = []
    for line in open(path):
        t = line.split()
        if len(t) >= 7 and t[0] == "RECT":
            x, y, w, h = map(int, t[3:7]); polys.append([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
        elif len(t) >= 9 and t[0] == "PGON":
            v = list(map(int, t[3:])); polys.append(list(zip(v[0::2], v[1::2])))
    return polys


RAW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def write_clips_gds(out, raw=RAW_DIR):
    """The 10 ICCAD 2013 clips side by side in one cell (1.5 um pitch)."""
    with open(out, "wb") as f:
        w = W(f); w.begin("ICCAD2013_M1"); w.cell("CLIPS")
        for k in range(10):
            for p in read_glp(os.path.join(raw, f"M1_test{k + 1}.glp")):
                w.poly(1, [(x + (k % 5) * 1500, y + (k // 5) * 1500) for x, y in p])
        w.endcell(); w.end()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("raw"); ap.add_argument("out")
    ap.add_argument("--chip-mm", type=float, default=3.0)
    ap.add_argument("--block-clips", type=int, default=100, help="clips per block side")
    a = ap.parse_args(argv)
    random.seed(1)
    clips = [read_glp(os.path.join(a.raw, f"M1_test{k}.glp")) for k in range(1, 11)]
    FR = 1200                      # clip frame (nm)
    nb = a.block_clips; BS = nb * FR
    chip = int(a.chip_mm * 1e6)
    with open(a.out, "wb") as f:
        w = W(f); w.begin("BBO_SYNTH")
        for k, cl in enumerate(clips):
            w.cell(f"CLIP_{k}")
            for p in cl:
                w.poly(1, p)
                xs = [q[0] for q in p]; ys = [q[1] for q in p]
                cx, cy = (min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2
                w.rect(2, cx - 20, cy - 20, cx + 20, cy + 20)
            w.endcell()
        for k in range(10):
            w.cell(f"BLOCK_{k}")
            w.aref(f"CLIP_{k}", 0, 0, nb, nb, FR, FR)
            for i in range(0, BS, 600):
                w.rect(3, i + 280, 0, i + 320, BS)
            w.endcell()
        # SRAM-like bitcell 240 x 480 nm
        w.cell("BITCELL")
        w.rect(1, 20, 40, 100, 440); w.rect(1, 140, 40, 220, 440)
        w.rect(2, 40, 60, 80, 100); w.rect(2, 160, 380, 200, 420)
        w.rect(3, 0, 220, 240, 260)
        w.endcell()
        w.cell("MEM")
        w.aref("BITCELL", 0, 0, 1000, 500, 240, 480)
        w.endcell()
        # pad: octagon (45 degree edges)
        w.cell("PAD")
        r, c = 40000, 16569
        w.poly(4, [(c, -r), (r, -c), (r, c), (c, r), (-c, r), (-r, c), (-r, -c), (-c, -r)])
        w.endcell()

        w.cell("TOP")
        margin = 150000
        core0, core1 = margin, chip - margin
        n = (core1 - core0) // BS
        mem_n = max(1, n // 5)   # memory macros take a corner square of mem_n x mem_n blocks
        for j in range(n):
            for i in range(n):
                x, y = core0 + i * BS, core0 + j * BS
                if i < mem_n and j < mem_n:
                    continue
                if random.random() < 0.12:
                    continue          # empty space
                k = random.randrange(10)
                ang = random.choice([0, 0, 90, 180, 270]); mir = random.random() < 0.2
                # rotate about the block centre: shift origin so the block stays in its slot
                ox, oy = {0: (x, y), 90: (x + BS, y), 180: (x + BS, y + BS), 270: (x, y + BS)}[ang]
                if mir:
                    # mirror flips y before rotation; correct the slot origin
                    ox, oy = {0: (x, y + BS), 90: (x, y), 180: (x + BS, y), 270: (x + BS, y + BS)}[ang]
                w.sref(f"BLOCK_{k}", ox, oy, mir, ang)
        mw, mh = 240000, 240000
        for j in range(mem_n * BS // mh):
            for i in range(mem_n * BS // mw):
                w.sref("MEM", core0 + i * mw, core0 + j * mh)
        for y in range(core0, core1, 50000):          # power straps across the whole core
            w.rect(3, core0, y, core1, y + 2000)
        for x in range(core0, core1, 50000):
            w.rect(4, x, core0, x + 2000, core1)
        step = 120000
        for t in range(margin // 2, chip - margin // 2, step):  # pad ring
            for (px, py) in [(t, margin // 2), (t, chip - margin // 2), (margin // 2, t), (chip - margin // 2, t)]:
                w.sref("PAD", px, py)
        w.endcell()
        w.end()
    print(f"wrote {a.out}: {os.path.getsize(a.out)/1e6:.2f} MB, core {n}x{n} blocks of {BS/1000:.0f} um")


if __name__ == "__main__":
    main()

