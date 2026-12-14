"""BBO dashboard server: map-style tile server over the layout database.

    python -m bbo.server chip.gds [more.gds ...] [--port 8765] [--host 127.0.0.1]

Endpoints (all GET):
  /                                  dashboard (web/index.html)
  /api/layouts                       opened layouts
  /api/info?db=0                     header, layers, build/open timings
  /tile/<db>/<z>/<x>/<y>.png?layers=0,1   256 px tile; y counts from the bottom of the world square
  /api/query?db=0&x0=&y0=&x1=&y1=&layers=&limit=   polygons in a window (db units)
  /api/open?path=/abs/file.gds       open another GDS (builds its index on first use)
  /api/mesh?db=0&layer=0&x0=&y0=&x1=&y1=&halo=200&fold=0&terr=1&max=400
                                     hash + mesh every polygon of one layer whose bbox centre is in the
                                     window; one mesh per hash (cached), the rest stamped. Returns each
                                     distinct mesh once (canonical frame) plus every target's placement.
"""
import argparse
import json
import os
import struct
import sys
import threading
import time
import traceback
import zlib

import numpy as np
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import bbo
import bbo.mesh as bmesh

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
PALETTE = [0x5fd4b0, 0xf28f6b, 0xf2c14e, 0x9d8df1, 0x6cb4f0, 0xe86fa8, 0xb5e36b, 0xf0f0f0,
           0x4fb3a9, 0xd99a5b, 0x8fa8ff, 0xff7a7a]


def png_rgba(buf, w, h):
    raw = bytearray()
    stride = 4 * w
    for y in range(h):
        raw.append(0)
        raw += buf[y * stride:(y + 1) * stride]
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(bytes(raw), 3)) + chunk(b"IEND", b""))


class TileCache:
    def __init__(self, n=4000):
        self.n, self.d, self.lock = n, OrderedDict(), threading.Lock()

    def get(self, k):
        with self.lock:
            v = self.d.get(k)
            if v is not None:
                self.d.move_to_end(k)
            return v

    def put(self, k, v):
        with self.lock:
            self.d[k] = v
            if len(self.d) > self.n:
                self.d.popitem(last=False)


class App:
    def __init__(self):
        self.layouts, self.lock, self.cache = [], threading.Lock(), TileCache()
        self.meshes = OrderedDict()            # (db, hash, halo, fold, territory) -> canonical mesh (JSON-ready)
        self.pool = ThreadPoolExecutor(max_workers=max(1, os.cpu_count() or 1))

    def open(self, path):
        path = os.path.abspath(os.path.expanduser(path))
        for i, L in enumerate(self.layouts):
            if L.source == path:
                return i
        print(f"[bbo] opening {path} ...", flush=True)
        L = bbo.open(path)
        if L.build_stats:
            print(f"[bbo]   built index in {L.build_stats['total_s']:.2f} s -> {L.path}", flush=True)
        print(f"[bbo]   {L.info['n_poly']:,} polygons, opened in {L.open_ms:.2f} ms", flush=True)
        with self.lock:
            self.layouts.append(L)
            return len(self.layouts) - 1

    def info(self, i):
        L = self.layouts[i]
        d = dict(L.info)
        d["source"] = L.source
        d["name"] = os.path.basename(L.source)
        d["bbo_path"] = L.path
        d["open_ms"] = L.open_ms
        d["build_stats"] = L.build_stats
        d["colors"] = ["#%06x" % PALETTE[k % len(PALETTE)] for k in range(len(d["layers"]))]
        d["tile_px"] = 256
        return d


APP = App()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, ctype="application/json", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            u = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(u.query).items()}
            p = u.path
            if p in ("/", "/index.html"):
                with open(os.path.join(WEB, "index.html"), "rb") as f:
                    return self.send(200, f.read(), "text/html; charset=utf-8", {"Cache-Control": "no-cache"})
            if p == "/api/layouts":
                return self.send(200, [{"id": i, "name": os.path.basename(L.source), "n_poly": L.info["n_poly"]}
                                       for i, L in enumerate(APP.layouts)])
            if p == "/api/info":
                return self.send(200, APP.info(int(q.get("db", 0))))
            if p.startswith("/tile/"):
                return self.tile(p, q)
            if p == "/api/query":
                return self.query(q)
            if p == "/api/mesh":
                return self.mesh(q)
            if p == "/api/open":
                i = APP.open(q["path"])
                return self.send(200, {"id": i})
            self.send(404, {"error": "not found"})
        except BrokenPipeError:
            pass
        except Exception as e:  # report errors to the page
            traceback.print_exc()
            try:
                self.send(500, {"error": str(e)})
            except Exception:
                pass

    def tile(self, p, q):
        _, _, db, z, x, y = p.split("/")
        db, z, x, y = int(db), int(z), int(x), int(y.split(".")[0])
        layers = q.get("layers", "")
        key = (db, z, x, y, layers)
        hit = APP.cache.get(key)
        cached = hit is not None
        if not cached:
            L = APP.layouts[db]
            lay = [int(s) for s in layers.split(",") if s != ""] if "layers" in q else None
            cols = [PALETTE[k % len(PALETTE)] for k in range(len(L.info["layers"]))]
            t = time.perf_counter()
            rgba, st = L.render_tile(z, x, y, lay, cols)
            png = png_rgba(rgba, 256, 256)
            st["total_ms"] = (time.perf_counter() - t) * 1e3
            hit = (png, st)
            APP.cache.put(key, hit)
        png, st = hit
        self.send(200, png, "image/png", {
            "Cache-Control": "public, max-age=3600",
            "X-BBO-Mode": "pyramid" if st["mode"] == 1 else ("polygons" if st["mode"] == 2 else "empty"),
            "X-BBO-Polys": str(st["drawn"]), "X-BBO-Candidates": str(st["candidates"]),
            "X-BBO-Render-Ms": "%.3f" % st["ms"], "X-BBO-Total-Ms": "%.3f" % st["total_ms"],
            "X-BBO-Cached": "1" if cached else "0"})

    def query(self, q):
        L = APP.layouts[int(q.get("db", 0))]
        lay = [int(s) for s in q["layers"].split(",") if s != ""] if "layers" in q else None
        limit = int(q.get("limit", 20000))
        t = time.perf_counter()
        idx, off, xy, layer, total, cand = L.query(int(float(q["x0"])), int(float(q["y0"])),
                                                     int(float(q["x1"])), int(float(q["y1"])), lay, 0, limit)
        ms = (time.perf_counter() - t) * 1e3
        self.send(200, {"total": int(total), "returned": int(len(idx)), "candidates": int(cand), "ms": ms,
                        "offsets": off.tolist(), "xy": xy.ravel().tolist(), "layer": layer.tolist()})


    def mesh(self, q):
        db = int(q.get("db", 0))
        L = APP.layouts[db]
        layer = int(q.get("layer", 0))
        halo, fold = int(q.get("halo", 200)), q.get("fold", "0") == "1"
        terr = q.get("terr", "1") == "1"
        mx = int(q.get("max", 400))
        x0, y0, x1, y1 = (int(float(q[k])) for k in ("x0", "y0", "x1", "y1"))
        t0 = time.perf_counter()
        idx, off, xy, lay, total, _ = L.query(x0, y0, x1, y1, [layer], 0, 0)
        targets = []
        for k, i in enumerate(idx):
            v = xy[off[k]:off[k + 1]]
            cxx, cyy = (v[:, 0].min() + v[:, 0].max()) / 2, (v[:, 1].min() + v[:, 1].max()) / 2
            if x0 <= cxx <= x1 and y0 <= cyy <= y1:
                targets.append(int(i))
        if len(targets) > mx:
            return self.send(200, {"error": f"{len(targets):,} targets on this layer in view; zoom in to at most {mx:,}", "n_targets": len(targets)})
        params = {"halo": halo, "fold_orient": fold, "territory": terr}
        def ctx(i):
            try:
                return bmesh.context_target(L, i, **params)
            except Exception as e:  # e.g. a non-Manhattan polygon in the window
                return {"error": str(e)}
        ctxs = list(APP.pool.map(ctx, targets))
        errors = [(i, c["error"]) for i, c in zip(targets, ctxs) if "error" in c]
        keep = [(i, c) for i, c in zip(targets, ctxs) if "error" not in c]
        targets, ctxs = [i for i, _ in keep], [c for _, c in keep]
        t1 = time.perf_counter()
        first = {}
        for i, c in zip(targets, ctxs):
            first.setdefault(c["hash"], i)
        todo = [(h, i) for h, i in first.items() if (db, h, halo, fold, terr) not in APP.meshes]

        def build(hi):
            h, i = hi
            m = bmesh.mesh_target(L, i, **params)
            return h, {"hash": h, "fingerprint": m["fingerprint"], "q": m["q"], "check": m["check"],
                       "nodes": m["nodes"].ravel().tolist(), "tris": m["tris"].ravel().tolist(),
                       "mat": m["tri_material"].tolist(), "owned": m["owned"].tolist(),
                       "min_angle": round(m["min_angle_deg"], 2), "built_from": int(i),
                       "domain": [np.asarray(d).ravel().tolist() for d in m["domain"]] if terr else []}
        for h, m in APP.pool.map(build, todo):
            APP.meshes[(db, h, halo, fold, terr)] = m
        while len(APP.meshes) > 20000:
            APP.meshes.popitem(last=False)
        t2 = time.perf_counter()
        order = list(first.keys())
        hid = {h: k for k, h in enumerate(order)}
        out_t = [{"poly": i, "m": hid[c["hash"]], "orient": c["orient"], "anchor": list(c["anchor"]),
                  "shift": list(c["shift"]), "box": [c["anchor"][0], c["anchor"][1], c["anchor"][0] + (c["h"] if c["orient"] & 1 else c["w"]),
                                                     c["anchor"][1] + (c["w"] if c["orient"] & 1 else c["h"])]}
                 for i, c in zip(targets, ctxs)]
        counts = {}
        for t in out_t:
            counts[t["m"]] = counts.get(t["m"], 0) + 1
        meshes = []
        for h in order:
            m = dict(APP.meshes[(db, h, halo, fold, terr)])
            m["members"] = counts[hid[h]]
            meshes.append(m)
        self.send(200, {"targets": out_t, "meshes": meshes, "n_targets": len(targets), "n_hashes": len(order),
                        "n_built": len(todo), "t_hash_ms": (t1 - t0) * 1e3, "t_mesh_ms": (t2 - t1) * 1e3,
                        "halo": halo, "fold": fold, "territory": terr, "layer": layer, "n_skipped": len(errors),
                        "skip_reason": errors[0][1] if errors else ""})


def main(argv=None):
    ap = argparse.ArgumentParser(description="BBO layout dashboard")
    ap.add_argument("files", nargs="*", help="GDS or .bbo files to open")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)
    for f in a.files:
        APP.open(f)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    print(f"[bbo] dashboard: http://{a.host}:{a.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
