"""BBO layout database: Python wrapper over the C++ core.

    import bbo
    db = bbo.open("chip.gds")          # builds chip's .bbo index once, then memory-maps it
    idx, off, xy, layer, total, cand = db.query(x0, y0, x1, y1, layers=[0])

Coordinates are integer database units (usually nm). Polygon k of a query result is
xy[off[k]:off[k+1]].
"""
import hashlib
import os
import time

from ._core import Database, morton, quadkey  # noqa: F401

__all__ = ["open", "build", "Layout", "Database", "morton", "quadkey"]

CACHE_DIR = os.environ.get("BBO_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "bbo"))


def _cache_path(gds_path):
    st = os.stat(gds_path)
    h = hashlib.sha1(f"{os.path.abspath(gds_path)}|{st.st_size}|{st.st_mtime_ns}|v1".encode()).hexdigest()[:16]
    base = os.path.splitext(os.path.basename(gds_path))[0]
    return os.path.join(CACHE_DIR, f"{base}-{h}.bbo")


def build(gds_path, out_path=None):
    """Read a GDS file, flatten it, build the quadkey index and density pyramid, write a .bbo file."""
    out_path = out_path or _cache_path(gds_path)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    t = time.perf_counter()
    stats = Database.build(gds_path, out_path)
    stats["total_s"] = time.perf_counter() - t
    return out_path, stats


class Layout:
    """An opened, memory-mapped layout database."""

    def __init__(self, bbo_path, source=None, build_stats=None):
        t = time.perf_counter()
        self._db = Database()
        self._db.open(bbo_path)
        self.open_ms = (time.perf_counter() - t) * 1e3
        self.path = bbo_path
        self.source = source or bbo_path
        self.build_stats = build_stats
        self.info = self._db.info()

    def query(self, x0, y0, x1, y1, layers=None, halo=0, limit=0):
        """Every polygon whose bounding box meets the window (+halo). Returns
        (index, offsets, xy, layer, total, candidates_scanned)."""
        return self._db.query(int(x0 - halo), int(y0 - halo), int(x1 + halo), int(y1 + halo), layers, int(limit))

    def render_tile(self, z, tx, ty, layers=None, colors=(), px=256):
        return self._db.render_tile(int(z), int(tx), int(ty), layers, list(colors), int(px))

    def tiles(self, size_um, layers=None, halo=0):
        """Yield (x0, y0, x1, y1, query result) for a grid of square tiles over the chip."""
        s = int(round(size_um * 1e-6 / self.info["dbu_m"]))
        bx0, by0, bx1, by1 = self.info["bbox"]
        for y in range(bx0 * 0 + by0, by1, s):
            for x in range(bx0, bx1, s):
                yield (x, y, x + s, y + s, self.query(x, y, x + s, y + s, layers, halo))


def open(path, rebuild=False):  # noqa: A001 - mirrors the guide's bbo.open()
    if path.lower().endswith(".bbo"):
        return Layout(path)
    out = _cache_path(path)
    stats = None
    if rebuild or not os.path.exists(out):
        out, stats = build(path, out)
    return Layout(out, source=path, build_stats=stats)
