# BBO layout dashboard (step 1 of the OPC engine)

Loads a large GDS, indexes it with the quadkey (Morton / geohash-style) loose quadtree from the
guide (Part 2), and serves a map-style viewer that fetches only the polygons of the tiles on screen.

## Run in GitHub Codespaces (no local install)

[Open the dashboard in a Codespace](https://github.com/codespaces/new?hide_repo_select=true&ref=ehsan_branch&repo=1486497905&devcontainer_path=.devcontainer%2Fbbo-dashboard%2Fdevcontainer.json) (branch `ehsan_branch`, config `.devcontainer/bbo-dashboard`, 4 cores / 16 GB).
The Codespace builds the C++ core, makes the demo chip (~21M polygons) and starts the dashboard on port 8765;
the forwarded port opens in your browser (Ports tab -> 8765 if it does not). First start takes a few minutes.

## Install and run (macOS or Linux)

Needs Python 3.9+ and a C++17 compiler (macOS: `xcode-select --install` once).

    cd engine
    python -m pip install .
    bbo-dashboard --demo                 # synthetic 2 mm chip (~21M polygons) + ICCAD 2013 clips
    bbo-dashboard /path/to/chip.gds      # your own layout

The browser opens http://127.0.0.1:8765/. The first open of a GDS builds a `.bbo` index file in
`~/.cache/bbo/` (set `BBO_CACHE` to move it); later opens memory-map that file in about a millisecond.
`--demo-mm 3` makes a ~56M-polygon chip (needs ~9 GB RAM while building, 4.3 GB index file).

## How it works

| Piece | Where | What it does |
|---|---|---|
| GDS reader | `cpp/bbo_core.cpp` (own reader, no dependency) | BOUNDARY, BOX, PATH (one quad per segment), SREF/AREF with mirror, rotation, magnification; flattens from the top cells |
| Index | same | loose quadtree, looseness 2: each polygon goes to the deepest level whose cell is at least its size, cell of its centre; key = level (6 bits) + Morton code; one sorted array of keys. Leaf tiles ~16 um, exact int32 coordinates inside |
| Window query | `Database::query` | per level: cells under the window (+ half a cell), split into contiguous Morton ranges by quadtree descent, binary search, bbox filter |
| Level of detail | density pyramid | per layer, 4096^2 coverage grid + mip levels, built at index time. Tiles at zoom <= 4 read only the pyramid (zero polygons) |
| Tiles | `Database::render_tile` | 256 px, exact area coverage for rectangles, 4x scanline supersampling for other polygons, outlines |
| File | `.bbo` | header + sorted keys, bboxes, vertex offsets, vertices, layer ids, pyramid; 64-byte aligned, memory-mapped read-only |
| Python | `python/bbo` (nanobind) | `bbo.open(path)`, `db.query(x0, y0, x1, y1, layers, halo)` -> NumPy arrays, `db.tiles(size_um)` |
| Server | `python/bbo/server.py` | stdlib HTTP, threads (C++ releases the GIL), tile LRU cache |
| Viewer | `python/bbo/web/index.html` | canvas, pan/zoom, parent-tile fallback while loading, layer toggles, quadkey grid overlay, Shift+drag window query |

## Measured (cloud container, 4 cores, Linux, 2026-12-12)

| Layout | Polygons | Build .bbo | Open | 3 um window query | 30 um | 300 um |
|---|---|---|---|---|---|---|
| synthetic 3 mm, hierarchical GDS (166 KB) | 56.1 M | 16.2 s (peak RAM 8.6 GB) | 0.1 ms | 0.034 ms | 0.11 ms | 4.0 ms |
| synthetic 2 mm, flat GDS (1.54 GB) | 21.2 M | 7.6 s (parse 2.2 s) | 0.1 ms | 0.031 ms | 0.05 ms (19 um) | 1.4 ms (190 um) |

Tile render, 56M chip, 20 random tiles per zoom: pyramid zooms 0 to 4 about 0.6 to 0.9 ms;
zoom 5 (115k polygons per tile) 5.8 ms; zoom 7 (5k) 1.2 ms; zoom 9 and deeper under 0.6 ms.
Queries were checked against a brute-force scan on 30 random windows: 0 mismatches.

Run the benchmark yourself: `cmake -S . -B build && cmake --build build && build/bbo_bench chip.gds`.

## Known limits (v0.1)

- The hierarchy is flattened at build time (the design keeps it; next step). RAM while building is about 150 bytes per polygon.
- Long thin shapes (power straps, long tracks) sit at coarse levels, so tiny windows scan a few thousand extra keys (still ~0.03 ms).
- Paths are drawn as one quad per segment; TEXT is ignored; database units are taken from the file.
- The server binds to 127.0.0.1 by default; there is no authentication, so keep it local.
