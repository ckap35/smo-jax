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

## Mask meshing: same hash, same mesh (guide Parts 14 and 17)

`cpp/mesh.cpp` (Python: `bbo.mesh`) builds the mask mesh of every target polygon so that two targets
with the same context hash get the same mesh, node for node, wherever they sit on the chip.

    import bbo, bbo.mesh
    L = bbo.open("chip.gds")
    m = bbo.mesh.mesh_target(L, poly_index)            # hash, mesh (canonical + chip coordinates), checks
    r = bbo.mesh.mesh_layout(L, layer=0, threads=8)     # whole layer: hash, classes, one mesh per class

| Step | What it does |
|---|---|
| Context | window = target bbox + `halo` (default 100 nm), the layer's polygons in it merged (Manhattan, exact), outlines traced with material on the left, anchored at the target's lower-left corner, each loop started at its lowest-left corner, loops sorted; optional fold over the 8 rotations/mirrors (`fold_orient=True`, only for symmetric sources). The integer list is hashed (128-bit MurmurHash3). |
| Mesh | advancing front (guide Part 14) built only from that standard form: integer coordinates on a 1/q nm grid (q = 4, 0.25 nm), exact integer predicates, shortest front edge first with node-number tie-breaks, best-shaped candidate by an exact integer quality, size field h = min(42, 14 + 0.3 d) nm, 6 rounds of integer Laplacian smoothing, nodes renumbered canonically (by y, then x). |
| Output | nodes (canonical frame), CCW triangles, material flag per triangle, edge/window flags, ownership (within 80 nm of the target and not closer to a neighbour), chip coordinates, a 128-bit mesh fingerprint, and exact checks. |
| Layout | phase 1 hashes every target in parallel; equal hashes form a class whose representative (miss) is the smallest polygon index, i.e. the smallest quadkey; phase 2 meshes one target per class (or all, `reuse=False`). |

**In the dashboard (test view):** the "Mask mesh (test)" card at the top of the side panel picks a
layer, a halo and the orientation fold, and "Mesh targets in view" meshes every polygon of that layer
whose centre is on screen (up to 400; zoom in further otherwise). Each distinct context hash is meshed
once on the server (cached) and stamped on every copy; meshes are coloured by hash class, and a click on
a shape shows its hash, mesh fingerprint and how many copies in view share it (drawn white). Endpoint:
`/api/mesh?db=&layer=&x0=&y0=&x1=&y1=&halo=&fold=`. In an existing Codespace, pull `ehsan_branch`, run
`pip install ./engine`, then restart `bbo-dashboard --demo --no-browser --host 0.0.0.0`.

![Mesh view in the dashboard](docs/dashboard_mesh_view.png)

Rules that make it deterministic: chip coordinates never enter the mesher; every decision is exact
integer arithmetic; floating point is used only for the size field and the ideal apex (IEEE `+ - * / sqrt`,
correctly rounded) and is rounded to the grid; `mesh.cpp` is compiled with `-ffp-contract=off` (no fused
multiply-add); `atan2` is used only for reported statistics.

![Same hash, same mesh](docs/same_hash_same_mesh.png)

Test: `python tests/test_mesh_hash.py` builds a GDS with the 10 ICCAD 2013 clips placed 6 times each at
odd-nm positions (some across quadkey leaf-tile corners), 8 rotated/mirrored copies and one copy with a
polygon moved 1 nm, then checks (all pass, 2026-12-14, 4-core Linux):

- 393 targets, every one meshed independently: all 59 classes with 2+ members (346 targets, members in up to 5 different leaf tiles) have one mesh fingerprint each; no two classes share one.
- Node-for-node comparison of a member pair in each of the 59 classes: identical canonical nodes, triangles and flags; chip coordinates differ by exactly the translation.
- Same hashes, classes and fingerprints with 1, 3, 4 and 8 threads and shuffled work orders, and in reuse mode (106 meshes, the rest stamped). Same digest with gcc 13 -O3 and clang 18 -O3 -march=native.
- Exact checks on all 106 class meshes: positive triangles, conforming edges, triangle areas sum exactly to the window and polygon areas.
- `fold_orient=True`: the 59 targets of the rotated/mirrored copies share the original's hash, and their chip meshes are exactly the original mesh rotated/mirrored (12 through an equivalent symmetry, because their window is itself symmetric).
- A 1 nm move of one polygon changes hash and mesh of the 5 targets whose window sees it and of none of the other 5.
- 293 to 3389 nodes per mesh (median 578); all 393 targets in 0.57 s on 4 threads; smallest angle 7.1 degrees.

Limits (v0.1): merging is Manhattan only (non-Manhattan polygons raise an error; Clipper2 is the planned
fix); one layer per context; each target's mesh covers its own window, so neighbouring windows overlap
and are not stitched into one chip mesh (ownership decides which nodes carry a target's variables);
thin neighbour slivers cut by the window give the smallest angles; same-mesh across machines relies on
IEEE double arithmetic and was checked on two compilers on x86-64, not yet on ARM (Apple silicon).
