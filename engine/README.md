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
| Context | window = target bbox + `halo` (default 200 nm), the layer's polygons in it merged (Manhattan, exact), outlines traced with material on the left, anchored at the target's lower-left corner, each loop started at its lowest-left corner, loops sorted; optional fold over the 8 rotations/mirrors (`fold_orient=True`, only for symmetric sources). The integer list is hashed (128-bit MurmurHash3). |
| Mesh | advancing front (guide Part 14) built only from that standard form: integer coordinates on a 1/q nm grid (q = 4, 0.25 nm), exact integer predicates, shortest front edge first with node-number tie-breaks, best-shaped candidate by an exact integer quality, size field h = min(42, 14 + 0.3 d) nm, 6 rounds of integer Laplacian smoothing, nodes renumbered canonically (by y, then x). |
| Territory (default) | the target meshes only its own region: the points closer to it than to any other polygon (L-inf gap first, Euclidean order on ties) and at most 80 nm (`own_dist`) away. All region borders lie on lines x = k/2, y = k/2, x +- y = k nm, so they are computed exactly (convex pieces clipped by exact integer half-planes, joined by exact edge cancellation). Both neighbours compute a shared border from the same geometry and split it by the same rule (piece count from its length and its exact distance to the target, points rounded half to even), so neighbouring meshes meet node for node: one mesh, no overlap, no gap. Needs `halo >= 2 * own_dist`. `territory=False` is the old mode (each target meshes its whole window alone). |
| Cells | each region is split into cells that depend only on nearby geometry: the part facing each neighbour Q (Q is the nearest polygon after the target and within `face_dist` = 100 nm), the rest, each split into material and open. Thin strips (local trapezoids narrower than 1.5 hmin) move to a neighbouring facing cell, unless they touch the territory's outer border. Every cell is meshed by its own front in its own frame, then Delaunay edge flips (exact in-circle test) and smoothing improve it; border nodes are canonical and follow the same size field as the interior, so a cell with the same shape and surroundings gets the same mesh wherever it is. For a target, the cells of a neighbour that face it depend only on the target's window (2 x face_dist <= halo): a long neighbour's mesh within 100 nm of the target is the same whatever the neighbour does outside the window. |
| Output | nodes (canonical frame), CCW triangles, material flag per triangle, edge/window/border flags, the meshed region (`domain`), chip coordinates, a 128-bit mesh fingerprint, and exact checks. |
| Layout | phase 1 hashes every target in parallel; equal hashes form a class whose representative (miss) is the smallest polygon index, i.e. the smallest quadkey; phase 2 meshes one target per class (or all, `reuse=False`). |

**In the dashboard (test view):** the "Mask mesh (test)" card at the top of the side panel picks a
layer, a halo and the orientation fold, and "Mesh targets in view" meshes every polygon of that layer
whose centre is on screen (up to 400; zoom in further otherwise). Each distinct context hash is meshed
once on the server (cached) and stamped on every copy; meshes are coloured by hash class, and a click on
a shape shows its hash, mesh fingerprint and how many copies in view share it (drawn white). Endpoint:
`/api/mesh?db=&layer=&x0=&y0=&x1=&y1=&halo=&fold=&terr=`. Region outlines are drawn in yellow; "old mode"
switches back to independent window meshes for comparison. In an existing Codespace, pull `ehsan_branch`, run
`pip install ./engine`, then restart `bbo-dashboard --demo --no-browser --host 0.0.0.0`.

![Region meshes joined edge for edge](docs/dashboard_territory_mesh.png)

Rules that make it deterministic: chip coordinates never enter the mesher; every decision is exact
integer arithmetic; floating point is used only for the size field and the ideal apex (IEEE `+ - * / sqrt`,
correctly rounded) and is rounded to the grid; `mesh.cpp` is compiled with `-ffp-contract=off` (no fused
multiply-add); `atan2` is used only for reported statistics.

![Same hash, same mesh](docs/same_hash_same_mesh.png)

Test: `python tests/test_mesh_hash.py` builds a GDS with the 10 ICCAD 2013 clips placed 6 times each at
odd-nm positions (some across quadkey leaf-tile corners), 8 rotated/mirrored copies and one copy with a
polygon moved 1 nm, then checks (all pass, 2026-12-15, 4-core Linux, territory mode with cells, halo 200 nm):

- 393 targets, every one meshed independently: all 58 classes with 2+ members (341 targets, members in up to 4 different leaf tiles) have one mesh fingerprint each. (106 distinct meshes for 110 hashes: a few windows differ only where the region does not look.)
- Node-for-node comparison of a member pair in each of the 58 classes: identical canonical nodes, triangles and flags; chip coordinates differ by exactly the translation.
- Same hashes, classes and fingerprints with 1, 3, 4 and 8 threads and shuffled work orders, and in reuse mode (110 meshes, the rest stamped). Same hashes and mesh fingerprints for all 393 targets with gcc 13 -O3 and clang 18 -O3 -march=native.
- Exact checks on all 110 class meshes: positive triangles, conforming edges, triangle areas sum exactly to the region and polygon areas.
- `fold_orient=True`: the 59 targets of the rotated/mirrored copies share the original's hash, and their chip meshes are exactly the original mesh rotated/mirrored.
- A 1 nm move of one polygon changes the hash of the 7 targets whose window sees it (5 of their meshes change) and neither hash nor mesh of the other 3.
- One mesh over the chip: the 393 target meshes placed on the chip (about 310,000 triangles) have no directed edge twice, every edge between two regions is matched by the neighbour, and the triangle area equals the area of the union of the regions (no overlap, no gap); 0 exact distance ties.
- Ambit case (a small target with a long neighbour entering its window, the neighbour 0.5 um long in one layout and 5.35 um in the other; 3 placements): the target's mesh is identical, and so is every triangle of the neighbour's mesh within 100 nm of the target (175-210 triangles each), although the neighbour's hash differs.
- 128 to 2520 nodes per mesh (median 307); all 393 targets in 16.8 s on 4 threads; smallest angle 2.8 degrees. On ICCAD clip 1, triangles with an angle under 20 degrees went from 168 to 56 of about 5,000 after the flips and strip clean-up (figure below).
- Quality pass 2 (2026-12-15): borders are split no wider than the cell is thick there (distance to the opposite wall of either adjacent cell) and no wider than a size field grown from each cell corner's local feature size; the cell interiors use the same corner field; then every triangle with an angle under 30 degrees gets its circumcentre inserted (when that is inside the cell and clear of the fixed border), followed by Delaunay flips. All exact integer or frame-independent, so every check above still passes. Over the 10 ICCAD clips: triangles under 10 degrees 78 -> 1, under 20 degrees 314 -> 198, under 30 degrees 1,117 -> 966 (of 45k -> 55k triangles), mean smallest angle 47.4 -> 47.7 degrees. Test layout: 138 to 2974 nodes (median 402), 18.2 s on 4 threads, smallest angle 3.4 degrees.
- Quality pass 3 (2026-12-15, a three-region corner flagged by Ehsan): corner feature size floored at hmin/2 and cell thickness at hmin/4, so a few-nm jog where region borders meet no longer sets the mesh size around it; inserted points must stay 0.3 h from the triangle (no cascades next to a fixed tiny edge); border node counts round up from 0.2 past a whole number (a 40 nm diagonal had been left unsplit where h was 27 nm). ICCAD clips: under 20 degrees 198 -> 83, under 30 degrees 966 -> 607, 52k triangles. Test layout: all checks pass, 18.2 s, smallest angle 3.3 degrees.
- Jog removal (2026-12-15, Ehsan: "You can remove that small voronoi jogs too", collapse must be symmetric): after every loop gets its breakpoints as vertices, the two ends of each region-border (territory) edge no longer than snap_dist = 4 nm are joined into a group, and the group moves to the centre of its bounding box. That centre is exact (corners are on the 1/2 dbu grid) and unchanged by rotation or mirror. Points on polygon outlines never move. A group holding two or more such points, or wider than 8 nm, stays. A group whose move would give any loop a corner under 10 degrees stays. Slanted border edges are split through rounded nodes, and the region outline is rebuilt through those same nodes. ICCAD clips: under 10 degrees 5 -> 2, under 20 degrees 83 -> 27, under 30 degrees 607 -> 406, 51k triangles. Test layout: all checks pass (including rotated/mirrored copies and the chip-wide join), 19.5 s, smallest angle 5.1 degrees.

![Ambit case: same mesh near the target](docs/ambit_case.png)

![Mesh quality before and after the flips and strip clean-up](docs/mesh_quality_before_after.png)

Limits (v0.1): merging is Manhattan only (non-Manhattan polygons raise an error); one layer per
context; tiny steps in region borders (under 1 nm, where diagonal and straight borders meet) give the
smallest angles; building regions and cells (including the neighbours' cell corners, to split shared
borders) is ~30x slower than the old window mesh (not optimised); the part of a neighbour's region that
faces no polygon within 100 nm is one cell along its whole length, so it can differ near the edge of the
window; same-mesh across machines relies on
IEEE double arithmetic and was checked on two compilers on x86-64, not yet on ARM (Apple silicon).
