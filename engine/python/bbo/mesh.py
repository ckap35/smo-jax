"""Hash-consistent mask meshing (guide Parts 14 and 17: same hash, same mesh).

    import bbo, bbo.mesh
    L = bbo.open("chip.gds")
    m = bbo.mesh.mesh_target(L, poly_index)          # one target: context hash + mesh
    r = bbo.mesh.mesh_layout(L, layer=0, threads=8)   # every target of a layer, one mesh per hash class

A mesh is built only from the target's standard form (window = target bbox + halo, merged,
anchored at the target's lower-left corner), on an integer grid of 1/q dbu with exact predicates,
a fixed front order and canonical node numbering. Two targets with the same context hash therefore
get the same mesh, node for node, wherever they are on the chip and whichever thread builds them.

Mesh dict keys: hash, orient, anchor, shift, R, w, h, loops, q, nodes (canonical frame, int, units
1/q dbu), tris (CCW), tri_material, node_kind (bit0 polygon edge, bit1 window edge), owned,
nodes_chip (float dbu), fingerprint (128-bit hash of the mesh), min_angle_deg, check ('' = passed
the exact checks: positive triangles, conforming edges, areas equal the window and material areas).

Parameters (keyword arguments, dbu): halo=100, fold_orient=False, q=4, hmin=14, hmax=42, grade=0.3,
own_dist=80, smooth_iters=6.
"""
from . import _core

__all__ = ["mesh_polygons", "context_polygons", "mesh_target", "context_target", "mesh_layout"]


def _db(layout):
    return getattr(layout, "_db", layout)


def mesh_polygons(polys, target, **params):
    """Mesh target `target` of a list of polygons (each a list of (x, y) integer points, one layer)."""
    return _core.mesh_polys([[(int(x), int(y)) for x, y in p] for p in polys], int(target), params)


def context_polygons(polys, target, **params):
    """Context (standard form + 128-bit hash) only, no mesh."""
    return _core.context_polys([[(int(x), int(y)) for x, y in p] for p in polys], int(target), params)


def mesh_target(layout, poly_index, **params):
    """Mesh one polygon of an opened layout (bbo.open) on its own layer."""
    return _core.mesh_target(_db(layout), int(poly_index), params)


def context_target(layout, poly_index, **params):
    """Context hash and placement only (hash, orient, anchor, shift, w, h, R); no mesh."""
    return _core.context_target(_db(layout), int(poly_index), params)


def mesh_layout(layout, layer=0, threads=1, reuse=True, seed=0, max_targets=-1, **params):
    """Hash every polygon of `layer`, group equal hashes, mesh one per class (reuse=True) or every
    target (reuse=False). seed != 0 shuffles the work order. Returns a dict of NumPy arrays:
    target, h0/h1 (hash), cls, rep, orient, ax/ay (anchor), sx/sy, f0/f1 (mesh fingerprint),
    n_nodes, n_tris, meshed, plus n_classes, t_context, t_mesh (s) and error ('' if none)."""
    return _core.mesh_layout(_db(layout), int(layer), params, int(threads), bool(reuse), int(seed), int(max_targets))
