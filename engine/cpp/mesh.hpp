// mesh: hash-consistent mask meshing for the BBO OPC engine (guide Parts 4-6, 14 and 17).
//
// For one target polygon:
//   1. context: cut the window (target bbox + halo), merge the layer's polygons inside it, write
//      the result in the standard form (anchor = target lower-left, fixed loop start and direction,
//      sorted loops, optional fold over the 8 orientations) and hash it (128-bit MurmurHash3).
//   2. mesh: a deterministic advancing-front triangle mesh built ONLY from the standard form, in
//      integer coordinates on a fixed grid (1/q database unit), with exact integer predicates, a
//      fixed front order and tie-breaks, and nodes renumbered canonically at the end.
// So two targets with the same context hash get the same mesh, node for node, wherever they sit on
// the chip, whichever bin or thread builds them, and in whichever order.
#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <set>
#include <vector>

namespace bbo {
class Database;
namespace mesh {

using i64 = int64_t;
struct Pt { i64 x, y; };
inline bool operator==(const Pt& a, const Pt& b) { return a.x == b.x && a.y == b.y; }
inline bool operator<(const Pt& a, const Pt& b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }

struct Params {
  i64 halo = 200;          // window = target bbox + halo on every side (dbu); territory mode needs halo >= 2 * own_dist
  bool fold_orient = false;// fold the 8 rotations/mirrors into one hash (only for symmetric sources)
  int q = 4;               // mesh grid: nodes snap to 1/q dbu (q = 4 -> 0.25 nm when dbu = 1 nm)
  double hmin = 14;        // size field h = min(hmax, hmin + grade * d_edge)   (dbu)
  double hmax = 42;
  double grade = 0.3;
  double own_dist = 80;    // territory: points closer to the target than to any other polygon, up to own_dist (L-inf)
  double snap_dist = 4;    // territory: ends of a region-border edge this short or shorter (dbu) merge into one point
  double face_dist = 100;  // territory cells: the part of the territory whose next-nearest polygon Q lies within
                           // face_dist is meshed as its own cell "facing Q" (needs halo >= own_dist + face_dist;
                           // 2 * face_dist <= halo makes the cells facing a target a function of its window)
  bool territory = true;   // true: mesh only the target's territory, borders shared exactly with the neighbours
                           // false: mesh the whole window (overlaps the neighbours' meshes; v0.1 behaviour)
  int smooth_iters = 6;    // Laplacian smoothing rounds (Gauss-Seidel in node order, boundary fixed)
};

// A polygon in chip coordinates (dbu), one closed ring without the repeated first point.
using Ring = std::vector<std::array<int32_t, 2>>;

struct Context {
  // standard form (canonical frame, dbu): window = [-R, w+R] x [-R, h+R]; target bbox = [0,w] x [0,h]
  i64 R = 0, w = 0, h = 0;
  std::vector<std::vector<Pt>> loops;   // merged material outlines, material on the left (outer CCW, holes CW)
  std::vector<uint8_t> loop_target;     // 1 = loop bounds the target's merged shape
  std::vector<int32_t> words;           // the exact integer list that is hashed
  uint64_t hash[2] = {0, 0};            // 128-bit MurmurHash3_x64_128 of words
  // placement: chip = anchor + T_orient^-1 (canon + shift)   (all dbu)
  int orient = 0;                       // 0..3 rotation by 90deg * k, 4..7 same then mirror x
  i64 ax = 0, ay = 0, sx = 0, sy = 0;
};

struct Mesh {
  int q = 4;
  std::vector<Pt> nodes;                       // canonical frame, units of 1/q dbu, canonical order (y, then x)
  std::vector<std::array<int32_t, 3>> tris;    // CCW, canonical order
  std::vector<uint8_t> tri_material;           // 1 = inside the mask polygons
  std::vector<uint8_t> node_kind;              // bit0 on a polygon edge, bit1 on the window boundary, bit2 on the territory border
  std::vector<std::vector<Pt>> domain;         // meshed region (territory or window), mesh units, region on the left
  std::vector<uint8_t> owned;                  // 1 = variable owned by the target
  uint64_t fingerprint[2] = {0, 0};            // 128-bit hash of nodes, tris, flags
  double min_angle_deg = 0;
  int n_ties = 0;                              // 2D exact ties met while building territories (expected 0)
  int n_front_steps = 0;
};

// Build the context of target `t` from the polygons of one layer (chip coordinates, dbu).
// Only Manhattan polygons are accepted in this version (throws otherwise).
Context make_context(const std::vector<Ring>& polys, size_t t, const Params& p);
// Build the mesh of a context. Depends only on (ctx.R, ctx.w, ctx.h, ctx.loops, ctx.loop_target, params).
Mesh make_mesh(const Context& c, const Params& p);
// Node positions in chip coordinates (dbu, may be fractional).
std::vector<std::array<double, 2>> nodes_to_chip(const Context& c, const Mesh& m);
// Exact checks: positive areas, conforming edges, area sums equal window and material areas.
std::string check_mesh(const Context& c, const Mesh& m);
// Territories (mesh units, region on the left) of every merged polygon whose box is within 2*own_dist of the
// target's box; element 0 is the target's own. Used by make_mesh; exposed for tests and drawing.
// A territory cell: label = window component it faces (-1: no other polygon within face_dist),
// material 1 inside the target polygon, 0 outside; loops in mesh units, region on the left.
struct Cell { int label; uint8_t material; std::vector<std::vector<Pt>> loops; };
std::vector<Cell> target_cells(const Context& c, const Params& p, std::set<Pt>* neighbour_vertices = nullptr,
                               std::vector<Cell>* neighbour_cells = nullptr);
std::vector<std::vector<std::vector<Pt>>> territories(const Context& c, const Params& p, int* n_ties = nullptr);

// Polygons of one layer around a target, read from the layout database.
std::vector<Ring> window_polys(const Database& db, uint64_t target, const Params& p, size_t* target_pos);

struct LayoutResult {
  std::vector<uint64_t> target;      // polygon index in the database
  std::vector<uint64_t> h0, h1;      // context hash
  std::vector<int64_t> cls;          // class id (0..n_classes-1, ordered by first member)
  std::vector<uint64_t> rep;         // representative (miss) of each target's class: smallest index = smallest quadkey
  std::vector<int32_t> orient;
  std::vector<int64_t> ax, ay, sx, sy;
  std::vector<uint64_t> f0, f1;      // mesh fingerprint (of the mesh built for this target, or of its rep when reuse)
  std::vector<int32_t> n_nodes, n_tris;
  std::vector<uint8_t> meshed;       // 1 = mesh built for this target, 0 = stamped from the representative
  int64_t n_classes = 0;
  double t_context = 0, t_mesh = 0;
  std::string first_error;
};
// Mesh every polygon of `layer` in the database. reuse = mesh only one member per hash class.
// order_seed != 0 shuffles the work order (to show the result does not depend on it).
LayoutResult mesh_layout(const Database& db, int layer, const Params& p, int threads, bool reuse,
                         uint64_t order_seed = 0, int64_t max_targets = -1);

void murmur3_128(const void* data, size_t len, uint64_t seed, uint64_t out[2]);
void apply_orient(int k, i64& x, i64& y);
int inverse_orient(int k);

}  // namespace mesh
}  // namespace bbo
