#include <functional>
// mesh.cpp: context hashing + deterministic advancing-front meshing. See mesh.hpp.
//
// Determinism rules (guide Part 17):
//  * Everything is built from the standard form only; chip coordinates never enter the mesher.
//  * Node coordinates are integers on a 1/q dbu grid; every geometric decision (orientation,
//    crossing, wedge, inside) uses exact integer arithmetic (__int128 where needed).
//  * Floating point is used only for the size field and the ideal apex, both rounded to the grid;
//    they use IEEE +,-,*,/,sqrt only (correctly rounded, so identical on every machine) and the
//    library is compiled with -ffp-contract=off (no fused multiply-add) and without fast-math.
//  * Front order: shortest edge first, ties by node numbers; candidates sorted by exact distance,
//    ties by node number. Node numbers come from the run itself, which is deterministic.
//  * Output nodes renumbered canonically (sorted by y, then x), triangles rotated/sorted.
#include "mesh.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>
#include <unordered_map>

#include "bbo_core.hpp"

namespace bbo {
namespace mesh {

using i128 = __int128;

// ------------------------------------------------------------------ hashing
static inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
static inline uint64_t fmix64(uint64_t k) {
  k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33;
  return k;
}
void murmur3_128(const void* key, size_t len, uint64_t seed, uint64_t out[2]) {
  const uint8_t* data = static_cast<const uint8_t*>(key);
  const size_t nblocks = len / 16;
  uint64_t h1 = seed, h2 = seed;
  const uint64_t c1 = 0x87c37b91114253d5ULL, c2 = 0x4cf5ad432745937fULL;
  for (size_t i = 0; i < nblocks; i++) {
    uint64_t k1, k2;
    std::memcpy(&k1, data + 16 * i, 8); std::memcpy(&k2, data + 16 * i + 8, 8);  // little endian hosts
    k1 *= c1; k1 = rotl64(k1, 31); k1 *= c2; h1 ^= k1;
    h1 = rotl64(h1, 27); h1 += h2; h1 = h1 * 5 + 0x52dce729;
    k2 *= c2; k2 = rotl64(k2, 33); k2 *= c1; h2 ^= k2;
    h2 = rotl64(h2, 31); h2 += h1; h2 = h2 * 5 + 0x38495ab5;
  }
  const uint8_t* tail = data + nblocks * 16;
  uint64_t k1 = 0, k2 = 0;
  switch (len & 15) {
    case 15: k2 ^= uint64_t(tail[14]) << 48; [[fallthrough]];
    case 14: k2 ^= uint64_t(tail[13]) << 40; [[fallthrough]];
    case 13: k2 ^= uint64_t(tail[12]) << 32; [[fallthrough]];
    case 12: k2 ^= uint64_t(tail[11]) << 24; [[fallthrough]];
    case 11: k2 ^= uint64_t(tail[10]) << 16; [[fallthrough]];
    case 10: k2 ^= uint64_t(tail[9]) << 8; [[fallthrough]];
    case 9: k2 ^= uint64_t(tail[8]); k2 *= c2; k2 = rotl64(k2, 33); k2 *= c1; h2 ^= k2; [[fallthrough]];
    case 8: k1 ^= uint64_t(tail[7]) << 56; [[fallthrough]];
    case 7: k1 ^= uint64_t(tail[6]) << 48; [[fallthrough]];
    case 6: k1 ^= uint64_t(tail[5]) << 40; [[fallthrough]];
    case 5: k1 ^= uint64_t(tail[4]) << 32; [[fallthrough]];
    case 4: k1 ^= uint64_t(tail[3]) << 24; [[fallthrough]];
    case 3: k1 ^= uint64_t(tail[2]) << 16; [[fallthrough]];
    case 2: k1 ^= uint64_t(tail[1]) << 8; [[fallthrough]];
    case 1: k1 ^= uint64_t(tail[0]); k1 *= c1; k1 = rotl64(k1, 31); k1 *= c2; h1 ^= k1;
  }
  h1 ^= uint64_t(len); h2 ^= uint64_t(len);
  h1 += h2; h2 += h1;
  h1 = fmix64(h1); h2 = fmix64(h2);
  h1 += h2; h2 += h1;
  out[0] = h1; out[1] = h2;
}

// ------------------------------------------------------------------ orientation (D4 group)
void apply_orient(int k, i64& x, i64& y) {
  i64 a = x, b = y;
  switch (k & 3) {
    case 0: x = a; y = b; break;
    case 1: x = -b; y = a; break;
    case 2: x = -a; y = -b; break;
    case 3: x = b; y = -a; break;
  }
  if (k >= 4) x = -x;
}
int inverse_orient(int k) {
  for (int j = 0; j < 8; ++j) {
    i64 x = 1, y = 2; apply_orient(k, x, y); apply_orient(j, x, y);
    if (x == 1 && y == 2) return j;
  }
  return 0;
}

// ------------------------------------------------------------------ context
static void canonical_loop(std::vector<Pt>& L) {
  // drop collinear points (both directions), then start at the lowest, then leftmost point
  bool changed = true;
  while (changed && L.size() > 3) {
    changed = false;
    for (size_t i = 0; i < L.size(); ++i) {
      const Pt& a = L[(i + L.size() - 1) % L.size()];
      const Pt& b = L[i];
      const Pt& c = L[(i + 1) % L.size()];
      i128 cr = i128(b.x - a.x) * (c.y - b.y) - i128(b.y - a.y) * (c.x - b.x);
      if (cr == 0 || b == a) { L.erase(L.begin() + i); changed = true; break; }
    }
  }
  size_t s = size_t(std::min_element(L.begin(), L.end()) - L.begin());
  std::rotate(L.begin(), L.begin() + s, L.end());
}

static bool loop_less(const std::vector<Pt>& a, const std::vector<Pt>& b) {
  if (!(a[0] == b[0])) return a[0] < b[0];
  if (a.size() != b.size()) return a.size() < b.size();
  for (size_t i = 0; i < a.size(); ++i)
    if (!(a[i] == b[i])) return a[i] < b[i];
  return false;
}

Context make_context(const std::vector<Ring>& polys_in, size_t t, const Params& p) {
  if (t >= polys_in.size()) throw std::runtime_error("target index out of range");
  // clean rings: drop repeated points (incl. a closing point), check Manhattan
  std::vector<std::vector<Pt>> P(polys_in.size());
  for (size_t k = 0; k < polys_in.size(); ++k) {
    auto& r = P[k];
    for (auto& v : polys_in[k]) {
      Pt q{v[0], v[1]};
      if (r.empty() || !(r.back() == q)) r.push_back(q);
    }
    while (r.size() > 1 && r.front() == r.back()) r.pop_back();
    for (size_t i = 0; i < r.size(); ++i) {
      const Pt &a = r[i], &b = r[(i + 1) % r.size()];
      if (a.x != b.x && a.y != b.y)
        throw std::runtime_error("non-Manhattan polygon: this version merges Manhattan layouts only");
    }
  }
  const auto& T = P[t];
  if (T.size() < 3) throw std::runtime_error("degenerate target polygon");
  i64 tx0 = T[0].x, ty0 = T[0].y, tx1 = tx0, ty1 = ty0;
  for (auto& v : T) { tx0 = std::min(tx0, v.x); ty0 = std::min(ty0, v.y); tx1 = std::max(tx1, v.x); ty1 = std::max(ty1, v.y); }
  const i64 R = p.halo;
  const i64 W0 = tx0 - R, W1 = tx1 + R, H0 = ty0 - R, H1 = ty1 + R;

  // compressed grid over the window
  std::vector<i64> xs{W0, W1}, ys{H0, H1};
  for (auto& r : P)
    for (auto& v : r) {
      if (v.x > W0 && v.x < W1) xs.push_back(v.x);
      if (v.y > H0 && v.y < H1) ys.push_back(v.y);
    }
  std::sort(xs.begin(), xs.end()); xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
  std::sort(ys.begin(), ys.end()); ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
  const size_t nx = xs.size() - 1, ny = ys.size() - 1;
  std::vector<uint8_t> fill(nx * ny, 0), tfill(nx * ny, 0);

  auto raster = [&](const std::vector<Pt>& r, std::vector<uint8_t>& out) {
    struct VE { i64 x, ylo, yhi; int s; };
    std::vector<VE> ve;
    i64 rylo = r[0].y, ryhi = r[0].y;
    for (size_t i = 0; i < r.size(); ++i) {
      const Pt &a = r[i], &b = r[(i + 1) % r.size()];
      rylo = std::min(rylo, a.y); ryhi = std::max(ryhi, a.y);
      if (a.x == b.x && a.y != b.y) ve.push_back({a.x, std::min(a.y, b.y), std::max(a.y, b.y), b.y > a.y ? 1 : -1});
    }
    std::vector<std::pair<i64, int>> cr;
    for (size_t j = 0; j < ny; ++j) {
      i64 yc2 = ys[j] + ys[j + 1];
      if (yc2 <= 2 * rylo || yc2 >= 2 * ryhi) continue;
      cr.clear();
      for (auto& e : ve) if (2 * e.ylo < yc2 && yc2 < 2 * e.yhi) cr.push_back({e.x, e.s});
      std::sort(cr.begin(), cr.end());
      int w = 0;
      for (size_t k = 0; k + 1 < cr.size(); ++k) {
        w -= cr[k].second;
        if (w == 0) continue;
        i64 lo = std::max(cr[k].first, W0), hi = std::min(cr[k + 1].first, W1);
        if (lo >= hi) continue;
        size_t i0 = size_t(std::lower_bound(xs.begin(), xs.end(), lo) - xs.begin());
        size_t i1 = size_t(std::lower_bound(xs.begin(), xs.end(), hi) - xs.begin());
        for (size_t i = i0; i < i1; ++i) out[j * nx + i] = 1;
      }
    }
  };
  for (auto& r : P) if (r.size() >= 3) raster(r, fill);
  raster(T, tfill);

  // connected components (4-neighbour) of the merged material
  std::vector<int> comp(nx * ny, -1);
  std::vector<uint8_t> comp_target;
  {
    std::vector<size_t> st;
    for (size_t c0 = 0; c0 < nx * ny; ++c0) {
      if (!fill[c0] || comp[c0] >= 0) continue;
      int id = int(comp_target.size()); comp_target.push_back(0);
      st.push_back(c0); comp[c0] = id;
      while (!st.empty()) {
        size_t c = st.back(); st.pop_back();
        if (tfill[c]) comp_target[id] = 1;
        size_t i = c % nx, j = c / nx;
        size_t nb[4]; int n = 0;
        if (i > 0) nb[n++] = c - 1;
        if (i + 1 < nx) nb[n++] = c + 1;
        if (j > 0) nb[n++] = c - nx;
        if (j + 1 < ny) nb[n++] = c + nx;
        for (int k = 0; k < n; ++k) if (fill[nb[k]] && comp[nb[k]] < 0) { comp[nb[k]] = id; st.push_back(nb[k]); }
      }
    }
  }

  // boundary edges, material on the left
  struct BE { Pt a, b; int comp; };
  std::vector<BE> be;
  auto filled = [&](i64 i, i64 j) { return i >= 0 && j >= 0 && i < i64(nx) && j < i64(ny) && fill[size_t(j) * nx + size_t(i)]; };
  for (size_t j = 0; j < ny; ++j)
    for (size_t i = 0; i < nx; ++i) {
      if (!fill[j * nx + i]) continue;
      int c = comp[j * nx + i];
      i64 x0 = xs[i], x1 = xs[i + 1], y0 = ys[j], y1 = ys[j + 1];
      if (!filled(i64(i), i64(j) - 1)) be.push_back({{x0, y0}, {x1, y0}, c});
      if (!filled(i64(i) + 1, i64(j))) be.push_back({{x1, y0}, {x1, y1}, c});
      if (!filled(i64(i), i64(j) + 1)) be.push_back({{x1, y1}, {x0, y1}, c});
      if (!filled(i64(i) - 1, i64(j))) be.push_back({{x0, y1}, {x0, y0}, c});
    }
  std::map<Pt, std::vector<int>> outgoing;
  for (int e = 0; e < int(be.size()); ++e) outgoing[be[e].a].push_back(e);
  std::vector<uint8_t> used(be.size(), 0);
  std::vector<std::vector<Pt>> loops;
  std::vector<uint8_t> ltarget;
  for (int s = 0; s < int(be.size()); ++s) {
    if (used[s]) continue;
    std::vector<Pt> L;
    int cur = s;
    for (;;) {
      used[cur] = 1; L.push_back(be[cur].a);
      const Pt& v = be[cur].b;
      i64 dx = be[cur].b.x - be[cur].a.x, dy = be[cur].b.y - be[cur].a.y;
      int best = -1, bestc = -2;
      for (int e : outgoing[v]) {
        i64 ex = be[e].b.x - be[e].a.x, ey = be[e].b.y - be[e].a.y;
        i128 cr = i128(dx) * ey - i128(dy) * ex;
        int c = cr > 0 ? 1 : (cr == 0 ? 0 : -1);   // prefer left turn: keeps diagonal touches apart
        if (c > bestc) { bestc = c; best = e; }
      }
      if (best < 0) throw std::runtime_error("open boundary while tracing");
      if (best == s) break;
      if (used[best]) throw std::runtime_error("boundary tracing revisited an edge");
      cur = best;
    }
    canonical_loop(L);
    loops.push_back(std::move(L));
    ltarget.push_back(comp_target[be[s].comp]);
  }

  // anchor frame
  for (auto& L : loops) for (auto& v : L) { v.x -= tx0; v.y -= ty0; }
  const i64 w = tx1 - tx0, h = ty1 - ty0;

  Context best;
  bool have = false;
  const int nk = p.fold_orient ? 8 : 1;
  for (int k = 0; k < nk; ++k) {
    i64 mx = INT64_MAX, my = INT64_MAX;
    i64 cx[4] = {0, w, w, 0}, cy[4] = {0, 0, h, h};
    for (int i = 0; i < 4; ++i) { apply_orient(k, cx[i], cy[i]); mx = std::min(mx, cx[i]); my = std::min(my, cy[i]); }
    std::vector<std::pair<std::vector<Pt>, uint8_t>> TL;
    for (size_t li = 0; li < loops.size(); ++li) {
      std::vector<Pt> L = loops[li];
      for (auto& v : L) { apply_orient(k, v.x, v.y); v.x -= mx; v.y -= my; }
      if (k >= 4) std::reverse(L.begin(), L.end());   // a mirror flips orientation: keep material on the left
      canonical_loop(L);
      TL.push_back({std::move(L), ltarget[li]});
    }
    std::sort(TL.begin(), TL.end(), [](const auto& a, const auto& b) {
      if (loop_less(a.first, b.first)) return true;
      if (loop_less(b.first, a.first)) return false;
      return a.second < b.second;
    });
    Context c;
    c.R = R; c.w = (k & 1) ? h : w; c.h = (k & 1) ? w : h;
    c.orient = k; c.ax = tx0; c.ay = ty0; c.sx = mx; c.sy = my;
    c.words = {1, int32_t(R), int32_t(c.w), int32_t(c.h), int32_t(TL.size())};
    for (auto& [L, tg] : TL) {
      c.words.push_back(tg); c.words.push_back(int32_t(L.size()));
      for (auto& v : L) { c.words.push_back(int32_t(v.x)); c.words.push_back(int32_t(v.y)); }
      c.loops.push_back(L); c.loop_target.push_back(tg);
    }
    if (!have || c.words < best.words) { best = std::move(c); have = true; }
  }
  murmur3_128(best.words.data(), best.words.size() * 4, 0x0BB0, best.hash);
  return best;
}

// ------------------------------------------------------------------ geometry helpers
static inline i128 orient(const Pt& a, const Pt& b, const Pt& c) {
  return i128(b.x - a.x) * (c.y - a.y) - i128(b.y - a.y) * (c.x - a.x);
}
static inline int sgn(i128 v) { return v > 0 ? 1 : (v < 0 ? -1 : 0); }
static inline bool on_seg(const Pt& a, const Pt& b, const Pt& p) {   // p on closed segment ab (collinear assumed)
  return std::min(a.x, b.x) <= p.x && p.x <= std::max(a.x, b.x) && std::min(a.y, b.y) <= p.y && p.y <= std::max(a.y, b.y);
}
static bool seg_touch(const Pt& a, const Pt& b, const Pt& c, const Pt& d) {   // closed segments meet
  int o1 = sgn(orient(a, b, c)), o2 = sgn(orient(a, b, d)), o3 = sgn(orient(c, d, a)), o4 = sgn(orient(c, d, b));
  if (o1 != o2 && o3 != o4) return true;
  if (o1 == 0 && on_seg(a, b, c)) return true;
  if (o2 == 0 && on_seg(a, b, d)) return true;
  if (o3 == 0 && on_seg(c, d, a)) return true;
  if (o4 == 0 && on_seg(c, d, b)) return true;
  return false;
}
// exact comparison of CCW angles measured from u: is angle(u -> v) < angle(u -> w)? angles in [0, 2pi)
struct AngKey { int half; i128 d, c; };
static inline AngKey ang_key(i64 ux, i64 uy, i64 vx, i64 vy) {
  i128 d = i128(ux) * vx + i128(uy) * vy, c = i128(ux) * vy - i128(uy) * vx;
  return {(c < 0 || (c == 0 && d < 0)) ? 1 : 0, d, c};
}
static inline int ang_cmp(const AngKey& a, const AngKey& b) {   // -1, 0, 1
  if (a.half != b.half) return a.half < b.half ? -1 : 1;
  // same half-plane: compare by cross product of (d, c) vectors. Values reach ~1e16, product ~1e32: fits i128.
  i128 cr = a.d * b.c - a.c * b.d;
  if (cr > 0) return -1;
  if (cr < 0) return 1;
  return 0;
}
static inline bool ang_zero(const AngKey& a) { return a.half == 0 && a.c == 0; }

static double seg_dist2(double px, double py, const Pt& a, const Pt& b) {
  double ax = double(a.x), ay = double(a.y), bx = double(b.x), by = double(b.y);
  double vx = bx - ax, vy = by - ay, wx = px - ax, wy = py - ay;
  double L2 = vx * vx + vy * vy, t = L2 > 0 ? (vx * wx + vy * wy) / L2 : 0.0;
  if (t < 0) t = 0; else if (t > 1) t = 1;
  double dx = wx - t * vx, dy = wy - t * vy;
  return dx * dx + dy * dy;
}
// triangle shape quality 2A / (l1^2 + l2^2 + l3^2) kept as an exact fraction (1/(2 sqrt 3) for equilateral)
struct Qual {
  i128 num = 0, den = 1;
  bool better(const Qual& o) const { return num * o.den > o.num * den; }
  bool scaled_better(const Qual& o, int a, int b) const { return num * o.den * a > o.num * den * b; }
};
static Qual quality(const Pt& A, const Pt& B, const Pt& C) {
  i128 a2 = i128(B.x - A.x) * (C.y - A.y) - i128(B.y - A.y) * (C.x - A.x);
  auto l2 = [](const Pt& u, const Pt& v) { i128 dx = u.x - v.x, dy = u.y - v.y; return dx * dx + dy * dy; };
  return {a2, l2(A, B) + l2(B, C) + l2(C, A)};
}
static double min_angle(const Pt& A, const Pt& B, const Pt& C) {   // degrees
  const Pt* P[3] = {&A, &B, &C};
  double m = 180;
  for (int k = 0; k < 3; ++k) {
    const Pt &p = *P[k], &q = *P[(k + 1) % 3], &r = *P[(k + 2) % 3];
    double ux = double(q.x - p.x), uy = double(q.y - p.y), vx = double(r.x - p.x), vy = double(r.y - p.y);
    m = std::min(m, std::atan2(std::fabs(ux * vy - uy * vx), ux * vx + uy * vy) * (180.0 / M_PI));
  }
  return m;
}
static int winding(const std::vector<std::vector<Pt>>& loops, const std::vector<uint8_t>* sel, i64 px, i64 py, i64 scale_num) {
  // winding number of point (px, py) (in units 1/scale_num of loop units) w.r.t. loops; point not on edges
  int w = 0;
  for (size_t li = 0; li < loops.size(); ++li) {
    if (sel && !(*sel)[li]) continue;
    const auto& L = loops[li];
    for (size_t i = 0; i < L.size(); ++i) {
      Pt a{L[i].x * scale_num, L[i].y * scale_num}, b{L[(i + 1) % L.size()].x * scale_num, L[(i + 1) % L.size()].y * scale_num};
      Pt p{px, py};
      if (a.y <= py) { if (b.y > py && orient(a, b, p) > 0) ++w; }
      else { if (b.y <= py && orient(a, b, p) < 0) --w; }
    }
  }
  return w;
}


// ------------------------------------------------------------------ territories
// Territory of a merged polygon P: points x with K_P(x) <=lex K_O(x) for every other polygon O and
// M_P(x) <= own_dist, where K(x) = (M, m) = (max, min) of the x- and y-gaps from x to the nearest
// rectangle of the polygon: L-infinity distance first, ties broken by the Euclidean one. Every border
// is then made of lines x = k/2, y = k/2, x +- y = k (k integer dbu), so every vertex sits exactly on
// the 1/2 dbu grid and two neighbours compute bit-identical borders with integer arithmetic only.
namespace {
struct Lin { i64 a, b, c; i128 at(const Pt& p) const { return i128(a) * p.x + i128(b) * p.y + c; } };
inline Lin lsub(const Lin& u, const Lin& v) { return {u.a - v.a, u.b - v.b, u.c - v.c}; }
inline Lin lneg(const Lin& u) { return {-u.a, -u.b, -u.c}; }
struct Piece { std::vector<Lin> hp; Lin M, m; };
struct TRect { i64 x0, y0, x1, y1; int comp; };
using Poly = std::vector<Pt>;

// the 13 convex pieces of the plane where a rectangle's key (M, m) is linear
std::vector<Piece> rect_pieces(const TRect& r) {
  std::vector<Piece> P;
  const Lin Z{0, 0, 0};
  const Lin gxL{-1, 0, r.x0}, gxR{1, 0, -r.x1}, gyB{0, -1, r.y0}, gyT{0, 1, -r.y1};
  const Lin inX0{1, 0, -r.x0}, inX1{-1, 0, r.x1}, inY0{0, 1, -r.y0}, inY1{0, -1, r.y1};
  P.push_back({{inX0, inX1, inY0, inY1}, Z, Z});
  P.push_back({{gxL, inY0, inY1}, gxL, Z});
  P.push_back({{gxR, inY0, inY1}, gxR, Z});
  P.push_back({{gyB, inX0, inX1}, gyB, Z});
  P.push_back({{gyT, inX0, inX1}, gyT, Z});
  auto corner = [&](const Lin& gx, const Lin& gy) {
    Lin d = lsub(gx, gy);
    P.push_back({{gx, gy, d}, gx, gy});
    P.push_back({{gx, gy, lneg(d)}, gy, gx});
  };
  corner(gxL, gyB); corner(gxR, gyB); corner(gxL, gyT); corner(gxR, gyT);
  return P;
}
i64 rdiv_sym(i128 s, i128 d) {   // round(s/d), halves away from zero, d != 0
  if (d < 0) { s = -s; d = -d; }
  return s >= 0 ? i64((2 * s + d) / (2 * d)) : -i64((-2 * s + d) / (2 * d));
}
i64 rdiv_even(i128 s, i128 d) {   // round(s/d), halves to even, d > 0
  i128 f = s / d, r = s % d;
  if (r < 0) { r += d; f -= 1; }   // floor
  if (2 * r > d || (2 * r == d && (f & 1))) f += 1;
  return i64(f);
}
Poly clip_hp(const Poly& in, const Lin& L, bool& inexact) {
  Poly out;
  const size_t n = in.size();
  for (size_t i = 0; i < n; ++i) {
    const Pt &P = in[i], &Q = in[(i + 1) % n];
    i128 fP = L.at(P), fQ = L.at(Q);
    if (fP >= 0) out.push_back(P);
    if ((fP > 0 && fQ < 0) || (fP < 0 && fQ > 0)) {
      i128 den = fP - fQ, nx = i128(Q.x - P.x) * fP, ny = i128(Q.y - P.y) * fP;
      if (nx % den != 0 || ny % den != 0) inexact = true;
      out.push_back({P.x + rdiv_sym(nx, den), P.y + rdiv_sym(ny, den)});
    }
  }
  Poly o2;
  for (auto& v : out) if (o2.empty() || !(o2.back() == v)) o2.push_back(v);
  while (o2.size() > 1 && o2.front() == o2.back()) o2.pop_back();
  i128 a2 = 0;
  for (size_t i = 0; i < o2.size(); ++i) a2 += i128(o2[i].x) * o2[(i + 1) % o2.size()].y - i128(o2[(i + 1) % o2.size()].x) * o2[i].y;
  if (o2.size() < 3 || a2 <= 0) o2.clear();
  return o2;
}

// Material of the standard form as rectangles (mesh units) with a component id per merged polygon.
std::vector<TRect> material_rects(const Context& c, i64 q, int& tcomp, int& ncomp) {
  std::vector<i64> xs, ys;
  for (auto& L : c.loops) for (auto& v : L) { xs.push_back(v.x * q); ys.push_back(v.y * q); }
  std::sort(xs.begin(), xs.end()); xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
  std::sort(ys.begin(), ys.end()); ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
  tcomp = -1; ncomp = 0;
  if (xs.size() < 2 || ys.size() < 2) return {};
  const size_t nx = xs.size() - 1, ny = ys.size() - 1;
  std::vector<int> wind(nx * ny, 0);
  for (auto& L : c.loops)
    for (size_t i = 0; i < L.size(); ++i) {   // vertical edges: winding to the right of them
      Pt a{L[i].x * q, L[i].y * q}, b{L[(i + 1) % L.size()].x * q, L[(i + 1) % L.size()].y * q};
      if (a.x != b.x) continue;
      int sgn_ = b.y > a.y ? 1 : -1;
      size_t i0 = size_t(std::lower_bound(xs.begin(), xs.end(), a.x) - xs.begin());
      size_t j0 = size_t(std::lower_bound(ys.begin(), ys.end(), std::min(a.y, b.y)) - ys.begin());
      size_t j1 = size_t(std::lower_bound(ys.begin(), ys.end(), std::max(a.y, b.y)) - ys.begin());
      for (size_t j = j0; j < j1; ++j) for (size_t i = i0; i < nx; ++i) wind[j * nx + i] -= sgn_;
    }
  std::vector<int> comp(nx * ny, -1);
  std::vector<size_t> st;
  for (size_t c0 = 0; c0 < nx * ny; ++c0) {
    if (!wind[c0] || comp[c0] >= 0) continue;
    int id = ncomp++;
    comp[c0] = id; st.push_back(c0);
    while (!st.empty()) {
      size_t cc = st.back(); st.pop_back();
      size_t i = cc % nx, j = cc / nx;
      size_t nb[4]; int k = 0;
      if (i > 0) nb[k++] = cc - 1;
      if (i + 1 < nx) nb[k++] = cc + 1;
      if (j > 0) nb[k++] = cc - nx;
      if (j + 1 < ny) nb[k++] = cc + nx;
      for (int t = 0; t < k; ++t) if (wind[nb[t]] && comp[nb[t]] < 0) { comp[nb[t]] = id; st.push_back(nb[t]); }
    }
  }
  // the target's component: the cell on the material side of a target loop's first edge
  for (size_t li = 0; li < c.loops.size() && tcomp < 0; ++li) {
    if (!c.loop_target[li]) continue;
    const auto& L = c.loops[li];
    Pt a{L[0].x * q, L[0].y * q}, b{L[1 % L.size()].x * q, L[1 % L.size()].y * q};
    auto ix = [&](i64 v) { return size_t(std::lower_bound(xs.begin(), xs.end(), v) - xs.begin()); };
    auto iy = [&](i64 v) { return size_t(std::lower_bound(ys.begin(), ys.end(), v) - ys.begin()); };
    size_t i, j;
    if (a.y == b.y) { i = ix(std::min(a.x, b.x)); j = b.x > a.x ? iy(a.y) : iy(a.y) - 1; }
    else { j = iy(std::min(a.y, b.y)); i = b.y > a.y ? ix(a.x) - 1 : ix(a.x); }
    if (i < nx && j < ny) tcomp = comp[j * nx + i];
  }
  std::vector<TRect> R;
  for (size_t j = 0; j < ny; ++j)
    for (size_t i = 0; i < nx;) {
      if (!wind[j * nx + i]) { ++i; continue; }
      size_t k = i;
      while (k < nx && wind[j * nx + k] && comp[j * nx + k] == comp[j * nx + i]) ++k;
      R.push_back({xs[i], ys[j], xs[k], ys[j + 1], comp[j * nx + i]});
      i = k;
    }
  return R;
}
// Exact union of convex CCW pieces with disjoint interiors: split every edge at every piece vertex
// lying on it, cancel opposite directed sub-edges, chain the rest into loops (material on the left;
// at a vertex with several outgoing edges take the leftmost turn so touching loops stay separate).
std::vector<std::vector<Pt>> union_loops(const std::vector<Poly>& parts) {
  std::set<Pt> V;
  for (auto& pc : parts) for (auto& v : pc) V.insert(v);
  std::map<std::pair<Pt, Pt>, int> E;
  for (auto& pc : parts)
    for (size_t i = 0; i < pc.size(); ++i) {
      const Pt a = pc[i], b = pc[(i + 1) % pc.size()];
      std::vector<Pt> cut{a, b};
      const Pt lo = std::min(a, b), hi = std::max(a, b);
      for (auto it = V.lower_bound(lo); it != V.end() && !(hi < *it); ++it)
        if (!(*it == a) && !(*it == b) && orient(a, b, *it) == 0 && on_seg(a, b, *it)) cut.push_back(*it);
      std::sort(cut.begin(), cut.end(), [&](const Pt& u, const Pt& v) {
        return i128(u.x - a.x) * (u.x - a.x) + i128(u.y - a.y) * (u.y - a.y) < i128(v.x - a.x) * (v.x - a.x) + i128(v.y - a.y) * (v.y - a.y);
      });
      for (size_t k = 0; k + 1 < cut.size(); ++k) {
        auto rev = E.find({cut[k + 1], cut[k]});
        if (rev != E.end()) { if (--rev->second == 0) E.erase(rev); }
        else ++E[{cut[k], cut[k + 1]}];
      }
    }
  std::multimap<Pt, Pt> out;
  for (auto& [e, n] : E) for (int k = 0; k < n; ++k) out.insert({e.first, e.second});
  std::vector<std::vector<Pt>> loops;
  while (!out.empty()) {
    auto it = out.begin();
    const Pt start = it->first;
    Pt prev = it->first, curp = it->second;
    out.erase(it);
    std::vector<Pt> L{start};
    while (!(curp == start)) {
      L.push_back(curp);
      auto rg = out.equal_range(curp);
      if (rg.first == rg.second) throw std::runtime_error("territory union: open boundary chain");
      auto best = rg.first;
      for (auto jt = std::next(rg.first); jt != rg.second; ++jt) {   // leftmost turn: clockwise from the way back
        auto ang = [&](const Pt& w) { return ang_key(w.x - curp.x, w.y - curp.y, prev.x - curp.x, prev.y - curp.y); };
        if (ang_cmp(ang(jt->second), ang(best->second)) < 0) best = jt;
      }
      prev = curp; curp = best->second;
      out.erase(best);
    }
    canonical_loop(L);
    if (L.size() >= 3) loops.push_back(std::move(L));
  }
  return loops;
}

i64 rect_gap(const TRect& a, const TRect& b) {   // L-inf gap between two rectangles
  i64 gx = std::max<i64>({a.x0 - b.x1, b.x0 - a.x1, 0}), gy = std::max<i64>({a.y0 - b.y1, b.y0 - a.y1, 0});
  return std::max(gx, gy);
}
}  // namespace

namespace {
// Pieces (convex, disjoint interiors, exact) of the region where a rectangle of component P is closer
// than every other rectangle (rectangles of component `excl` ignored), within L-inf distance D.
// half-planes of a convex CCW polygon (interior on the left of every edge)
std::vector<Lin> poly_hps(const Poly& P) {
  std::vector<Lin> h;
  for (size_t i = 0; i < P.size(); ++i) {
    const Pt a = P[i], b = P[(i + 1) % P.size()];
    const i64 dx = b.x - a.x, dy = b.y - a.y;
    const i64 g = std::max<i64>(1, std::gcd(std::llabs(dx), std::llabs(dy)));
    h.push_back({-dy / g, dx / g, (dy / g) * a.x - (dx / g) * a.y});
  }
  return h;
}
struct BBox { i64 x0, y0, x1, y1; };
BBox bbox_of(const Poly& P) {
  BBox b{INT64_MAX, INT64_MAX, INT64_MIN, INT64_MIN};
  for (auto& v : P) { b.x0 = std::min(b.x0, v.x); b.y0 = std::min(b.y0, v.y); b.x1 = std::max(b.x1, v.x); b.y1 = std::max(b.y1, v.y); }
  return b;
}
inline bool bb_overlap(const BBox& a, const BBox& b) { return a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1; }
// A minus convex B, as convex pieces with disjoint interiors
void poly_diff(const Poly& A, const std::vector<Lin>& Bh, std::vector<Poly>& out, bool& inexact) {
  Poly cur = A;
  for (const Lin& h : Bh) {
    Poly o = clip_hp(cur, lneg(h), inexact);
    if (!o.empty()) out.push_back(std::move(o));
    cur = clip_hp(cur, h, inexact);
    if (cur.empty()) return;
  }
}
// pieces of A that lie inside the union of the convex pieces Bs (rest dropped), or outside it (keep_in = false)
std::vector<Poly> split_by(const std::vector<Poly>& A, const std::vector<Poly>& Bs, bool keep_in, bool& inexact) {
  std::vector<BBox> bb; std::vector<std::vector<Lin>> bh;
  for (auto& b : Bs) { bb.push_back(bbox_of(b)); bh.push_back(poly_hps(b)); }
  std::vector<Poly> out;
  for (const Poly& a : A) {
    const BBox ab = bbox_of(a);
    if (keep_in) {
      for (size_t k = 0; k < Bs.size(); ++k) {
        if (!bb_overlap(ab, bb[k])) continue;
        Poly x = a;
        for (auto& h : bh[k]) { x = clip_hp(x, h, inexact); if (x.empty()) break; }
        if (!x.empty()) out.push_back(std::move(x));
      }
    } else {
      std::vector<Poly> rem{a};
      for (size_t k = 0; k < Bs.size() && !rem.empty(); ++k) {
        if (!bb_overlap(ab, bb[k])) continue;
        std::vector<Poly> nx;
        for (auto& x : rem) {
          if (!bb_overlap(bbox_of(x), bb[k])) { nx.push_back(x); continue; }
          poly_diff(x, bh[k], nx, inexact);
        }
        rem = std::move(nx);
      }
      for (auto& x : rem) out.push_back(std::move(x));
    }
  }
  return out;
}
std::vector<Poly> region_pieces(const std::vector<TRect>& R, int P, int excl, i64 D, int& ties, bool& inexact) {
  std::vector<Poly> parts;
  for (const TRect& r : R) {
    if (r.comp != P) continue;
    Poly B{{r.x0 - D, r.y0 - D}, {r.x1 + D, r.y0 - D}, {r.x1 + D, r.y1 + D}, {r.x0 - D, r.y1 + D}};
    std::vector<std::pair<Poly, Piece>> rp;
    for (auto& pc : rect_pieces(r)) {
      Poly poly = B;
      for (auto& h : pc.hp) { poly = clip_hp(poly, h, inexact); if (poly.empty()) break; }
      if (!poly.empty()) rp.push_back({std::move(poly), pc});
    }
    // pieces of B where r is closer than every other rectangle (other rectangles of P included, so the
    // pieces of different rectangles of P do not overlap), refined neighbour by neighbour
    std::vector<Poly> cur{B};
    for (const TRect& s : R) {
      if (&s == &r || s.comp == excl || rect_gap(r, s) > 2 * D) continue;
      auto sp = rect_pieces(s);
      std::vector<std::vector<Lin>> W;   // convex cells (half-plane lists) where r beats s
      for (auto& [poly, pr] : rp)
        for (auto& ps : sp) {
          Poly cell = poly;
          for (auto& h : ps.hp) { cell = clip_hp(cell, h, inexact); if (cell.empty()) break; }
          if (cell.empty()) continue;
          std::vector<Lin> hl = pr.hp;
          hl.insert(hl.end(), ps.hp.begin(), ps.hp.end());
          Lin dM = lsub(ps.M, pr.M);
          Lin cond = dM;
          if (dM.a == 0 && dM.b == 0) {
            if (dM.c < 0) continue;
            if (dM.c > 0) { W.push_back(std::move(hl)); continue; }
            cond = lsub(ps.m, pr.m);
            if (cond.a == 0 && cond.b == 0) {
              if (cond.c < 0) continue;
              if (cond.c == 0) {   // exact tie on an area: smaller (y0, x0) rectangle wins
                if (s.comp != P) ++ties;
                if (std::make_pair(r.y0, r.x0) > std::make_pair(s.y0, s.x0)) continue;
              }
              W.push_back(std::move(hl)); continue;
            }
          }
          if (clip_hp(cell, cond, inexact).empty()) continue;
          hl.push_back(cond);
          W.push_back(std::move(hl));
        }
      std::vector<Poly> nxt;
      for (const Poly& pc : cur)
        for (const auto& hl : W) {
          Poly x = pc;
          for (auto& h : hl) { x = clip_hp(x, h, inexact); if (x.empty()) break; }
          if (!x.empty()) nxt.push_back(std::move(x));
        }
      cur = std::move(nxt);
      if (cur.empty()) break;
    }
    for (auto& pc : cur) parts.push_back(std::move(pc));
  }
  return parts;
}
}  // namespace

std::vector<std::vector<std::vector<Pt>>> territories(const Context& c, const Params& p, int* n_ties) {
  const i64 q = p.q, D = std::llround(p.own_dist * q);
  if (c.R * q < 2 * D) throw std::runtime_error("territory mode needs halo >= 2 * own_dist");
  int tcomp = -1, ncomp = 0;
  std::vector<TRect> R = material_rects(c, q, tcomp, ncomp);
  if (tcomp < 0) throw std::runtime_error("target component not found");
  std::vector<TRect> cb(size_t(ncomp), TRect{INT64_MAX, INT64_MAX, INT64_MIN, INT64_MIN, 0});
  for (auto& r : R) {
    auto& b = cb[size_t(r.comp)];
    b.x0 = std::min(b.x0, r.x0); b.y0 = std::min(b.y0, r.y0); b.x1 = std::max(b.x1, r.x1); b.y1 = std::max(b.y1, r.y1);
  }
  std::vector<int> want{tcomp};
  for (int k = 0; k < ncomp; ++k) if (k != tcomp && rect_gap(cb[size_t(k)], cb[size_t(tcomp)]) <= 2 * D) want.push_back(k);
  int ties = 0;
  bool inexact = false;
  std::vector<std::vector<std::vector<Pt>>> out;
  for (int P : want) {
    std::vector<Poly> parts = region_pieces(R, P, -1, D, ties, inexact);
    std::vector<std::vector<Pt>> loops = union_loops(parts);
    std::sort(loops.begin(), loops.end(), loop_less);
    out.push_back(std::move(loops));
  }
  if (inexact) throw std::runtime_error("territory vertex off the 1/2 dbu grid (q must be even)");
  if (n_ties) *n_ties = ties;
  return out;
}

namespace {
i128 area2(const std::vector<Pt>& L) {
  i128 a = 0;
  for (size_t i = 0; i < L.size(); ++i) a += i128(L[i].x) * L[(i + 1) % L.size()].y - i128(L[(i + 1) % L.size()].x) * L[i].y;
  return a;
}
double perim(const std::vector<std::vector<Pt>>& loops) {
  double s = 0;
  for (auto& L : loops)
    for (size_t i = 0; i < L.size(); ++i) {
      const Pt a = L[i], b = L[(i + 1) % L.size()];
      s += std::sqrt(double(b.x - a.x) * double(b.x - a.x) + double(b.y - a.y) * double(b.y - a.y));
    }
  return s;
}
// one cell per connected piece: each outer (CCW) loop with the holes (CW loops) directly inside it
std::vector<Cell> split_components(const std::vector<Cell>& in) {
  std::vector<Cell> out;
  for (const Cell& c : in) {
    std::vector<size_t> outer, holes;
    for (size_t i = 0; i < c.loops.size(); ++i) (area2(c.loops[i]) > 0 ? outer : holes).push_back(i);
    std::vector<Cell> comp;
    for (size_t i : outer) comp.push_back({c.label, c.material, {c.loops[i]}});
    for (size_t h : holes) {
      const auto& H = c.loops[h];
      // a point just left of the hole's first edge (inside the cell), 4x scale
      const Pt a = H[0], b = H[1 % H.size()];
      const i64 dx = b.x - a.x, dy = b.y - a.y;
      const i64 px = 2 * (a.x + b.x) - (dy > 0) + (dy < 0), py = 2 * (a.y + b.y) + (dx > 0) - (dx < 0);
      int best = -1; i128 barea = 0;
      for (size_t k = 0; k < comp.size(); ++k) {
        if (winding({comp[k].loops[0]}, nullptr, px, py, 4) == 0) continue;
        i128 ar = area2(comp[k].loops[0]);
        if (best < 0 || ar < barea) { best = int(k); barea = ar; }
      }
      if (best < 0) throw std::runtime_error("cell hole without an outer loop");
      comp[size_t(best)].loops.push_back(H);
    }
    for (auto& x : comp) out.push_back(std::move(x));
  }
  return out;
}
// true if region loops A and B share at least one point (A's vertices on B's edges or vice versa)
bool loops_touch(const std::vector<std::vector<Pt>>& A, const std::vector<std::vector<Pt>>& B) {
  auto on = [](const std::vector<std::vector<Pt>>& X, const Pt& v) {
    for (auto& L : X)
      for (size_t i = 0; i < L.size(); ++i) {
        const Pt a = L[i], b = L[(i + 1) % L.size()];
        if (orient(a, b, v) == 0 && on_seg(a, b, v)) return true;
      }
    return false;
  };
  for (auto& L : A) for (auto& v : L) if (on(B, v)) return true;
  for (auto& L : B) for (auto& v : L) if (on(A, v)) return true;
  return false;
}
// Merge every small thin cell (mean width 2 * area / perimeter below hmin / 2) into the neighbouring
// facing cell (never the rest cell) of the same material with which it shares the longest border. Exact geometry, fixed order: same result wherever
// the same cells are built.
std::vector<Cell> merge_thin(std::vector<Cell> cells, double hmin_q, const std::vector<std::vector<Pt>>& outer) {
  std::set<std::vector<Pt>, bool (*)(const std::vector<Pt>&, const std::vector<Pt>&)> stuck(loop_less);
  for (;;) {
    std::sort(cells.begin(), cells.end(), [](const Cell& a, const Cell& b) { return loop_less(a.loops[0], b.loops[0]); });
    int thin = -1;
    for (size_t i = 0; i < cells.size() && thin < 0; ++i) {
      if (stuck.count(cells[i].loops[0])) continue;
      i128 a = 0;
      for (auto& L : cells[i].loops) a += area2(L);
      const BBox bb = bbox_of(cells[i].loops[0]);
      // only small cells (so the decision is local), mean width 2A/P under hmin/2
      if (std::max(bb.x1 - bb.x0, bb.y1 - bb.y0) <= 12 * hmin_q && double(a) / perim(cells[i].loops) < 0.5 * hmin_q &&
          !loops_touch(cells[i].loops, outer)) thin = int(i);
    }
    if (thin < 0) return cells;
    const Cell& t = cells[size_t(thin)];
    const double pt = perim(t.loops);
    int best = -1; double bshare = 0;
    for (size_t j = 0; j < cells.size(); ++j) {
      if (int(j) == thin || cells[j].material != t.material || cells[j].label < 0) continue;
      std::vector<Poly> both(t.loops.begin(), t.loops.end());
      both.insert(both.end(), cells[j].loops.begin(), cells[j].loops.end());
      const double share = (pt + perim(cells[j].loops) - perim(union_loops(both))) / 2;
      if (share > bshare + 1e-6) { best = int(j); bshare = share; }
    }
    if (best < 0) { stuck.insert(t.loops[0]); continue; }   // no neighbour of the same material: keep it
    std::vector<Poly> both(t.loops.begin(), t.loops.end());
    both.insert(both.end(), cells[size_t(best)].loops.begin(), cells[size_t(best)].loops.end());
    Cell m{cells[size_t(best)].label, t.material, union_loops(both)};
    std::sort(m.loops.begin(), m.loops.end(), [](const std::vector<Pt>& a, const std::vector<Pt>& b) {
      const bool oa = area2(a) > 0, ob = area2(b) > 0;
      if (oa != ob) return oa;
      return loop_less(a, b);
    });
    std::vector<Cell> nx;
    for (size_t k = 0; k < cells.size(); ++k) if (int(k) != thin && int(k) != best) nx.push_back(std::move(cells[k]));
    for (auto& x : split_components({m})) nx.push_back(std::move(x));
    cells = std::move(nx);
  }
}
// Trapezoids of a region (loops, region on the left) in the horizontal slabs between its vertex heights.
// Region edges are horizontal, vertical or at 45 degrees, so all corners are exact.
std::vector<Poly> slab_trapezoids(const std::vector<std::vector<Pt>>& loops) {
  // slabs between all vertex heights, then trapezoids of consecutive slabs with the same left and right
  // wall edges are merged: the result is bounded only where one of its own walls ends, so it does not
  // depend on vertices elsewhere in the region (local)
  std::vector<i64> ys;
  for (auto& L : loops) for (auto& v : L) ys.push_back(v.y);
  std::sort(ys.begin(), ys.end()); ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
  struct Tr { i64 ya, yb, xla, xra, xlb, xrb; };
  std::map<std::pair<std::pair<int, int>, std::pair<int, int>>, Tr> open;   // (left wall, right wall) -> trapezoid
  std::vector<Tr> done;
  for (size_t k = 0; k + 1 < ys.size(); ++k) {
    const i64 ya = ys[k], yb = ys[k + 1];
    struct X { i128 xm2; i64 xa, xb; int dir; std::pair<int, int> id; };
    std::vector<X> xs;
    for (size_t li = 0; li < loops.size(); ++li) {
      const auto& L = loops[li];
      for (size_t i = 0; i < L.size(); ++i) {
        const Pt a = L[i], b = L[(i + 1) % L.size()];
        if (std::min(a.y, b.y) > ya || std::max(a.y, b.y) < yb || a.y == b.y) continue;
        auto xat = [&](i64 y) { return a.x + i64(i128(b.x - a.x) * (y - a.y) / (b.y - a.y)); };
        X e{0, xat(ya), xat(yb), b.y > a.y ? 1 : -1, {int(li), int(i)}};
        e.xm2 = i128(e.xa) + e.xb;
        xs.push_back(e);
      }
    }
    std::sort(xs.begin(), xs.end(), [](const X& u, const X& v) { return u.xm2 < v.xm2; });
    std::map<std::pair<std::pair<int, int>, std::pair<int, int>>, Tr> next;
    // pair crossings by winding: left to right, a downward edge enters the region, an upward edge leaves it
    int w = 0; const X* lw = nullptr;
    for (auto& e : xs) {
      const int w0 = w; w += -e.dir;
      if (w0 == 0 && w != 0) lw = &e;
      else if (w0 != 0 && w == 0 && lw) {
        auto key = std::make_pair(lw->id, e.id);
        auto it = open.find(key);
        if (it != open.end() && it->second.yb == ya) { Tr t = it->second; t.yb = yb; t.xlb = lw->xb; t.xrb = e.xb; next[key] = t; open.erase(it); }
        else next[key] = Tr{ya, yb, lw->xa, e.xa, lw->xb, e.xb};
        lw = nullptr;
      }
    }
    for (auto& [key, t] : open) done.push_back(t);
    open = std::move(next);
  }
  for (auto& [key, t] : open) done.push_back(t);
  std::vector<Poly> out;
  for (auto& t : done) {
    Poly q{{t.xla, t.ya}, {t.xra, t.ya}, {t.xrb, t.yb}, {t.xlb, t.yb}};
    Poly u;
    for (auto& v : q) if (u.empty() || !(u.back() == v)) u.push_back(v);
    while (u.size() > 1 && u.front() == u.back()) u.pop_back();
    if (u.size() >= 3) out.push_back(u);
  }
  std::sort(out.begin(), out.end(), [](const Poly& x, const Poly& y) { return loop_less(x, y); });
  return out;
}
std::vector<std::vector<Pt>> swap_xy(const std::vector<std::vector<Pt>>& loops) {   // mirror in x = y, keep orientation
  std::vector<std::vector<Pt>> o;
  for (auto& L : loops) { std::vector<Pt> M; for (auto it = L.rbegin(); it != L.rend(); ++it) M.push_back({it->y, it->x}); o.push_back(M); }
  return o;
}
// Move every thin strip of a cell (a local trapezoid narrower than 1.5 hmin across and longer than wide) to
// the neighbouring facing cell (never the rest cell) of the same material that shares the longest border; horizontal slabs
// catch strips running up/down, a second pass in x = y mirrored coordinates catches strips running sideways.
std::vector<Cell> move_strips(std::vector<Cell> cells, double hmin_q, std::vector<std::vector<Pt>> outer) {
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) { for (auto& c : cells) c.loops = swap_xy(c.loops); outer = swap_xy(outer); }
    std::vector<std::vector<Poly>> keep(cells.size()), add(cells.size());
    std::vector<std::vector<Poly>> traps(cells.size());
    for (size_t i = 0; i < cells.size(); ++i) traps[i] = slab_trapezoids(cells[i].loops);
    bool changed = false;
    for (size_t i = 0; i < cells.size(); ++i)
      for (auto& t : traps[i]) {
        const BBox b = bbox_of(t);
        const i64 h = b.y1 - b.y0;
        // width at mid height (x2): trapezoid corners are (xl_a, ya), (xr_a, ya), (xr_b, yb), (xl_b, yb)
        i64 xl2 = 0, xr2 = 0;
        {
          std::vector<i64> lo, hi;
          for (auto& v : t) (v.y == b.y0 ? lo : hi).push_back(v.x);
          xl2 = *std::min_element(lo.begin(), lo.end()) + *std::min_element(hi.begin(), hi.end());
          xr2 = *std::max_element(lo.begin(), lo.end()) + *std::max_element(hi.begin(), hi.end());
        }
        const double wmid = double(xr2 - xl2) / 2.0;
        // strips touching the territory's outer border stay: moving them would change the corners on a
        // border the neighbour splits too, and the neighbour may not see all the cells involved
        if (!(wmid < 1.5 * hmin_q && double(h) > wmid) || loops_touch({t}, outer)) { keep[i].push_back(t); continue; }
        int best = -1; double bshare = 0;
        const double pt = perim({t});
        for (size_t j = 0; j < cells.size(); ++j) {
          // never into the rest cell (-1): it can be long and its mesh is not local, so a strip moved
          // there would lose the locality of the cell it came from
          if (j == i || cells[j].material != cells[i].material || cells[j].label < 0) continue;
          const BBox bj = bbox_of(cells[j].loops[0]);
          if (bj.x0 > b.x1 || b.x0 > bj.x1 || bj.y0 > b.y1 || b.y0 > bj.y1) continue;
          std::vector<Poly> both{t};
          both.insert(both.end(), cells[j].loops.begin(), cells[j].loops.end());
          const double share = (pt + perim(cells[j].loops) - perim(union_loops(both))) / 2;
          if (share > bshare + 1e-6) { best = int(j); bshare = share; }
        }
        if (best < 0) { keep[i].push_back(t); continue; }
        add[size_t(best)].push_back(t);
        changed = true;
      }
    if (changed)
      for (size_t i = 0; i < cells.size(); ++i) {
        if (add[i].empty() && keep[i].size() == traps[i].size()) continue;
        std::vector<Poly> parts = keep[i];
        parts.insert(parts.end(), add[i].begin(), add[i].end());
        cells[i].loops = parts.empty() ? std::vector<std::vector<Pt>>{} : union_loops(parts);
      }
    std::vector<Cell> nx;
    for (auto& c : cells) if (!c.loops.empty()) nx.push_back(std::move(c));
    cells = std::move(nx);
    if (pass == 1) { for (auto& c : cells) c.loops = swap_xy(c.loops); outer = swap_xy(outer); }
    for (auto& c : cells) { for (auto& L : c.loops) canonical_loop(L); std::sort(c.loops.begin(), c.loops.end(), loop_less); }
  }
  return cells;
}
// Cells of component P's territory: the part facing each other component Q (Q is the nearest after P and
// within F), the rest (-1), each split into P's material (1) and open (0).
std::vector<Cell> cells_of(const std::vector<TRect>& R, const std::vector<TRect>& cb, int P, i64 D, i64 F,
                           double hmin_q, int& ties, bool& inexact) {
  const int ncomp = int(cb.size());
  std::vector<Poly> TP = region_pieces(R, P, -1, D, ties, inexact);
  std::vector<Poly> mat;   // P's own rectangles
  for (auto& r : R) if (r.comp == P) mat.push_back({{r.x0, r.y0}, {r.x1, r.y0}, {r.x1, r.y1}, {r.x0, r.y1}});
  std::vector<Cell> out;
  auto emit = [&](int label, const std::vector<Poly>& pieces) {
    for (int m = 1; m >= 0; --m) {
      auto part = split_by(pieces, mat, m == 1, inexact);
      if (part.empty()) continue;
      auto loops = union_loops(part);
      if (loops.empty()) continue;
      std::sort(loops.begin(), loops.end(), loop_less);
      out.push_back({label, uint8_t(m), std::move(loops)});
    }
  };
  std::vector<Poly> faced;
  for (int Q = 0; Q < ncomp; ++Q) {
    if (Q == P || rect_gap(cb[size_t(Q)], cb[size_t(P)]) > D + F) continue;
    std::vector<Poly> LQ = region_pieces(R, Q, P, F, ties, inexact);   // Q's region without P, radius F
    if (LQ.empty()) continue;
    std::vector<Poly> cellQ = split_by(TP, LQ, true, inexact);
    if (!cellQ.empty()) emit(Q, cellQ);
    for (auto& x : LQ) faced.push_back(std::move(x));
  }
  emit(-1, split_by(TP, faced, false, inexact));   // no other polygon within F
  const auto outer = union_loops(TP);
  out = merge_thin(split_components(move_strips(out, hmin_q, outer)), hmin_q, outer);
  std::sort(out.begin(), out.end(), [](const Cell& a, const Cell& b) {
    if (loop_less(a.loops[0], b.loops[0])) return true;
    if (loop_less(b.loops[0], a.loops[0])) return false;
    return a.material < b.material;
  });
  return out;
}
}  // namespace

std::vector<Cell> target_cells(const Context& c, const Params& p, std::set<Pt>* neighbour_vertices,
                               std::vector<Cell>* neighbour_cells) {
  const i64 q = p.q, D = std::llround(p.own_dist * q), F = std::llround(p.face_dist * q);
  if (F < D) throw std::runtime_error("face_dist must be >= own_dist");
  if (c.R * q < D + F) throw std::runtime_error("territory cells need halo >= own_dist + face_dist");
  int tcomp = -1, ncomp = 0;
  std::vector<TRect> R = material_rects(c, q, tcomp, ncomp);
  if (tcomp < 0) throw std::runtime_error("target component not found");
  std::vector<TRect> cb(size_t(ncomp), TRect{INT64_MAX, INT64_MAX, INT64_MIN, INT64_MIN, 0});
  for (auto& r : R) {
    auto& b = cb[size_t(r.comp)];
    b.x0 = std::min(b.x0, r.x0); b.y0 = std::min(b.y0, r.y0); b.x1 = std::max(b.x1, r.x1); b.y1 = std::max(b.y1, r.y1);
  }
  int ties = 0;
  bool inexact = false;
  std::vector<Cell> out = cells_of(R, cb, tcomp, D, F, p.hmin * q, ties, inexact);
  if (neighbour_vertices)   // cell corners of the neighbours (a shared border is split at both sides' corners)
    for (int Q = 0; Q < ncomp; ++Q) {
      if (Q == tcomp || rect_gap(cb[size_t(Q)], cb[size_t(tcomp)]) > 2 * D) continue;
      for (auto& cl : cells_of(R, cb, Q, D, F, p.hmin * q, ties, inexact)) {
        for (auto& L : cl.loops) for (auto& v : L) neighbour_vertices->insert(v);
        if (neighbour_cells) neighbour_cells->push_back(std::move(cl));
      }
    }
  if (inexact) throw std::runtime_error("territory cell vertex off the 1/2 dbu grid (q must be even)");
  return out;
}

// ------------------------------------------------------------------ mesher
namespace {
struct FKey {
  i64 len2; int a, b;
  bool operator<(const FKey& o) const {
    if (len2 != o.len2) return len2 < o.len2;
    if (a != o.a) return a < o.a;
    return b < o.b;
  }
};
struct Mesher {
  const Params& p;
  int q;
  i64 X0, X1, Y0, Y1;                       // window, mesh units
  std::vector<std::pair<Pt, Pt>> size_edges; // polygon edges (not window cuts), mesh units
  std::vector<Pt> nodes;
  std::vector<uint8_t> kind;
  std::vector<std::array<int, 3>> tris;
  std::vector<uint8_t> tmat;
  std::set<FKey> pq;
  std::map<std::pair<int, int>, uint8_t> front;   // directed edge -> label (1 material)
  std::vector<std::vector<int>> fout, fin;       // front adjacency
  std::vector<int> fnodes_count;
  int steps = 0;
  // uniform bucket grid over the window for front edges and front nodes (speed only: every query
  // result is either a yes/no answer or sorted before use, so the grid never changes the mesh)
  i64 G = 1; i64 gnx = 1, gny = 1;
  std::vector<std::vector<std::pair<int, int>>> gedge;
  std::vector<std::vector<int>> gnode;

  explicit Mesher(const Params& pp) : p(pp), q(pp.q) {}

  void init_grid() {
    G = std::max<i64>(1, i64(p.hmax * q));
    gnx = (X1 - X0) / G + 1; gny = (Y1 - Y0) / G + 1;
    gedge.assign(size_t(gnx * gny), {}); gnode.assign(size_t(gnx * gny), {});
  }
  i64 gcx(i64 x) const { return std::min(std::max<i64>((x - X0) / G, 0), gnx - 1); }
  i64 gcy(i64 y) const { return std::min(std::max<i64>((y - Y0) / G, 0), gny - 1); }
  template <class F> void each_cell(i64 x0, i64 y0, i64 x1, i64 y1, F&& f) const {
    for (i64 j = gcy(y0); j <= gcy(y1); ++j)
      for (i64 i = gcx(x0); i <= gcx(x1); ++i) f(size_t(j * gnx + i));
  }
  void grid_edge(int a, int b, bool add) {
    const Pt &A = nodes[a], &B = nodes[b];
    each_cell(std::min(A.x, B.x), std::min(A.y, B.y), std::max(A.x, B.x), std::max(A.y, B.y), [&](size_t c) {
      auto& v = gedge[c];
      if (add) v.push_back({a, b});
      else v.erase(std::find(v.begin(), v.end(), std::make_pair(a, b)));
    });
  }
  void grid_node(int n, bool add) {
    auto& v = gnode[size_t(gcy(nodes[n].y) * gnx + gcx(nodes[n].x))];
    if (add) v.push_back(n); else v.erase(std::find(v.begin(), v.end(), n));
  }
  // front nodes whose position lies in the box (unordered)
  template <class F> void nodes_in_box(i64 x0, i64 y0, i64 x1, i64 y1, F&& f) const {
    each_cell(x0, y0, x1, y1, [&](size_t c) { for (int n : gnode[c]) f(n); });
  }

  // feature sources of a cell: (vertex, local feature size); the size field grows from each at the grading
  // rate, so the interior near a short cell edge or a narrow spot is as fine as the border there
  std::vector<std::pair<Pt, double>> vsrc;
  double vgrade = 0.3;
  double hsize(double x, double y) const {   // size field, mesh units
    double d2 = 1e300;
    for (auto& e : size_edges) d2 = std::min(d2, seg_dist2(x, y, e.first, e.second));
    double d = size_edges.empty() ? 1e300 : std::sqrt(d2);
    double h = std::min(p.hmax * q, p.hmin * q + p.grade * d);
    for (auto& [v, f] : vsrc) {
      if (f >= h) continue;
      const double dx = x - double(v.x), dy = y - double(v.y), lim = (h - f) / vgrade;
      const double dd = dx * dx + dy * dy;
      if (dd < lim * lim) h = std::min(h, f + vgrade * std::sqrt(dd));
    }
    return h;
  }
  int add_node(const Pt& v, uint8_t k) {
    nodes.push_back(v); kind.push_back(k); fout.emplace_back(); fin.emplace_back(); fnodes_count.push_back(0);
    return int(nodes.size()) - 1;
  }
  static i64 len2(const Pt& a, const Pt& b) { i64 dx = a.x - b.x, dy = a.y - b.y; return dx * dx + dy * dy; }
  void front_add(int a, int b, uint8_t lab) {
    if (front.count({a, b})) throw std::runtime_error("front edge added twice");
    front[{a, b}] = lab;
    pq.insert({len2(nodes[a], nodes[b]), a, b});
    fout[a].push_back(b); fin[b].push_back(a);
    if (fnodes_count[a]++ == 0) grid_node(a, true);
    if (fnodes_count[b]++ == 0) grid_node(b, true);
    grid_edge(a, b, true);
  }
  void front_remove(int a, int b) {
    front.erase({a, b});
    pq.erase({len2(nodes[a], nodes[b]), a, b});
    fout[a].erase(std::find(fout[a].begin(), fout[a].end(), b));
    fin[b].erase(std::find(fin[b].begin(), fin[b].end(), a));
    if (--fnodes_count[a] == 0) grid_node(a, false);
    if (--fnodes_count[b] == 0) grid_node(b, false);
    grid_edge(a, b, false);
  }

  // free sector checks -----------------------------------------------------------
  // at node n, is direction t strictly inside the free sector that starts at front edge n->r (CCW)?
  bool in_sector_ccw(int n, int r, const Pt& t, int tc) const {
    const Pt& N = nodes[n];
    i64 ux = nodes[r].x - N.x, uy = nodes[r].y - N.y;
    AngKey at = ang_key(ux, uy, t.x - N.x, t.y - N.y);
    if (ang_zero(at)) return false;
    auto chk = [&](int o) {
      AngKey ao = ang_key(ux, uy, nodes[o].x - N.x, nodes[o].y - N.y);
      if (ang_zero(ao)) return true;     // same direction as the base edge (its other-side copy): no limit
      int cmp = ang_cmp(at, ao);
      return cmp < 0 || (cmp == 0 && o == tc);   // the edge to the apex itself bounds the sector
    };
    for (int o : fout[n]) if (o != r && !chk(o)) return false;
    for (int o : fin[n]) if (o != r && !chk(o)) return false;
    return true;
  }
  // at node n, is direction t strictly inside the free sector that ends at front edge r->n (CW from n->r)?
  bool in_sector_cw(int n, int r, const Pt& t, int tc) const {
    const Pt& N = nodes[n];
    // CW angle from u to v = CCW angle from v to u; mirror y to reuse the CCW machinery
    i64 ux = nodes[r].x - N.x, uy = -(nodes[r].y - N.y);
    AngKey at = ang_key(ux, uy, t.x - N.x, -(t.y - N.y));
    if (ang_zero(at)) return false;
    auto chk = [&](int o) {
      AngKey ao = ang_key(ux, uy, nodes[o].x - N.x, -(nodes[o].y - N.y));
      if (ang_zero(ao)) return true;
      int cmp = ang_cmp(at, ao);
      return cmp < 0 || (cmp == 0 && o == tc);   // the edge to the apex itself bounds the sector
    };
    for (int o : fout[n]) if (o != r && !chk(o)) return false;
    for (int o : fin[n]) if (o != r && !chk(o)) return false;
    return true;
  }
  // existing front node c used as apex of CCW triangle (a, b, c): sector at c from c->a CCW to c->b must be free
  bool apex_sector_ok(int a, int b, int c) const {
    const Pt& C = nodes[c];
    i64 ux = nodes[a].x - C.x, uy = nodes[a].y - C.y;
    AngKey aB = ang_key(ux, uy, nodes[b].x - C.x, nodes[b].y - C.y);
    std::vector<std::pair<AngKey, bool>> E;   // (angle from c->a, outgoing)
    for (int o : fout[c]) E.push_back({ang_key(ux, uy, nodes[o].x - C.x, nodes[o].y - C.y), true});
    for (int o : fin[c]) E.push_back({ang_key(ux, uy, nodes[o].x - C.x, nodes[o].y - C.y), false});
    if (E.empty()) return false;
    // (1) no front edge strictly inside the triangle's corner
    for (auto& e : E) if (!ang_zero(e.first) && ang_cmp(e.first, aB) < 0) return false;
    // (2) the edge at or just before c->a (going CCW) must be outgoing: its free side is CCW of it
    bool any0 = false;
    for (auto& e : E) if (ang_zero(e.first)) any0 = true;
    const AngKey* pv = nullptr;
    if (!any0) for (auto& e : E) if (!pv || ang_cmp(*pv, e.first) < 0) pv = &e.first;
    bool prev_out = false;
    for (auto& e : E) if ((any0 ? ang_zero(e.first) : ang_cmp(e.first, *pv) == 0) && e.second) prev_out = true;
    // (3) the first edge at or after c->b must be incoming: its free side is CW of it
    const AngKey* nx = nullptr;
    for (auto& e : E) if (!ang_zero(e.first) && ang_cmp(e.first, aB) >= 0 && (!nx || ang_cmp(e.first, *nx) < 0)) nx = &e.first;
    if (!nx) for (auto& e : E) if (ang_zero(e.first)) nx = &e.first;   // only edges along c->a: wraps round
    bool next_in = false;
    if (nx) for (auto& e : E) if (ang_cmp(e.first, *nx) == 0 && !e.second) next_in = true;
    return prev_out && next_in;
  }

  bool valid(int a, int b, int c, const Pt& C) const {
    const Pt &A = nodes[a], &B = nodes[b];
    if (orient(A, B, C) <= 0) return false;
    if (!in_sector_ccw(a, b, C, c)) return false;
    if (!in_sector_cw(b, a, C, c)) return false;
    if (c >= 0 && !apex_sector_ok(a, b, c)) return false;
    if (c < 0 && !(C.x > X0 && C.x < X1 && C.y > Y0 && C.y < Y1)) return false;
    // new edges against the front edges near the triangle
    const i64 bx0 = std::min({A.x, B.x, C.x}), by0 = std::min({A.y, B.y, C.y});
    const i64 bx1 = std::max({A.x, B.x, C.x}), by1 = std::max({A.y, B.y, C.y});
    bool bad = false;
    each_cell(bx0, by0, bx1, by1, [&](size_t cell) {
     if (bad) return;
     for (auto& e : gedge[cell]) {
      int u = e.first, v = e.second;
      const Pt &U = nodes[u], &V = nodes[v];
      for (int s = 0; s < 2; ++s) {
        int s0 = s == 0 ? a : b;
        const Pt& S0 = nodes[s0];
        bool share0 = (u == s0 || v == s0), sharec = (c >= 0 && (u == c || v == c));
        if (share0 && sharec) continue;   // the front edge is this very segment
        if (share0 || sharec) {
          // shared endpoint: only a collinear overlap is a conflict
          int sh = share0 ? s0 : c;
          int oth_f = (u == sh) ? v : u;
          const Pt& O = nodes[oth_f];
          const Pt& Q = share0 ? C : S0;   // other end of the new segment
          if (orient(S0, C, O) == 0 && on_seg(S0, C, O)) { bad = true; return; }
          if (orient(U, V, Q) == 0 && on_seg(U, V, Q)) { bad = true; return; }
          continue;
        }
        if (seg_touch(S0, C, U, V)) { bad = true; return; }
      }
     }
    });
    if (bad) return false;
    // no front node inside or on the triangle
    nodes_in_box(bx0, by0, bx1, by1, [&](int n) {
      if (bad || n == a || n == b || n == c) return;
      const Pt& N = nodes[n];
      if (orient(A, B, N) >= 0 && orient(B, C, N) >= 0 && orient(C, A, N) >= 0) bad = true;
    });
    return !bad;
  }

  void run() {
    while (!pq.empty()) {
      FKey k = *pq.begin();
      int a = k.a, b = k.b;
      uint8_t lab = front.at({a, b});
      front_remove(a, b);
      ++steps;
      const Pt &A = nodes[a], &B = nodes[b];
      double L = std::sqrt(double(k.len2));
      double mx = 0.5 * (double(A.x) + double(B.x)), my = 0.5 * (double(A.y) + double(B.y));
      double s = hsize(mx, my);
      s = std::min(std::max(s, 0.55 * L), 2.0 * L);
      double ht = std::sqrt(s * s - 0.25 * L * L);
      double nx = -(double(B.y) - double(A.y)) / L, ny = (double(B.x) - double(A.x)) / L;
      auto ideal = [&](double f) { return Pt{std::llround(mx + nx * ht * f), std::llround(my + ny * ht * f)}; };
      Pt P = ideal(1.0);

      int c = -1; Pt C{};
      // 1. candidates: front nodes within 0.9 s of the ideal point, and the ideal point itself.
      //    Pick the best shape (exact integer quality, so no libm rounding can change the choice);
      //    an existing node wins unless the new point is clearly better (closes fronts early).
      {
        std::vector<std::pair<i64, int>> cand;
        const double r = 0.9 * s;
        const i64 r2 = i64(r * r);
        const i64 ri = i64(r) + 1;
        nodes_in_box(P.x - ri, P.y - ri, P.x + ri, P.y + ri, [&](int n) {
          if (n == a || n == b) return;
          i64 d2 = len2(nodes[n], P);
          if (d2 <= r2) cand.push_back({d2, n});
        });
        std::sort(cand.begin(), cand.end());
        Qual best{}; bool have = false;
        for (auto& [d2, n] : cand) {
          if (orient(A, B, nodes[n]) <= 0) continue;
          Qual qn = quality(A, B, nodes[n]);
          if (have && !qn.better(best)) continue;
          if (valid(a, b, n, nodes[n])) { best = qn; have = true; c = n; C = nodes[n]; }
        }
        double dmin = 0.5 * s;
        i64 dmin2 = i64(dmin * dmin);
        bool far = true;
        { const i64 di = i64(dmin) + 1;
          nodes_in_box(P.x - di, P.y - di, P.x + di, P.y + di, [&](int n) { if (len2(nodes[n], P) < dmin2) far = false; }); }
        if (far && orient(A, B, P) > 0) {
          Qual qp = quality(A, B, P);
          // new point only if quality(new) * 4 > quality(existing) * 5
          if ((!have || qp.scaled_better(best, 4, 5)) && valid(a, b, -1, P)) { c = -2; C = P; }
        }
      }
      // 2. lower new points
      if (c == -1)
        for (double f : {0.75, 0.5, 0.3}) {
          Pt Q = ideal(f);
          double dmin = 0.5 * s * f;
          i64 dmin2 = i64(dmin * dmin);
          bool far = true;
          { const i64 di = i64(dmin) + 1;
            nodes_in_box(Q.x - di, Q.y - di, Q.x + di, Q.y + di, [&](int n) { if (len2(nodes[n], Q) < dmin2) far = false; }); }
          if (far && valid(a, b, -1, Q)) { c = -2; C = Q; break; }
        }
      // 3. any front node to the left, nearest to the edge midpoint first
      if (c == -1) {
        std::vector<std::pair<i64, int>> all;
        Pt M2{A.x + B.x, A.y + B.y};
        for (size_t n = 0; n < nodes.size(); ++n) {
          if (!fnodes_count[n] || int(n) == a || int(n) == b) continue;
          if (orient(A, B, nodes[n]) <= 0) continue;
          i64 dx = 2 * nodes[n].x - M2.x, dy = 2 * nodes[n].y - M2.y;
          all.push_back({dx * dx + dy * dy, int(n)});
        }
        std::sort(all.begin(), all.end());
        for (auto& [d2, n] : all) if (valid(a, b, n, nodes[n])) { c = n; C = nodes[n]; break; }
      }
      if (c == -1)
        throw std::runtime_error("advancing front stuck at edge (" + std::to_string(A.x) + "," + std::to_string(A.y) + ")-(" +
                                 std::to_string(B.x) + "," + std::to_string(B.y) + ")");
      if (c == -2) c = add_node(C, 0);
      tris.push_back({a, b, c}); tmat.push_back(lab);
      if (front.count({b, c})) front_remove(b, c); else front_add(c, b, lab);
      if (front.count({c, a})) front_remove(c, a); else front_add(a, c, lab);
    }
  }

  // Lawson edge flips to the Delaunay triangulation of the cell (boundary edges kept): exact in-circle
  // test in integers, flip only when strictly inside, edges taken in a fixed order.
  void delaunay_flip() {
    auto incircle = [](const Pt& a, const Pt& b, const Pt& c, const Pt& d) {   // > 0: d inside circle abc (abc CCW)
      const i128 adx = a.x - d.x, ady = a.y - d.y, bdx = b.x - d.x, bdy = b.y - d.y, cdx = c.x - d.x, cdy = c.y - d.y;
      const i128 ad = adx * adx + ady * ady, bd = bdx * bdx + bdy * bdy, cd = cdx * cdx + cdy * cdy;
      return adx * (bdy * cd - bd * cdy) - ady * (bdx * cd - bd * cdx) + ad * (bdx * cdy - bdy * cdx);
    };
    for (int pass = 0; pass < 100; ++pass) {
      std::map<std::pair<int, int>, std::pair<int, int>> E;   // undirected edge -> (tri, local index of edge start)
      bool flipped = false;
      std::vector<uint8_t> touched(tris.size(), 0);
      for (size_t t = 0; t < tris.size(); ++t)
        for (int k = 0; k < 3; ++k) {
          const int u = tris[t][k], v = tris[t][(k + 1) % 3];
          auto key = std::make_pair(std::min(u, v), std::max(u, v));
          auto it = E.find(key);
          if (it == E.end()) { E[key] = {int(t), k}; continue; }
          const int t2 = it->second.first, k2 = it->second.second;
          if (touched[t] || touched[size_t(t2)]) continue;
          const int a = tris[t][(k + 2) % 3], b = tris[size_t(t2)][(k2 + 2) % 3];   // apexes opposite u-v
          if (incircle(nodes[u], nodes[v], nodes[a], nodes[b]) <= 0) continue;
          // flip u-v to a-b: triangles (a, u, b) and (b, v, a) stay CCW
          if (orient(nodes[a], nodes[u], nodes[b]) <= 0 || orient(nodes[b], nodes[v], nodes[a]) <= 0) continue;
          tris[t] = {a, u, b}; tris[size_t(t2)] = {b, v, a};
          touched[t] = touched[size_t(t2)] = 1;
          flipped = true;
        }
      if (!flipped) return;
    }
  }
  // Insert the circumcentre of every triangle with an angle under 30 degrees (exact test: cos^2 > 3/4), when it falls
  // strictly inside a triangle of the cell and outside the diametral circle of every boundary edge (the
  // boundary is fixed: it is shared with the neighbouring cells), then restore Delaunay by flips. Exact
  // integer geometry, fixed order: the same cell gives the same result everywhere.
  double rmin_frac = 0.3;
  void refine(int rounds) {
    auto skinny = [&](const std::array<int, 3>& t) {
      for (int k = 0; k < 3; ++k) {
        const Pt &A = nodes[t[k]], &B = nodes[t[(k + 1) % 3]], &Cc = nodes[t[(k + 2) % 3]];
        const i128 ux = B.x - A.x, uy = B.y - A.y, vx = Cc.x - A.x, vy = Cc.y - A.y;
        const i128 dot = ux * vx + uy * vy;
        if (dot > 0 && dot * dot * 10000 > i128(7500) * (ux * ux + uy * uy) * (vx * vx + vy * vy)) return true;
      }
      return false;
    };
    for (int r = 0; r < rounds; ++r) {
      std::map<std::pair<int, int>, int> ecount;
      for (auto& t : tris) for (int k = 0; k < 3; ++k) { int u = t[k], v = t[(k + 1) % 3]; ++ecount[{std::min(u, v), std::max(u, v)}]; }
      std::vector<std::pair<int, int>> bedges;
      for (auto& [e, n] : ecount) if (n == 1) bedges.push_back(e);
      std::vector<uint8_t> touched(tris.size(), 0);
      bool any = false;
      const size_t nt0 = tris.size();
      for (size_t t = 0; t < nt0; ++t) {
        if (touched[t] || !skinny(tris[t])) continue;
        const Pt &A = nodes[tris[t][0]], &B = nodes[tris[t][1]], &Cc = nodes[tris[t][2]];
        const i128 bx = B.x - A.x, by = B.y - A.y, cx = Cc.x - A.x, cy = Cc.y - A.y;
        i128 d = 2 * (bx * cy - by * cx);
        if (d == 0) continue;
        i128 nx = cy * (bx * bx + by * by) - by * (cx * cx + cy * cy);
        i128 ny = bx * (cx * cx + cy * cy) - cx * (bx * bx + by * by);
        if (d < 0) { d = -d; nx = -nx; ny = -ny; }
        const Pt P{A.x + rdiv_even(nx, d), A.y + rdiv_even(ny, d)};
        {   // no point closer to the triangle than a fraction of the local size: stops cascades of ever
            // smaller triangles next to a tiny border edge (it cannot be split, the border is fixed)
          const double hs = rmin_frac * hsize(double(P.x), double(P.y));
          if (double(len2(P, A)) < hs * hs) continue;
        }
        bool bad = false;
        for (auto& [u, v] : bedges) {   // inside the diametral circle of a boundary edge: leave it
          const Pt &U = nodes[u], &V = nodes[v];
          if (i128(U.x - P.x) * (V.x - P.x) + i128(U.y - P.y) * (V.y - P.y) <= 0) { bad = true; break; }
        }
        if (bad) continue;
        int loc = -1;
        for (size_t s2 = 0; s2 < tris.size(); ++s2) {
          const Pt &X = nodes[tris[s2][0]], &Y = nodes[tris[s2][1]], &Z = nodes[tris[s2][2]];
          if (orient(X, Y, P) > 0 && orient(Y, Z, P) > 0 && orient(Z, X, P) > 0) { loc = int(s2); break; }
        }
        if (loc < 0 || (size_t(loc) < touched.size() && touched[size_t(loc)])) continue;
        const int n = add_node(P, 0);
        const auto T = tris[size_t(loc)];
        const uint8_t m = tmat[size_t(loc)];
        tris[size_t(loc)] = {T[0], T[1], n};
        tris.push_back({T[1], T[2], n}); tmat.push_back(m);
        tris.push_back({T[2], T[0], n}); tmat.push_back(m);
        touched[size_t(loc)] = 1; touched.resize(tris.size(), 1);
        any = true;
      }
      if (!any) return;
      delaunay_flip();
    }
  }
  void smooth() {
    const size_t N = nodes.size();
    std::vector<std::vector<int>> nb(N), nt(N);
    for (size_t t = 0; t < tris.size(); ++t)
      for (int k = 0; k < 3; ++k) {
        int u = tris[t][k], v = tris[t][(k + 1) % 3];
        nb[u].push_back(v); nb[v].push_back(u); nt[u].push_back(int(t));
      }
    for (auto& v : nb) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); }
    for (int it = 0; it < p.smooth_iters; ++it) {
      for (size_t n = 0; n < N; ++n) {
        if (kind[n] || nb[n].empty()) continue;
        i64 sx = 0, sy = 0;
        for (int m : nb[n]) { sx += nodes[m].x; sy += nodes[m].y; }
        i64 k = i64(nb[n].size());
        // exact rounding of the average (half away from zero), integer only
        auto rdiv = [](i64 s, i64 d) { return s >= 0 ? (2 * s + d) / (2 * d) : -((-2 * s + d) / (2 * d)); };
        Pt np{rdiv(sx, k), rdiv(sy, k)};
        if (np == nodes[n]) continue;
        Pt old = nodes[n]; nodes[n] = np;
        bool ok = true;
        for (int t : nt[n]) if (orient(nodes[tris[t][0]], nodes[tris[t][1]], nodes[tris[t][2]]) <= 0) { ok = false; break; }
        if (!ok) nodes[n] = old;
      }
    }
  }
};

// discretise segment a->b into points (endpoints excluded), graded by the size field
std::vector<Pt> split_segment(const Mesher& M, const Pt& a, const Pt& b) {
  double L = std::sqrt(double(Mesher::len2(a, b)));
  const int NS = 64;
  std::vector<double> cum(NS + 1, 0.0);
  double prev = 1.0 / M.hsize(double(a.x), double(a.y));
  for (int i = 1; i <= NS; ++i) {
    double t = double(i) / NS;
    double cur = 1.0 / M.hsize(double(a.x) + t * double(b.x - a.x), double(a.y) + t * double(b.y - a.y));
    cum[i] = cum[i - 1] + 0.5 * (prev + cur) * L / NS;
    prev = cur;
  }
  long n = std::max(1L, std::lround(cum[NS]));
  std::vector<Pt> out;
  for (long k = 1; k < n; ++k) {
    double target = cum[NS] * double(k) / double(n);
    int i = int(std::upper_bound(cum.begin(), cum.end(), target) - cum.begin());
    i = std::min(std::max(i, 1), NS);
    double f = (target - cum[i - 1]) / (cum[i] - cum[i - 1]);
    double t = (double(i - 1) + f) / NS;
    Pt v{std::llround(double(a.x) + t * double(b.x - a.x)), std::llround(double(a.y) + t * double(b.y - a.y))};
    if (v == a || v == b || (!out.empty() && v == out.back())) continue;
    out.push_back(v);
  }
  return out;
}
}  // namespace

Mesh make_mesh(const Context& c, const Params& p) {
  Mesher M(p);
  const i64 q = p.q;
  const i64 WX0 = -c.R * q, WX1 = (c.w + c.R) * q, WY0 = -c.R * q, WY1 = (c.h + c.R) * q;
  auto onW = [&](const Pt& a, const Pt& b) {
    return (a.x == b.x && (a.x == WX0 || a.x == WX1)) || (a.y == b.y && (a.y == WY0 || a.y == WY1));
  };
  // segments
  struct Seg { Pt a, b; int left, right; uint8_t kind; bool fixed; std::vector<Pt> pts; };   // label: 1 material, 0 open, -1 none
  std::vector<Seg> segs;
  std::vector<std::vector<Pt>> domain;
  int n_ties = 0;
  for (auto& L : c.loops)   // size field: every polygon edge that is not a window cut
    for (size_t i = 0; i < L.size(); ++i) {
      Pt a{L[i].x * q, L[i].y * q}, b{L[(i + 1) % L.size()].x * q, L[(i + 1) % L.size()].y * q};
      if (!onW(a, b)) M.size_edges.push_back({a, b});
    }
  if (p.territory) {
    auto T = territories(c, p, &n_ties);
    domain = T[0];
    // breakpoints: every vertex of every territory and of every cell of the target and of its neighbours;
    // a neighbour computes the same set on a shared border, so both split it at the same points
    std::set<Pt> bp;
    std::vector<Cell> ncells;
    auto cells = target_cells(c, p, &bp, &ncells);
    for (auto& terr : T) for (auto& L : terr) for (auto& v : L) bp.insert(v);
    for (auto& cl : cells) for (auto& L : cl.loops) for (auto& v : L) bp.insert(v);
    // Snap small jogs. First every loop (cells, neighbour cells, territories) gets each breakpoint on its
    // edges as a vertex. Then the two ends of every loop edge no longer than snap_dist are joined into one
    // group (only edges: points that are merely near each other but not joined by a border stay apart, so a
    // group depends only on the borders through it, which both sides of a shared border see alike). A group
    // moves to the centre of its bounding box: unchanged by any rotation or mirror, and exact (all corners lie
    // on the 1/2 dbu grid = even mesh units). Points on a polygon outline never move (a group holding one
    // goes to it; a group holding two or more, or wider than 2 * snap_dist, is left alone).
    {
      auto insert_bp = [&](std::vector<std::vector<Pt>>& loops) {
        for (auto& L : loops) {
          std::vector<Pt> M;
          for (size_t i = 0; i < L.size(); ++i) {
            const Pt a = L[i], b = L[(i + 1) % L.size()];
            M.push_back(a);
            std::vector<Pt> on;
            for (auto it = bp.lower_bound(std::min(a, b)); it != bp.end() && !(std::max(a, b) < *it); ++it)
              if (!(*it == a) && !(*it == b) && orient(a, b, *it) == 0 && on_seg(a, b, *it)) on.push_back(*it);
            std::sort(on.begin(), on.end(), [&](const Pt& u, const Pt& v) { return Mesher::len2(a, u) < Mesher::len2(a, v); });
            M.insert(M.end(), on.begin(), on.end());
          }
          L = std::move(M);
        }
      };
      for (auto& cl : cells) insert_bp(cl.loops);
      for (auto& cl : ncells) insert_bp(cl.loops);
      for (auto& terr : T) insert_bp(terr);
    }
    if (p.snap_dist > 0) {
      const i64 sd = std::llround(p.snap_dist * q);
      std::map<Pt, Pt> par;
      std::function<Pt(const Pt&)> find = [&](const Pt& v) -> Pt {
        auto it = par.find(v);
        if (it == par.end() || it->second == v) return v;
        const Pt r = find(it->second); par[v] = r; return r;
      };
      auto unite = [&](const Pt& u, const Pt& v) {
        par.emplace(u, u); par.emplace(v, v);
        const Pt a = find(u), b = find(v);
        if (a == b) return;
        if (b < a) par[a] = b; else par[b] = a;
      };
      auto edges_of = [&](const std::vector<std::vector<Pt>>& loops) {
        for (auto& L : loops)
          for (size_t i = 0; i < L.size(); ++i)
            if (Mesher::len2(L[i], L[(i + 1) % L.size()]) <= sd * sd) unite(L[i], L[(i + 1) % L.size()]);
      };
      for (auto& terr : T) edges_of(terr);   // region (Voronoi) borders only, not the cell cuts inside a region
      std::vector<std::pair<Pt, Pt>> outl;
      for (auto& L : c.loops)
        for (size_t i = 0; i < L.size(); ++i) outl.push_back({{L[i].x * q, L[i].y * q}, {L[(i + 1) % L.size()].x * q, L[(i + 1) % L.size()].y * q}});
      auto on_poly = [&](const Pt& v) {
        for (auto& [a, b] : outl) if (orient(a, b, v) == 0 && on_seg(a, b, v)) return true;
        return false;
      };
      std::map<Pt, std::vector<Pt>> grp;
      for (auto& [v, r] : par) grp[find(v)].push_back(v);
      std::map<Pt, Pt> snap;
      for (auto& [r, mem] : grp) {
        if (mem.size() < 2) continue;
        i64 x0 = INT64_MAX, y0 = INT64_MAX, x1 = INT64_MIN, y1 = INT64_MIN;
        std::vector<Pt> fixed;
        for (auto& v : mem) {
          x0 = std::min(x0, v.x); y0 = std::min(y0, v.y); x1 = std::max(x1, v.x); y1 = std::max(y1, v.y);
          if (on_poly(v)) fixed.push_back(v);
        }
        if (x1 - x0 > 2 * sd || y1 - y0 > 2 * sd || fixed.size() > 1) continue;
        if ((x0 + x1) % 2 != 0 || (y0 + y1) % 2 != 0) throw std::runtime_error("snap: corner off the 1/2 dbu grid");
        const Pt to = fixed.empty() ? Pt{(x0 + x1) / 2, (y0 + y1) / 2} : fixed[0];
        // skip the group if moving it would leave a sliver: any loop through it getting a corner under 10
        // degrees next to the moved point (exact test), e.g. a corner of another cell that stays put nearby
        std::set<Pt> ms(mem.begin(), mem.end());
        bool ok = true;
        auto check_loops = [&](const std::vector<std::vector<Pt>>& loops) {
          for (auto& L : loops) {
            bool hit = false;
            for (auto& v : L) if (ms.count(v)) { hit = true; break; }
            if (!hit) continue;
            std::vector<Pt> M;
            for (auto& v : L) { const Pt w = ms.count(v) ? to : v; if (M.empty() || !(M.back() == w)) M.push_back(w); }
            while (M.size() > 1 && M.front() == M.back()) M.pop_back();
            if (M.size() < 3) continue;
            for (size_t i = 0; i < M.size() && ok; ++i) {
              const Pt &A = M[(i + M.size() - 1) % M.size()], &B = M[i], &C = M[(i + 1) % M.size()];
              if (!(A == to || B == to || C == to)) continue;
              if (A == C) continue;   // a spike: removed later
              const i128 ux = A.x - B.x, uy = A.y - B.y, vx = C.x - B.x, vy = C.y - B.y;
              const i128 dot = ux * vx + uy * vy, cr = ux * vy - uy * vx;
              // angle < 10 deg  <=>  dot > 0 and cr^2 < tan^2(10) dot^2  (tan^2 10 deg = 0.0311)
              if (dot > 0 && cr * cr * 10000 < dot * dot * 311) ok = false;
            }
            if (!ok) return;
          }
        };
        for (auto& cl : cells) if (ok) check_loops(cl.loops);
        for (auto& cl : ncells) if (ok) check_loops(cl.loops);
        for (auto& terr : T) if (ok) check_loops(terr);
        if (!ok) continue;
        for (auto& v : mem) if (!(v == to)) snap[v] = to;
      }
      if (!snap.empty()) {
        auto fix_loops = [&](std::vector<std::vector<Pt>>& loops) {
          std::vector<std::vector<Pt>> out;
          for (auto& L : loops) {
            std::vector<Pt> M = L;
            for (auto& v : M) { auto it = snap.find(v); if (it != snap.end()) v = it->second; }
            // drop repeated points and back-and-forth spikes (a -> b -> a)
            bool ch = true;
            while (ch && M.size() >= 3) {
              ch = false;
              std::vector<Pt> N;
              for (size_t i = 0; i < M.size(); ++i) if (!(M[i] == M[(i + 1) % M.size()])) N.push_back(M[i]);
              if (N.size() != M.size()) ch = true;
              M = N;
              for (size_t i = 0; M.size() >= 3 && i < M.size(); ++i)
                if (M[(i + M.size() - 1) % M.size()] == M[(i + 1) % M.size()]) {
                  const size_t j = (i + 1) % M.size();
                  if (j > i) { M.erase(M.begin() + long(j)); M.erase(M.begin() + long(i)); }
                  else { M.erase(M.begin() + long(i)); M.erase(M.begin() + long(j)); }
                  ch = true; break;
                }
            }
            if (M.size() >= 3 && area2(M) != 0) out.push_back(std::move(M));
          }
          loops = std::move(out);
        };
        for (auto& cl : cells) fix_loops(cl.loops);
        for (auto& cl : ncells) fix_loops(cl.loops);
        for (auto& terr : T) fix_loops(terr);
        cells.erase(std::remove_if(cells.begin(), cells.end(), [](const Cell& x) { return x.loops.empty(); }), cells.end());
        ncells.erase(std::remove_if(ncells.begin(), ncells.end(), [](const Cell& x) { return x.loops.empty(); }), ncells.end());
        std::set<Pt> nbp;
        for (auto& v : bp) { auto it = snap.find(v); nbp.insert(it == snap.end() ? v : it->second); }
        bp = std::move(nbp);
      }
    }
    domain = T[0];
    // L-inf distance from a doubled point to the target (2x mesh units), exact
    int tcomp = -1, ncomp = 0;
    std::vector<TRect> TR = material_rects(c, q, tcomp, ncomp);
    auto M2 = [&](i64 x2, i64 y2) {
      i64 best = INT64_MAX;
      for (auto& r : TR) {
        if (r.comp != tcomp) continue;
        i64 gx = std::max<i64>({2 * r.x0 - x2, 0, x2 - 2 * r.x1}), gy = std::max<i64>({2 * r.y0 - y2, 0, y2 - 2 * r.y1});
        best = std::min(best, std::max(gx, gy));
      }
      return best;
    };
    std::vector<std::pair<Pt, Pt>> tedges;   // target outline (material boundary)
    for (size_t li = 0; li < c.loops.size(); ++li) {
      if (!c.loop_target[li]) continue;
      const auto& L = c.loops[li];
      for (size_t i = 0; i < L.size(); ++i)
        tedges.push_back({{L[i].x * q, L[i].y * q}, {L[(i + 1) % L.size()].x * q, L[(i + 1) % L.size()].y * q}});
    }
    auto on_outline = [&](const Pt& u, const Pt& v) {
      for (auto& [a, b] : tedges)
        if (orient(a, b, u) == 0 && orient(a, b, v) == 0 && on_seg(a, b, u) && on_seg(a, b, v)) return true;
      return false;
    };
    // canonical, direction- and frame-independent split of a border piece: n from the length and the
    // exact L-inf distance at the midpoint (equal for both sides of a shared border); the exact point
    // (u*(n-k) + v*k)/n rounded to the grid, halves to even, is the same node from either end and in every
    // frame (frames differ by D4 symmetries and translations by whole dbu = q units)
    // L-inf distance (exact) from the point (X/K, Y/K) to the nearest material of any polygon, mesh units
    auto dist_all = [&](i64 X, i64 Y, i64 K) {
      i64 best = INT64_MAX;
      for (auto& r : TR) {
        i64 gx = std::max<i64>({K * r.x0 - X, 0, X - K * r.x1}), gy = std::max<i64>({K * r.y0 - Y, 0, Y - K * r.y1});
        best = std::min(best, std::max(gx, gy));
      }
      return double(best) / double(K);
    };
    // Cell thickness at a border point (X/K, Y/K): over every cell (the target's and its neighbours') with an
    // edge through the point, the distance to the nearest opposite wall (an antiparallel edge of the same cell
    // facing it across the cell), capped at hmax. A border is split at most this finely, so a thin strip
    // between two walls gets nodes as close as it is wide on both walls (no needles across it). Both sides
    // of a shared border see the same two cells there, and min is order free, so they get the same value.
    struct WEdge { Pt a, b; int dx, dy; size_t cell; };
    std::vector<WEdge> wedges;
    {
      size_t ci = 0;
      auto add_cell = [&](const Cell& cl) {
        for (auto& L : cl.loops)
          for (size_t i = 0; i < L.size(); ++i) {
            const Pt a = L[i], b = L[(i + 1) % L.size()];
            const int dx = (b.x > a.x) - (b.x < a.x), dy = (b.y > a.y) - (b.y < a.y);
            wedges.push_back({a, b, dx, dy, ci});
          }
        ++ci;
      };
      for (auto& cl : cells) add_cell(cl);
      for (auto& cl : ncells) add_cell(cl);
    }
    const double hmax_q = p.hmax * q;
    // local feature size at each cell vertex: the shortest distance to another part of the cell boundary
    // (incident edge lengths, and every edge not incident to the vertex), capped at hmax; a function of the
    // cell alone, so a cell's interior field is local and both sides of a border can evaluate it
    std::vector<std::vector<std::pair<Pt, double>>> csrc;
    {
      auto add_cell = [&](const Cell& cl) {
        std::vector<std::pair<Pt, Pt>> E;
        for (auto& L : cl.loops) for (size_t i = 0; i < L.size(); ++i) E.push_back({L[i], L[(i + 1) % L.size()]});
        std::vector<std::pair<Pt, double>> src;
        for (auto& L : cl.loops)
          for (auto& v : L) {
            double f2 = hmax_q * hmax_q;
            for (auto& [a, b] : E) {
              if (a == v || b == v) { f2 = std::min(f2, double(Mesher::len2(a, b))); continue; }
              f2 = std::min(f2, seg_dist2(double(v.x), double(v.y), a, b));
            }
            const double f = std::sqrt(f2);
            // floor hmin/2: a jog of a few nm (where region borders meet at a triple point) or two nearly
            // coincident cell corners do not pull the mesh down to their own size; only the triangles
            // touching them are small
            const double vfloor = 0.5 * p.hmin * q;
            if (f < hmax_q) src.push_back({v, std::max({f, double(q), vfloor})});
          }
        std::sort(src.begin(), src.end());
        csrc.push_back(std::move(src));
      };
      for (auto& cl : cells) add_cell(cl);
      for (auto& cl : ncells) add_cell(cl);
    }
    const double vgrade = p.grade;
    auto vfield = [&](size_t ci, i64 X, i64 Y, i64 K) {   // at (X/K, Y/K); offsets exact, so frame independent
      double h = hmax_q;
      for (auto& [v, f] : csrc[ci]) {
        const double dx = double(X - K * v.x) / double(K), dy = double(Y - K * v.y) / double(K);
        h = std::min(h, f + vgrade * std::sqrt(dx * dx + dy * dy));
      }
      return h;
    };
    auto thick_at = [&](i64 X, i64 Y, i64 K) {
      double best = hmax_q;
      const Pt Xp{X, Y};
      for (auto& e : wedges) {
        const Pt A{e.a.x * K, e.a.y * K}, B{e.b.x * K, e.b.y * K};
        if (orient(A, B, Xp) != 0 || !on_seg(A, B, Xp)) continue;
        const bool exact_dir = e.a.x == e.b.x || e.a.y == e.b.y || std::llabs(e.b.x - e.a.x) == std::llabs(e.b.y - e.a.y);
        best = std::min(best, vfield(e.cell, X, Y, K));
        if (!exact_dir) continue;   // a slanted (snapped) edge has no opposite wall in this sense
        const i64 nx = -e.dy, ny = e.dx;   // inward normal (region on the left)
        const i128 sx = i128(X) * e.dx + i128(Y) * e.dy;
        for (auto& f : wedges) {
          if (f.cell != e.cell || f.dx != -e.dx || f.dy != -e.dy) continue;
          if (!(f.a.x == f.b.x || f.a.y == f.b.y || std::llabs(f.b.x - f.a.x) == std::llabs(f.b.y - f.a.y))) continue;
          const i128 off = (i128(f.a.x) * K - X) * nx + (i128(f.a.y) * K - Y) * ny;
          if (off <= 0) continue;
          const i128 sa = (i128(f.a.x) * e.dx + i128(f.a.y) * e.dy) * K, sb = (i128(f.b.x) * e.dx + i128(f.b.y) * e.dy) * K;
          if (sx < std::min(sa, sb) || sx > std::max(sa, sb)) continue;
          const double t = double(off) / (double(K) * std::sqrt(double(nx * nx + ny * ny)));
          best = std::min(best, t);
        }
      }
      return std::max(best, 0.25 * p.hmin * q);   // never below hmin/4 (3.5 nm)
    };
    auto split_fixed = [&](Pt u, Pt v) {
      // canonical split: walk from the smaller end, n = round(integral of ds / h) with h = hmin + grade * d
      // (d = exact L-inf distance to the nearest polygon, sampled at 16 midpoints), so the border follows the
      // same size field as the cell interiors and both sides of a shared border compute the same n
      const bool flip = v < u;
      if (flip) std::swap(u, v);
      const i64 K = 16;
      double inv = 0;
      for (i64 k = 0; k < K; ++k) {
        const i64 X = u.x * (2 * K - 2 * k - 1) + v.x * (2 * k + 1), Y = u.y * (2 * K - 2 * k - 1) + v.y * (2 * k + 1);
        inv += 1.0 / std::min({p.hmax * q, p.hmin * q + p.grade * dist_all(X, Y, 2 * K), thick_at(X, Y, 2 * K)});
      }
      const double len = std::sqrt(double(v.x - u.x) * double(v.x - u.x) + double(v.y - u.y) * double(v.y - u.y));
      // round up from 0.2 past a whole number, so no border edge is much longer than the local size
      // (plain rounding left a 40 nm diagonal unsplit where h was 27 nm)
      const i64 n = std::max<i64>(1, i64(std::ceil(len * inv / double(K) - 0.2)));
      std::vector<Pt> pts;
      for (i64 k2 = 1; k2 < n; ++k2)
        pts.push_back({rdiv_even(i128(u.x) * (n - k2) + i128(v.x) * k2, n), rdiv_even(i128(u.y) * (n - k2) + i128(v.y) * k2, n)});
      if (flip) std::reverse(pts.begin(), pts.end());
      return pts;
    };
    // The region a target meshes is the polygon through its border nodes. Where snapping made a border
    // edge slanted (not horizontal, vertical or 45 degrees), its split nodes are rounded to the grid and
    // sit just off the straight edge, so the domain is rebuilt through the same nodes (both neighbours
    // compute them identically, so the regions still tile the chip with no gap or overlap).
    {
      std::vector<std::vector<Pt>> D2;
      for (auto& L : domain) {
        std::vector<Pt> M;
        for (size_t i = 0; i < L.size(); ++i) {
          const Pt a = L[i], b = L[(i + 1) % L.size()];
          std::vector<Pt> cut{a, b};
          for (auto it = bp.lower_bound(std::min(a, b)); it != bp.end() && !(std::max(a, b) < *it); ++it)
            if (orient(a, b, *it) == 0 && on_seg(a, b, *it) && !(*it == a) && !(*it == b)) cut.push_back(*it);
          std::sort(cut.begin(), cut.end(), [&](const Pt& u, const Pt& v) { return Mesher::len2(a, u) < Mesher::len2(a, v); });
          for (size_t k = 0; k + 1 < cut.size(); ++k) {
            M.push_back(cut[k]);
            const bool slant = cut[k].x != cut[k + 1].x && cut[k].y != cut[k + 1].y &&
                               std::llabs(cut[k + 1].x - cut[k].x) != std::llabs(cut[k + 1].y - cut[k].y);
            if (slant) for (auto& w : split_fixed(cut[k], cut[k + 1])) M.push_back(w);
          }
        }
        D2.push_back(std::move(M));
      }
      domain = std::move(D2);
    }
    const i64 marg = i64(std::ceil((p.hmax - p.hmin) / p.grade)) * q + q;   // size-field reach
    std::map<Pt, int> gid;
    // every cell is meshed alone, by its own front, in its own frame (origin at its lower-left bounding
    // corner): its mesh depends only on its own boundary nodes and the polygon edges near it, so a cell
    // with the same shape and surroundings gets the same mesh in every window
    for (auto& cl : cells) {
      i64 x0 = INT64_MAX, y0 = INT64_MAX, x1 = INT64_MIN, y1 = INT64_MIN;
      for (auto& L : cl.loops) for (auto& v : L) { x0 = std::min(x0, v.x); y0 = std::min(y0, v.y); x1 = std::max(x1, v.x); y1 = std::max(y1, v.y); }
      const Pt o{x0, y0};
      auto rel = [&](const Pt& v) { return Pt{v.x - o.x, v.y - o.y}; };
      Mesher C(p);
      C.X0 = 0; C.Y0 = 0; C.X1 = x1 - x0; C.Y1 = y1 - y0;
      for (auto& [a, b] : M.size_edges) {   // polygon edges near the cell, clipped (Manhattan), cell frame
        if (a.x != b.x && a.y != b.y) { C.size_edges.push_back({rel(a), rel(b)}); continue; }
        i64 ex0 = std::max(std::min(a.x, b.x), x0 - marg), ex1 = std::min(std::max(a.x, b.x), x1 + marg);
        i64 ey0 = std::max(std::min(a.y, b.y), y0 - marg), ey1 = std::min(std::max(a.y, b.y), y1 + marg);
        if (ex0 > ex1 || ey0 > ey1) continue;
        C.size_edges.push_back({rel({ex0, ey0}), rel({ex1, ey1})});
      }
      std::sort(C.size_edges.begin(), C.size_edges.end(), [](const auto& u, const auto& v) {
        return u.first < v.first || (u.first == v.first && u.second < v.second);
      });
      C.size_edges.erase(std::unique(C.size_edges.begin(), C.size_edges.end(), [](const auto& u, const auto& v) {
        return u.first == v.first && u.second == v.second;
      }), C.size_edges.end());
      for (auto& [v, f] : csrc[size_t(&cl - cells.data())]) C.vsrc.push_back({rel(v), f});
      C.vgrade = vgrade;
      C.init_grid();
      std::map<Pt, int> vid;
      auto vnode = [&](const Pt& v, uint8_t k) {
        auto it = vid.find(v);
        if (it != vid.end()) { C.kind[it->second] |= k; return it->second; }
        int id = C.add_node(v, k); vid[v] = id; return id;
      };
      for (auto& L : cl.loops)
        for (size_t i = 0; i < L.size(); ++i) {
          const Pt a = L[i], b = L[(i + 1) % L.size()];
          std::vector<Pt> cut{a, b};
          for (auto it = bp.lower_bound(std::min(a, b)); it != bp.end() && !(std::max(a, b) < *it); ++it)
            if (orient(a, b, *it) == 0 && on_seg(a, b, *it) && !(*it == a) && !(*it == b)) cut.push_back(*it);
          std::sort(cut.begin(), cut.end(), [&](const Pt& u, const Pt& v) { return Mesher::len2(a, u) < Mesher::len2(a, v); });
          for (size_t k = 0; k + 1 < cut.size(); ++k) {
            const Pt u = cut[k], v = cut[k + 1];
            const uint8_t kd = on_outline(u, v) ? 1 : 4;
            std::vector<int> ids{vnode(rel(u), kd)};
            for (auto& w : split_fixed(u, v)) ids.push_back(vnode(rel(w), kd));
            ids.push_back(vnode(rel(v), kd));
            for (size_t j = 0; j + 1 < ids.size(); ++j) C.front_add(ids[j], ids[j + 1], cl.material);
          }
        }
      C.run();
      C.delaunay_flip();
      C.smooth();
      C.delaunay_flip();
      C.refine(8);
      C.smooth();
      C.delaunay_flip();
      M.steps += C.steps;
      std::vector<int> map(C.nodes.size());
      for (size_t i = 0; i < C.nodes.size(); ++i) {
        const Pt g{C.nodes[i].x + o.x, C.nodes[i].y + o.y};
        auto it = gid.find(g);
        if (it == gid.end()) { int id = int(M.nodes.size()); M.nodes.push_back(g); M.kind.push_back(C.kind[i]); gid[g] = id; map[i] = id; }
        else { M.kind[size_t(it->second)] |= C.kind[i]; map[i] = it->second; }
      }
      for (size_t t = 0; t < C.tris.size(); ++t) {
        M.tris.push_back({map[size_t(C.tris[t][0])], map[size_t(C.tris[t][1])], map[size_t(C.tris[t][2])]});
        M.tmat.push_back(C.tmat[t]);
      }
    }
  } else {
    M.X0 = WX0; M.X1 = WX1; M.Y0 = WY0; M.Y1 = WY1;
    std::set<std::pair<Pt, Pt>> loop_edges;
    std::vector<Pt> on_boundary;
    for (auto& L : c.loops)
      for (size_t i = 0; i < L.size(); ++i) {
        Pt a{L[i].x * q, L[i].y * q}, b{L[(i + 1) % L.size()].x * q, L[(i + 1) % L.size()].y * q};
        bool w = onW(a, b);
        segs.push_back({a, b, 1, w ? -1 : 0, uint8_t(w ? 3 : 1), false, {}});
        loop_edges.insert({std::min(a, b), std::max(a, b)});
        if (a.x == WX0 || a.x == WX1 || a.y == WY0 || a.y == WY1) on_boundary.push_back(a);
      }
    Pt WC[4] = {{WX0, WY0}, {WX1, WY0}, {WX1, WY1}, {WX0, WY1}};
    domain.push_back({WC[0], WC[1], WC[2], WC[3]});
    for (int s = 0; s < 4; ++s) {
      Pt a = WC[s], b = WC[(s + 1) % 4];
      std::vector<Pt> pts{a, b};
      for (auto& v : on_boundary) if (orient(a, b, v) == 0 && on_seg(a, b, v) && !(v == a) && !(v == b)) pts.push_back(v);
      std::sort(pts.begin(), pts.end(), [&](const Pt& u, const Pt& v) {
        return Mesher::len2(a, u) < Mesher::len2(a, v);
      });
      pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
      for (size_t i = 0; i + 1 < pts.size(); ++i) {
        Pt u = pts[i], v = pts[i + 1];
        if (loop_edges.count({std::min(u, v), std::max(u, v)})) continue;
        segs.push_back({u, v, 0, -1, 2, false, {}});
      }
    }
  }
  if (!p.territory) {
  M.init_grid();
  // nodes and initial front
  std::map<Pt, int> vid;
  auto vnode = [&](const Pt& v, uint8_t k) {
    auto it = vid.find(v);
    if (it != vid.end()) { M.kind[it->second] |= k; return it->second; }
    int id = M.add_node(v, k); vid[v] = id; return id;
  };
  for (auto& s : segs) {
    std::vector<int> ids{vnode(s.a, s.kind)};
    if (s.fixed) for (auto& v : s.pts) ids.push_back(vnode(v, s.kind));
    else for (auto& v : split_segment(M, s.a, s.b)) ids.push_back(M.add_node(v, s.kind));
    ids.push_back(vnode(s.b, s.kind));
    for (size_t i = 0; i + 1 < ids.size(); ++i) {
      if (s.left >= 0) M.front_add(ids[i], ids[i + 1], uint8_t(s.left));
      if (s.right >= 0) M.front_add(ids[i + 1], ids[i], uint8_t(s.right));
    }
  }
  M.run();
  M.smooth();
  }

  // canonical numbering
  const size_t N = M.nodes.size();
  std::vector<int> order(N);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int u, int v) { return M.nodes[u] < M.nodes[v]; });
  std::vector<int> inv(N);
  for (size_t i = 0; i < N; ++i) inv[order[i]] = int(i);
  Mesh out;
  out.q = p.q;
  out.domain = domain;
  out.n_ties = n_ties;
  out.n_front_steps = M.steps;
  out.nodes.resize(N); out.node_kind.resize(N);
  for (size_t i = 0; i < N; ++i) { out.nodes[i] = M.nodes[order[i]]; out.node_kind[i] = M.kind[order[i]]; }
  std::vector<std::pair<std::array<int32_t, 3>, uint8_t>> T;
  for (size_t t = 0; t < M.tris.size(); ++t) {
    std::array<int32_t, 3> v{inv[M.tris[t][0]], inv[M.tris[t][1]], inv[M.tris[t][2]]};
    int m = int(std::min_element(v.begin(), v.end()) - v.begin());
    std::rotate(v.begin(), v.begin() + m, v.end());
    T.push_back({v, M.tmat[t]});
  }
  std::sort(T.begin(), T.end());
  for (auto& [v, l] : T) { out.tris.push_back(v); out.tri_material.push_back(l); }

  // ownership: territory mode -> every node of the territory; window mode -> within own_dist of the target
  // and not closer to another shape
  out.owned.assign(N, p.territory ? 1 : 0);
  if (!p.territory) {
    std::vector<std::pair<Pt, Pt>> te, oe;
    for (size_t li = 0; li < c.loops.size(); ++li) {
      const auto& L = c.loops[li];
      for (size_t i = 0; i < L.size(); ++i) {
        Pt a{L[i].x * q, L[i].y * q}, b{L[(i + 1) % L.size()].x * q, L[(i + 1) % L.size()].y * q};
        (c.loop_target[li] ? te : oe).push_back({a, b});
      }
    }
    std::vector<uint8_t> notsel(c.loop_target.size());
    for (size_t i = 0; i < notsel.size(); ++i) notsel[i] = !c.loop_target[i];
    const double od2 = (p.own_dist * q) * (p.own_dist * q);
    for (size_t i = 0; i < N; ++i) {
      double x = double(out.nodes[i].x), y = double(out.nodes[i].y);
      double dt = 1e300, dn = 1e300;
      for (auto& e : te) dt = std::min(dt, seg_dist2(x, y, e.first, e.second));
      for (auto& e : oe) dn = std::min(dn, seg_dist2(x, y, e.first, e.second));
      // inside a shape counts as distance 0 (2x scale keeps the test point off the edges' grid)
      if (dt > 0 && winding(c.loops, &c.loop_target, 2 * out.nodes[i].x + 1, 2 * out.nodes[i].y + 1, 2 * q) != 0 &&
          winding(c.loops, &c.loop_target, 2 * out.nodes[i].x - 1, 2 * out.nodes[i].y - 1, 2 * q) != 0) dt = 0;
      if (dn > 0 && winding(c.loops, &notsel, 2 * out.nodes[i].x + 1, 2 * out.nodes[i].y + 1, 2 * q) != 0 &&
          winding(c.loops, &notsel, 2 * out.nodes[i].x - 1, 2 * out.nodes[i].y - 1, 2 * q) != 0) dn = 0;
      out.owned[i] = (dt <= od2 && dt <= dn) ? 1 : 0;
    }
  }

  // quality
  double amin = 180;
  for (auto& t : out.tris)
    for (int k = 0; k < 3; ++k) {
      const Pt &A = out.nodes[t[k]], &B = out.nodes[t[(k + 1) % 3]], &C = out.nodes[t[(k + 2) % 3]];
      double ux = double(B.x - A.x), uy = double(B.y - A.y), vx = double(C.x - A.x), vy = double(C.y - A.y);
      double ang = std::atan2(std::fabs(ux * vy - uy * vx), ux * vx + uy * vy) * 180.0 / M_PI;
      amin = std::min(amin, ang);
    }
  out.min_angle_deg = amin;

  // fingerprint
  std::vector<int64_t> buf{int64_t(out.q), int64_t(N), int64_t(out.tris.size())};
  for (size_t i = 0; i < N; ++i) { buf.push_back(out.nodes[i].x); buf.push_back(out.nodes[i].y); buf.push_back(out.node_kind[i] | (out.owned[i] << 4)); }
  for (size_t t = 0; t < out.tris.size(); ++t) { for (int k = 0; k < 3; ++k) buf.push_back(out.tris[t][k]); buf.push_back(out.tri_material[t]); }
  murmur3_128(buf.data(), buf.size() * 8, 0x3E54, out.fingerprint);
  return out;
}

std::vector<std::array<double, 2>> nodes_to_chip(const Context& c, const Mesh& m) {
  const int inv = inverse_orient(c.orient);
  std::vector<std::array<double, 2>> r(m.nodes.size());
  for (size_t i = 0; i < m.nodes.size(); ++i) {
    i64 x = m.nodes[i].x + c.sx * m.q, y = m.nodes[i].y + c.sy * m.q;
    apply_orient(inv, x, y);
    r[i] = {double(c.ax) + double(x) / m.q, double(c.ay) + double(y) / m.q};
  }
  return r;
}

std::string check_mesh(const Context& c, const Mesh& m) {
  const i64 q = m.q;
  i128 a_all = 0, a_mat = 0;
  std::map<std::pair<int, int>, int> dir;
  for (size_t t = 0; t < m.tris.size(); ++t) {
    const auto& T = m.tris[t];
    i128 a2 = orient(m.nodes[T[0]], m.nodes[T[1]], m.nodes[T[2]]);
    if (a2 <= 0) return "triangle " + std::to_string(t) + " not positive";
    a_all += a2;
    if (m.tri_material[t]) a_mat += a2;
    for (int k = 0; k < 3; ++k) {
      auto e = std::make_pair(T[k], T[(k + 1) % 3]);
      if (dir.count(e)) return "directed edge used twice";
      dir[e] = 1;
    }
    i64 cx = m.nodes[T[0]].x + m.nodes[T[1]].x + m.nodes[T[2]].x, cy = m.nodes[T[0]].y + m.nodes[T[1]].y + m.nodes[T[2]].y;
    int w = winding(c.loops, nullptr, cx, cy, 3 * q);
    if ((w != 0) != (m.tri_material[t] != 0)) return "triangle " + std::to_string(t) + " material label wrong";
  }
  // every unmatched edge must lie on the domain boundary, in the domain's direction
  for (auto& [e, v] : dir) {
    if (dir.count({e.second, e.first})) continue;
    const Pt &A = m.nodes[e.first], &B = m.nodes[e.second];
    bool onb = false;
    for (auto& L : m.domain)
      for (size_t i = 0; i < L.size() && !onb; ++i) {
        const Pt &u = L[i], &w = L[(i + 1) % L.size()];
        if (orient(u, w, A) == 0 && orient(u, w, B) == 0 && on_seg(u, w, A) && on_seg(u, w, B)) {
          i128 d = i128(w.x - u.x) * (B.x - A.x) + i128(w.y - u.y) * (B.y - A.y);
          onb = d > 0;
        }
      }
    if (!onb) return "unmatched edge off the domain boundary (hole or overlap)";
  }
  i128 dom2 = 0;
  for (auto& L : m.domain)
    for (size_t i = 0; i < L.size(); ++i) dom2 += i128(L[i].x) * L[(i + 1) % L.size()].y - i128(L[(i + 1) % L.size()].x) * L[i].y;
  if (a_all != dom2) return "triangle areas do not sum to the domain area";
  i128 mat2 = 0;
  for (size_t li = 0; li < c.loops.size(); ++li) {
    if (m.domain.size() && !c.loop_target[li] && dom2 != i128((c.w + 2 * c.R) * q) * ((c.h + 2 * c.R) * q) * 2) continue;
    const auto& L = c.loops[li];
    for (size_t i = 0; i < L.size(); ++i) {
      const Pt &a = L[i], &b = L[(i + 1) % L.size()];
      mat2 += i128(a.x * q) * (b.y * q) - i128(b.x * q) * (a.y * q);
    }
  }
  if (a_mat != mat2) return "material triangle area differs from polygon area";
  return "";
}

// ------------------------------------------------------------------ layout driver
std::vector<Ring> window_polys(const Database& db, uint64_t target, const Params& p, size_t* target_pos) {
  const int32_t* tb = db.bbox(target);
  std::vector<uint8_t> on(db.header().n_layers, 0);
  on[db.layer(target)] = 1;
  std::vector<uint64_t> ids = db.query(tb[0] - p.halo, tb[1] - p.halo, tb[2] + p.halo, tb[3] + p.halo, on);
  std::sort(ids.begin(), ids.end());
  std::vector<Ring> out;
  for (uint64_t i : ids) {
    if (i == target && target_pos) *target_pos = out.size();
    Ring r;
    for (uint64_t k = db.voff(i); k < db.voff(i + 1); ++k) r.push_back({db.vtx()[2 * k], db.vtx()[2 * k + 1]});
    out.push_back(std::move(r));
  }
  return out;
}

LayoutResult mesh_layout(const Database& db, int layer, const Params& p, int threads, bool reuse,
                         uint64_t order_seed, int64_t max_targets) {
  LayoutResult R;
  for (uint64_t i = 0; i < db.n_poly(); ++i)
    if (db.layer(i) == layer) {
      R.target.push_back(i);
      if (max_targets >= 0 && int64_t(R.target.size()) >= max_targets) break;
    }
  const size_t n = R.target.size();
  R.h0.assign(n, 0); R.h1.assign(n, 0); R.cls.assign(n, -1); R.rep.assign(n, 0); R.orient.assign(n, 0);
  R.ax.assign(n, 0); R.ay.assign(n, 0); R.sx.assign(n, 0); R.sy.assign(n, 0);
  R.f0.assign(n, 0); R.f1.assign(n, 0); R.n_nodes.assign(n, 0); R.n_tris.assign(n, 0); R.meshed.assign(n, 0);
  threads = std::max(1, threads);
  std::mutex emu;
  auto note_err = [&](const std::string& s) { std::lock_guard<std::mutex> g(emu); if (R.first_error.empty()) R.first_error = s; };

  // work order (optionally shuffled with a fixed-seed xorshift)
  auto make_order = [&](size_t m) {
    std::vector<size_t> o(m);
    std::iota(o.begin(), o.end(), 0);
    if (order_seed) {
      uint64_t s = order_seed;
      for (size_t i = m; i > 1; --i) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        std::swap(o[i - 1], o[s % i]);
      }
    }
    return o;
  };
  auto par = [&](size_t m, const std::vector<size_t>& order, auto&& fn) {
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (int k = 0; k < threads; ++k)
      th.emplace_back([&] { for (size_t j; (j = next.fetch_add(1)) < m;) fn(order[j]); });
    for (auto& t : th) t.join();
  };

  // phase 1: context hash of every target (parallel)
  auto t0 = std::chrono::steady_clock::now();
  par(n, make_order(n), [&](size_t k) {
    try {
      size_t tp = 0;
      auto polys = window_polys(db, R.target[k], p, &tp);
      Context c = make_context(polys, tp, p);
      R.h0[k] = c.hash[0]; R.h1[k] = c.hash[1]; R.orient[k] = c.orient;
      R.ax[k] = c.ax; R.ay[k] = c.ay; R.sx[k] = c.sx; R.sy[k] = c.sy;
    } catch (const std::exception& e) { note_err("target " + std::to_string(R.target[k]) + ": " + e.what()); }
  });
  auto t1 = std::chrono::steady_clock::now();
  R.t_context = std::chrono::duration<double>(t1 - t0).count();

  // classes: sort by (hash, polygon index); representative = smallest index (= smallest quadkey)
  std::vector<size_t> byh(n);
  std::iota(byh.begin(), byh.end(), 0);
  std::sort(byh.begin(), byh.end(), [&](size_t a, size_t b) {
    if (R.h0[a] != R.h0[b]) return R.h0[a] < R.h0[b];
    if (R.h1[a] != R.h1[b]) return R.h1[a] < R.h1[b];
    return a < b;
  });
  std::vector<size_t> rep_of(n);
  for (size_t i = 0; i < n;) {
    size_t j = i;
    while (j < n && R.h0[byh[j]] == R.h0[byh[i]] && R.h1[byh[j]] == R.h1[byh[i]]) ++j;
    for (size_t k = i; k < j; ++k) rep_of[byh[k]] = byh[i];
    i = j;
  }
  // class ids numbered by first appearance in polygon order
  std::vector<int64_t> cid_of_rep(n, -1);
  for (size_t k = 0; k < n; ++k) {
    size_t r = rep_of[k];
    if (cid_of_rep[r] < 0) cid_of_rep[r] = R.n_classes++;
    R.cls[k] = cid_of_rep[r];
    R.rep[k] = R.target[r];
  }

  // phase 2: mesh (all targets, or one per class)
  std::vector<size_t> work;
  for (size_t k = 0; k < n; ++k) if (!reuse || rep_of[k] == k) work.push_back(k);
  auto ord = make_order(work.size());
  std::vector<size_t> wk(work.size());
  for (size_t i = 0; i < work.size(); ++i) wk[i] = work[ord[i]];
  par(wk.size(), wk, [&](size_t k) {
    try {
      size_t tp = 0;
      auto polys = window_polys(db, R.target[k], p, &tp);
      Context c = make_context(polys, tp, p);
      Mesh m = make_mesh(c, p);
      R.f0[k] = m.fingerprint[0]; R.f1[k] = m.fingerprint[1];
      R.n_nodes[k] = int32_t(m.nodes.size()); R.n_tris[k] = int32_t(m.tris.size()); R.meshed[k] = 1;
    } catch (const std::exception& e) { note_err("target " + std::to_string(R.target[k]) + ": " + e.what()); }
  });
  if (reuse)
    for (size_t k = 0; k < n; ++k) {
      size_t r = rep_of[k];
      if (r == k) continue;
      R.f0[k] = R.f0[r]; R.f1[k] = R.f1[r]; R.n_nodes[k] = R.n_nodes[r]; R.n_tris[k] = R.n_tris[r];
    }
  R.t_mesh = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
  return R;
}

}  // namespace mesh
}  // namespace bbo
