#include "bbo_core.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace bbo {

using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }
static unsigned n_threads() { unsigned n = std::thread::hardware_concurrency(); return n ? n : 4; }

std::string quadkey_string(int level, uint32_t x, uint32_t y) {
  std::string s;
  for (int i = level - 1; i >= 0; --i) s.push_back(char('0' + (((y >> i) & 1) << 1 | ((x >> i) & 1))));
  return s;
}

// ------------------------------------------------------------------ memory map helper
struct MappedFile {
  void* p = nullptr; size_t n = 0;
  explicit MappedFile(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    struct stat st; fstat(fd, &st); n = size_t(st.st_size);
    if (n) p = mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) throw std::runtime_error("mmap failed for " + path);
#ifdef MADV_SEQUENTIAL
    if (n) madvise(p, n, MADV_SEQUENTIAL);
#endif
  }
  ~MappedFile() { if (p && n) munmap(p, n); }
};

// ------------------------------------------------------------------ GDS reader
namespace gds {
enum : uint8_t {
  HEADER = 0x00, BGNLIB = 0x01, LIBNAME = 0x02, UNITS = 0x03, ENDLIB = 0x04, BGNSTR = 0x05,
  STRNAME = 0x06, ENDSTR = 0x07, BOUNDARY = 0x08, PATH = 0x09, SREF = 0x0A, AREF = 0x0B,
  TEXT = 0x0C, LAYER = 0x0D, DATATYPE = 0x0E, WIDTH = 0x0F, XY = 0x10, ENDEL = 0x11,
  SNAME = 0x12, COLROW = 0x13, STRANS = 0x1A, MAG = 0x1B, ANGLE = 0x1C, PATHTYPE = 0x21,
  BOX = 0x2D, BGNEXTN = 0x30, ENDEXTN = 0x31
};
static inline uint16_t be16(const uint8_t* p) { return uint16_t(p[0] << 8 | p[1]); }
static inline int16_t bes16(const uint8_t* p) { return int16_t(be16(p)); }
static inline int32_t be32(const uint8_t* p) { return int32_t(uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]); }
static double real8(const uint8_t* p) {
  int sign = p[0] & 0x80, ex = (p[0] & 0x7f) - 64;
  uint64_t m = 0; for (int i = 1; i < 8; ++i) m = (m << 8) | p[i];
  double v = double(m) / 72057594037927936.0 * std::pow(16.0, ex);
  return sign ? -v : v;
}

struct Shape { uint32_t layer_idx; uint32_t start, count; };  // points in Cell::pts
struct Ref {
  std::string name; int32_t cell = -1;
  int32_t x = 0, y = 0;
  bool reflect = false; double mag = 1, angle = 0;
  int cols = 1, rows = 1; int32_t cx = 0, cy = 0, rx = 0, ry = 0;  // AREF corner points
};
struct Cell { std::string name; std::vector<int32_t> pts; std::vector<Shape> shapes; std::vector<Ref> refs; bool referenced = false; };

struct Library {
  double dbu_m = 1e-9;
  std::vector<Cell> cells;
  std::vector<LayerId> layers;
  std::unordered_map<uint32_t, uint32_t> layer_map;
  uint32_t layer_index(int16_t l, int16_t d) {
    uint32_t k = uint32_t(uint16_t(l)) << 16 | uint16_t(d);
    auto it = layer_map.find(k);
    if (it != layer_map.end()) return it->second;
    uint32_t i = uint32_t(layers.size()); layers.push_back({l, d}); layer_map[k] = i; return i;
  }
};

// Path (centreline + width) to one quad per segment; extension for pathtype 2.
static void path_to_quads(Cell& c, uint32_t li, const std::vector<int32_t>& xy, int32_t width, int pathtype) {
  double hw = std::abs(width) * 0.5;
  size_t n = xy.size() / 2;
  for (size_t i = 0; i + 1 < n; ++i) {
    double ax = xy[2 * i], ay = xy[2 * i + 1], bx = xy[2 * i + 2], by = xy[2 * i + 3];
    double dx = bx - ax, dy = by - ay, L = std::hypot(dx, dy);
    if (L == 0) continue;
    dx /= L; dy /= L;
    double cap = pathtype == 2 ? hw : 0;
    double ea = i == 0 ? cap : hw, eb = i + 2 == n ? cap : hw;  // interior joins overlap by hw
    ax -= dx * ea; ay -= dy * ea; bx += dx * eb; by += dy * eb;
    double nx = -dy * hw, ny = dx * hw;
    uint32_t start = uint32_t(c.pts.size() / 2);
    double q[8] = {ax + nx, ay + ny, bx + nx, by + ny, bx - nx, by - ny, ax - nx, ay - ny};
    for (double v : q) c.pts.push_back(int32_t(std::llround(v)));
    c.shapes.push_back({li, start, 4});
  }
}

static Library read(const std::string& path) {
  MappedFile f(path);
  const uint8_t* p = static_cast<const uint8_t*>(f.p);
  const uint8_t* end = p + f.n;
  Library lib;
  Cell* cell = nullptr;
  std::unordered_map<std::string, int32_t> by_name;
  enum El { NONE, BND, PTH, REF, AREF_, BOXE, OTHER } el = NONE;
  int16_t lay = 0, dt = 0; int32_t width = 0; int pathtype = 0;
  std::vector<int32_t> xy; Ref ref;
  while (p + 4 <= end) {
    uint16_t len = be16(p); uint8_t rt = p[2];
    if (len < 4) { if (len == 0) { p += 2; continue; } break; }
    const uint8_t* d = p + 4; size_t dn = len - 4;
    switch (rt) {
      case UNITS: lib.dbu_m = real8(d + 8); break;
      case BGNSTR: lib.cells.emplace_back(); cell = &lib.cells.back(); break;
      case STRNAME: { std::string s(reinterpret_cast<const char*>(d), dn); while (!s.empty() && s.back() == 0) s.pop_back();
        cell->name = s; by_name[s] = int32_t(lib.cells.size() - 1); } break;
      case ENDSTR: cell = nullptr; break;
      case BOUNDARY: el = BND; xy.clear(); break;
      case PATH: el = PTH; xy.clear(); width = 0; pathtype = 0; break;
      case BOX: el = BOXE; xy.clear(); break;
      case SREF: el = REF; ref = Ref(); break;
      case AREF: el = AREF_; ref = Ref(); break;
      case TEXT: el = OTHER; break;
      case LAYER: lay = bes16(d); break;
      case DATATYPE: dt = bes16(d); break;
      case 0x2E: dt = bes16(d); break;  // BOXTYPE
      case WIDTH: width = be32(d); break;
      case PATHTYPE: pathtype = bes16(d); break;
      case SNAME: { std::string s(reinterpret_cast<const char*>(d), dn); while (!s.empty() && s.back() == 0) s.pop_back(); ref.name = s; } break;
      case STRANS: ref.reflect = (d[0] & 0x80) != 0; break;
      case MAG: ref.mag = real8(d); break;
      case ANGLE: ref.angle = real8(d); break;
      case COLROW: ref.cols = bes16(d); ref.rows = bes16(d + 2); break;
      case XY:
        if (el == REF) { ref.x = be32(d); ref.y = be32(d + 4); }
        else if (el == AREF_ && dn >= 24) {
          ref.x = be32(d); ref.y = be32(d + 4); ref.cx = be32(d + 8); ref.cy = be32(d + 12); ref.rx = be32(d + 16); ref.ry = be32(d + 20);
        } else { for (size_t i = 0; i + 4 <= dn; i += 4) xy.push_back(be32(d + i)); }
        break;
      case ENDEL:
        if (cell) {
          if ((el == BND || el == BOXE) && xy.size() >= 6) {
            size_t n = xy.size() / 2;
            if (n > 1 && xy[0] == xy[2 * n - 2] && xy[1] == xy[2 * n - 1]) --n;
            uint32_t li = lib.layer_index(lay, dt);
            cell->shapes.push_back({li, uint32_t(cell->pts.size() / 2), uint32_t(n)});
            cell->pts.insert(cell->pts.end(), xy.begin(), xy.begin() + 2 * n);
          } else if (el == PTH && xy.size() >= 4) {
            path_to_quads(*cell, lib.layer_index(lay, dt), xy, width, pathtype);
          } else if (el == REF || el == AREF_) {
            cell->refs.push_back(ref);
          }
        }
        el = NONE; break;
      case ENDLIB: p = end; continue;
      default: break;
    }
    p += len;
  }
  for (auto& c : lib.cells)
    for (auto& r : c.refs) {
      auto it = by_name.find(r.name);
      if (it != by_name.end()) { r.cell = it->second; lib.cells[it->second].referenced = true; }
    }
  return lib;
}

struct Xf { double a = 1, b = 0, c = 0, d = 1, tx = 0, ty = 0; };  // [x';y'] = [a b; c d][x;y] + t
static Xf compose(const Xf& P, const Xf& C) {  // P after C
  Xf r;
  r.a = P.a * C.a + P.b * C.c; r.b = P.a * C.b + P.b * C.d;
  r.c = P.c * C.a + P.d * C.c; r.d = P.c * C.b + P.d * C.d;
  r.tx = P.a * C.tx + P.b * C.ty + P.tx; r.ty = P.c * C.tx + P.d * C.ty + P.ty;
  return r;
}
static Xf ref_xf(const Ref& r, double ox, double oy) {
  double th = r.angle * M_PI / 180.0, cs = std::cos(th), sn = std::sin(th);
  // snap exact right angles
  auto snap = [](double v) { return std::abs(v) < 1e-12 ? 0.0 : (std::abs(std::abs(v) - 1) < 1e-12 ? (v > 0 ? 1.0 : -1.0) : v); };
  cs = snap(cs); sn = snap(sn);
  double m = r.mag, fy = r.reflect ? -1.0 : 1.0;
  Xf x; x.a = m * cs; x.b = -m * sn * fy; x.c = m * sn; x.d = m * cs * fy; x.tx = ox; x.ty = oy;
  return x;
}
}  // namespace gds

// ------------------------------------------------------------------ flat polygon store used while building
struct Flat {
  std::vector<int32_t> bbox;   // 4 per polygon
  std::vector<uint64_t> voff;  // n+1
  std::vector<int32_t> vtx;    // 2 per vertex
  std::vector<uint16_t> layer;
};

static void flatten_cell(const gds::Library& lib, int ci, const gds::Xf& X, Flat& out, int depth) {
  if (depth > 64) throw std::runtime_error("GDS hierarchy too deep (cycle?)");
  const gds::Cell& c = lib.cells[ci];
  bool ident = X.a == 1 && X.b == 0 && X.c == 0 && X.d == 1;
  for (const auto& s : c.shapes) {
    int32_t bx0 = INT32_MAX, by0 = INT32_MAX, bx1 = INT32_MIN, by1 = INT32_MIN;
    for (uint32_t k = 0; k < s.count; ++k) {
      double x = c.pts[2 * (s.start + k)], y = c.pts[2 * (s.start + k) + 1];
      int32_t X2, Y2;
      if (ident) { X2 = int32_t(x + X.tx); Y2 = int32_t(y + X.ty); }
      else { X2 = int32_t(std::llround(X.a * x + X.b * y + X.tx)); Y2 = int32_t(std::llround(X.c * x + X.d * y + X.ty)); }
      out.vtx.push_back(X2); out.vtx.push_back(Y2);
      bx0 = std::min(bx0, X2); by0 = std::min(by0, Y2); bx1 = std::max(bx1, X2); by1 = std::max(by1, Y2);
    }
    out.bbox.insert(out.bbox.end(), {bx0, by0, bx1, by1});
    out.voff.push_back(out.vtx.size() / 2);
    out.layer.push_back(uint16_t(s.layer_idx));
  }
  for (const auto& r : c.refs) {
    if (r.cell < 0) continue;
    int cols = std::max(1, r.cols), rows = std::max(1, r.rows);
    bool aref = r.cols > 0 && (r.cx != 0 || r.cy != 0 || r.rx != 0 || r.ry != 0);
    double dcx = aref ? double(r.cx - r.x) / cols : 0, dcy = aref ? double(r.cy - r.y) / cols : 0;
    double drx = aref ? double(r.rx - r.x) / rows : 0, dry = aref ? double(r.ry - r.y) / rows : 0;
    if (!aref) cols = rows = 1;
    for (int j = 0; j < rows; ++j)
      for (int i = 0; i < cols; ++i) {
        gds::Xf L = gds::ref_xf(r, r.x + i * dcx + j * drx, r.y + i * dcy + j * dry);
        flatten_cell(lib, r.cell, gds::compose(X, L), out, depth + 1);
      }
  }
}

// ------------------------------------------------------------------ rasterizer
// Adds weight * area-coverage of polygon (pixel coords, y up, row 0 = bottom) to buf (W x H floats).
static void rasterize(const double* xs, const double* ys, int n, int W, int H, float* buf, float weight,
                      std::vector<double>& cross) {
  double minx = xs[0], maxx = xs[0], miny = ys[0], maxy = ys[0];
  for (int i = 1; i < n; ++i) { minx = std::min(minx, xs[i]); maxx = std::max(maxx, xs[i]); miny = std::min(miny, ys[i]); maxy = std::max(maxy, ys[i]); }
  if (maxx <= 0 || maxy <= 0 || minx >= W || miny >= H) return;
  bool rect = false;
  if (n == 4) {
    rect = (xs[0] == xs[1] && ys[1] == ys[2] && xs[2] == xs[3] && ys[3] == ys[0]) ||
           (ys[0] == ys[1] && xs[1] == xs[2] && ys[2] == ys[3] && xs[3] == xs[0]);
  }
  if (!rect && maxx - minx < 1.0 && maxy - miny < 1.0) {  // sub-pixel: deposit area at centre
    double a = 0; for (int i = 0, j = n - 1; i < n; j = i++) a += (xs[j] + xs[i]) * (ys[j] - ys[i]);
    int px = int((minx + maxx) * 0.5), py = int((miny + maxy) * 0.5);
    if (px >= 0 && px < W && py >= 0 && py < H) buf[size_t(py) * W + px] += weight * float(std::abs(a) * 0.5);
    return;
  }
  double cx0 = std::max(minx, 0.0), cx1 = std::min(maxx, double(W)), cy0 = std::max(miny, 0.0), cy1 = std::min(maxy, double(H));
  int j0 = int(std::floor(cy0)), j1 = std::min(H, int(std::ceil(cy1)));
  if (rect) {
    int i0 = int(std::floor(cx0)), i1 = std::min(W, int(std::ceil(cx1)));
    for (int j = j0; j < j1; ++j) {
      double fy = std::min(cy1, j + 1.0) - std::max(cy0, double(j));
      if (fy <= 0) continue;
      float* row = buf + size_t(j) * W;
      for (int i = i0; i < i1; ++i) {
        double fx = std::min(cx1, i + 1.0) - std::max(cx0, double(i));
        if (fx > 0) row[i] += weight * float(fx * fy);
      }
    }
    return;
  }
  const int SS = 4;
  for (int j = j0; j < j1; ++j) {
    float* row = buf + size_t(j) * W;
    for (int s = 0; s < SS; ++s) {
      double y = j + (s + 0.5) / SS;
      if (y < miny || y > maxy) continue;
      cross.clear();
      for (int i = 0, k = n - 1; i < n; k = i++) {
        double ya = ys[k], yb = ys[i];
        if ((ya <= y && y < yb) || (yb <= y && y < ya)) cross.push_back(xs[k] + (y - ya) / (yb - ya) * (xs[i] - xs[k]));
      }
      std::sort(cross.begin(), cross.end());
      for (size_t q = 0; q + 1 < cross.size(); q += 2) {
        double xl = std::max(cross[q], 0.0), xr = std::min(cross[q + 1], double(W));
        if (xr <= xl) continue;
        int il = int(xl), ir = std::min(W - 1, int(xr));
        float w = weight / SS;
        if (il == ir) { row[il] += w * float(xr - xl); continue; }
        row[il] += w * float(il + 1 - xl);
        for (int i = il + 1; i < ir; ++i) row[i] += w;
        row[ir] += w * float(xr - ir);
      }
    }
  }
}

// ------------------------------------------------------------------ build
static uint32_t ceil_log2(uint64_t v) { uint32_t l = 0; while ((uint64_t(1) << l) < v) ++l; return l; }

BuildStats Database::build(const std::string& gds_path, const std::string& out_path) {
  BuildStats st;
  auto t0 = Clock::now();
  gds::Library lib = gds::read(gds_path);
  st.t_parse = secs(t0);
  st.n_cells = lib.cells.size();
  for (auto& c : lib.cells) st.n_refs += c.refs.size();
  if (lib.layers.size() > 1024) throw std::runtime_error("more than 1024 layers");

  t0 = Clock::now();
  Flat flat; flat.voff.push_back(0);
  for (int ci = 0; ci < int(lib.cells.size()); ++ci)
    if (!lib.cells[ci].referenced) flatten_cell(lib, ci, gds::Xf(), flat, 0);
  lib.cells.clear(); lib.cells.shrink_to_fit();
  st.t_flatten = secs(t0);
  const uint64_t n = flat.layer.size();
  if (n == 0) throw std::runtime_error("no polygons found in " + gds_path);

  t0 = Clock::now();
  int64_t bx0 = INT64_MAX, by0 = INT64_MAX, bx1 = INT64_MIN, by1 = INT64_MIN;
  for (uint64_t i = 0; i < n; ++i) {
    bx0 = std::min<int64_t>(bx0, flat.bbox[4 * i]); by0 = std::min<int64_t>(by0, flat.bbox[4 * i + 1]);
    bx1 = std::max<int64_t>(bx1, flat.bbox[4 * i + 2]); by1 = std::max<int64_t>(by1, flat.bbox[4 * i + 3]);
  }
  Header H; std::memset(&H, 0, sizeof H);
  std::memcpy(H.magic, "BBODB01", 8);
  H.n_poly = n; H.n_vert = flat.vtx.size() / 2;
  H.dbu_m = lib.dbu_m;
  H.bbox[0] = bx0; H.bbox[1] = by0; H.bbox[2] = bx1; H.bbox[3] = by1;
  H.log2s = std::max<uint32_t>(ceil_log2(uint64_t(std::max<int64_t>({bx1 - bx0, by1 - by0, 1}))), 8);
  H.x0 = bx0; H.y0 = by0;
  // leaf tiles about 16 um (guide: "stop at tens-of-micron tiles")
  int leaf_log = int(std::lround(std::log2(16e-6 / lib.dbu_m)));
  H.leaf_level = uint32_t(std::clamp<int>(int(H.log2s) - leaf_log, 0, 28));
  H.n_layers = uint32_t(lib.layers.size());
  for (size_t i = 0; i < lib.layers.size(); ++i) H.layers[i] = lib.layers[i];
  uint32_t g = H.n_layers <= 4 ? 12 : H.n_layers <= 16 ? 11 : 10;
  H.pyr_level = std::min(g, H.log2s);

  // keys: loose quadtree (looseness 2) -> level = deepest whose cell side >= object extent
  std::vector<std::pair<uint64_t, uint32_t>> kp(n);
  {
    auto work = [&](uint64_t a, uint64_t b) {
      for (uint64_t i = a; i < b; ++i) {
        const int32_t* bb = &flat.bbox[4 * i];
        uint64_t ext = uint64_t(std::max<int64_t>(int64_t(bb[2]) - bb[0], int64_t(bb[3]) - bb[1]));
        int l = int(H.leaf_level);
        while (l > 0 && (uint64_t(1) << (H.log2s - l)) < ext) --l;
        int sh = int(H.log2s) - l;
        uint64_t cx = uint64_t(((int64_t(bb[0]) + bb[2]) / 2 - H.x0)) >> sh;
        uint64_t cy = uint64_t(((int64_t(bb[1]) + bb[3]) / 2 - H.y0)) >> sh;
        kp[i] = {make_key(l, morton(uint32_t(cx), uint32_t(cy))), uint32_t(i)};
      }
    };
    unsigned T = n_threads(); std::vector<std::thread> th;
    for (unsigned t = 0; t < T; ++t) th.emplace_back(work, n * t / T, n * (t + 1) / T);
    for (auto& x : th) x.join();
    // parallel chunk sort + merge
    std::vector<uint64_t> cuts; for (unsigned t = 0; t <= T; ++t) cuts.push_back(n * t / T);
    th.clear();
    for (unsigned t = 0; t < T; ++t) th.emplace_back([&, t] { std::sort(kp.begin() + cuts[t], kp.begin() + cuts[t + 1]); });
    for (auto& x : th) x.join();
    for (size_t w = 1; w < T; w *= 2)
      for (size_t t = 0; t + w < T; t += 2 * w)
        std::inplace_merge(kp.begin() + cuts[t], kp.begin() + cuts[t + w], kp.begin() + cuts[std::min<size_t>(t + 2 * w, T)]);
  }
  // permute into sorted order
  std::vector<uint64_t> keys(n); std::vector<int32_t> bbox(4 * n); std::vector<uint64_t> voff(n + 1);
  std::vector<int32_t> vtx(flat.vtx.size()); std::vector<uint16_t> lay(n);
  voff[0] = 0;
  for (uint64_t i = 0; i < n; ++i) {
    uint32_t s = kp[i].second;
    keys[i] = kp[i].first;
    std::memcpy(&bbox[4 * i], &flat.bbox[4 * s], 16);
    uint64_t a = flat.voff[s], b = flat.voff[s + 1];
    std::memcpy(&vtx[2 * voff[i]], &flat.vtx[2 * a], (b - a) * 8);
    voff[i + 1] = voff[i] + (b - a);
    lay[i] = flat.layer[s];
  }
  kp.clear(); kp.shrink_to_fit(); flat = Flat();
  st.t_index = secs(t0);

  // density pyramid (per layer, levels g..0, coverage as u16)
  t0 = Clock::now();
  const uint32_t G = 1u << H.pyr_level;
  std::vector<std::vector<uint32_t>> by_layer(H.n_layers);
  for (uint64_t i = 0; i < n; ++i) by_layer[lay[i]].push_back(uint32_t(i));
  uint64_t per_layer = 0; for (int l = int(H.pyr_level); l >= 0; --l) per_layer += uint64_t(1) << (2 * l);
  std::vector<uint16_t> pyr(per_layer * H.n_layers);
  {
    std::atomic<uint32_t> next{0};
    auto work = [&] {
      std::vector<float> grid; std::vector<double> xs, ys, cross;
      for (;;) {
        uint32_t li = next++;
        if (li >= H.n_layers) break;
        grid.assign(size_t(G) * G, 0.f);
        double scale = double(G) / double(uint64_t(1) << H.log2s);
        for (uint32_t i : by_layer[li]) {
          uint64_t a = voff[i], b = voff[i + 1]; int m = int(b - a);
          xs.resize(m); ys.resize(m);
          for (int k = 0; k < m; ++k) { xs[k] = (vtx[2 * (a + k)] - H.x0) * scale; ys[k] = (vtx[2 * (a + k) + 1] - H.y0) * scale; }
          rasterize(xs.data(), ys.data(), m, int(G), int(G), grid.data(), 1.f, cross);
        }
        uint16_t* out = pyr.data() + per_layer * li;
        uint32_t side = G;
        for (int lv = int(H.pyr_level); lv >= 0; --lv) {
          for (size_t q = 0; q < size_t(side) * side; ++q) out[q] = uint16_t(std::lround(std::min(1.f, grid[q]) * 65535.f));
          out += size_t(side) * side;
          if (lv == 0) break;
          uint32_t h = side / 2;
          for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < h; ++x)
              grid[size_t(y) * h + x] = 0.25f * (std::min(1.f, grid[size_t(2 * y) * side + 2 * x]) + std::min(1.f, grid[size_t(2 * y) * side + 2 * x + 1]) +
                                                 std::min(1.f, grid[size_t(2 * y + 1) * side + 2 * x]) + std::min(1.f, grid[size_t(2 * y + 1) * side + 2 * x + 1]));
          side = h;
        }
      }
    };
    unsigned T = std::min<unsigned>(n_threads(), H.n_layers); std::vector<std::thread> th;
    for (unsigned t = 0; t < T; ++t) th.emplace_back(work);
    for (auto& x : th) x.join();
  }
  st.t_pyramid = secs(t0);

  // write
  t0 = Clock::now();
  auto align = [](uint64_t v) { return (v + 63) & ~uint64_t(63); };
  uint64_t off = align(sizeof(Header));
  H.off_keys = off; off = align(off + n * 8);
  H.off_bbox = off; off = align(off + n * 16);
  H.off_voff = off; off = align(off + (n + 1) * 8);
  H.off_vtx = off; off = align(off + vtx.size() * 4);
  H.off_layer = off; off = align(off + n * 2);
  H.off_pyr = off; off = align(off + pyr.size() * 2);
  H.file_size = off;
  std::string tmp = out_path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + tmp);
  auto put = [&](uint64_t at, const void* p, size_t bytes) {
    std::fseek(f, long(at), SEEK_SET);
    if (bytes && std::fwrite(p, 1, bytes, f) != bytes) throw std::runtime_error("write failed");
  };
  put(0, &H, sizeof H);
  put(H.off_keys, keys.data(), n * 8);
  put(H.off_bbox, bbox.data(), n * 16);
  put(H.off_voff, voff.data(), (n + 1) * 8);
  put(H.off_vtx, vtx.data(), vtx.size() * 4);
  put(H.off_layer, lay.data(), n * 2);
  put(H.off_pyr, pyr.data(), pyr.size() * 2);
  if (H.file_size > H.off_pyr + pyr.size() * 2) { uint8_t z = 0; put(H.file_size - 1, &z, 1); }
  std::fclose(f);
  std::rename(tmp.c_str(), out_path.c_str());
  st.t_write = secs(t0);
  return st;
}

// ------------------------------------------------------------------ open / query
Database::~Database() { if (map_) munmap(map_, map_len_); }

void Database::open(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  struct stat st; fstat(fd, &st);
  map_len_ = size_t(st.st_size);
  map_ = mmap(nullptr, map_len_, PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  if (map_ == MAP_FAILED) { map_ = nullptr; throw std::runtime_error("mmap failed"); }
  hdr_ = static_cast<Header*>(map_);
  if (std::memcmp(hdr_->magic, "BBODB01", 8) != 0 || hdr_->file_size > map_len_) throw std::runtime_error("not a .bbo v1 file: " + path);
  auto* base = static_cast<const uint8_t*>(map_);
  keys_ = reinterpret_cast<const uint64_t*>(base + hdr_->off_keys);
  bbox_ = reinterpret_cast<const int32_t*>(base + hdr_->off_bbox);
  voff_ = reinterpret_cast<const uint64_t*>(base + hdr_->off_voff);
  vtx_ = reinterpret_cast<const int32_t*>(base + hdr_->off_vtx);
  layer_ = reinterpret_cast<const uint16_t*>(base + hdr_->off_layer);
  madvise(map_, map_len_, MADV_RANDOM);
  level_begin_.assign(hdr_->leaf_level + 2, 0);
  for (uint32_t l = 0; l <= hdr_->leaf_level + 1; ++l)
    level_begin_[l] = uint64_t(std::lower_bound(keys_, keys_ + hdr_->n_poly, make_key(int(l), 0)) - keys_);
  pyr_off_.clear();
  uint64_t o = hdr_->off_pyr;
  for (uint32_t li = 0; li < hdr_->n_layers; ++li)
    for (int lv = int(hdr_->pyr_level); lv >= 0; --lv) { pyr_off_.push_back(o); o += (uint64_t(1) << (2 * lv)) * 2; }
}

const uint16_t* Database::pyr(int li, int level) const {
  size_t per = hdr_->pyr_level + 1;
  return reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(map_) + pyr_off_[li * per + (hdr_->pyr_level - level)]);
}

void Database::key_ranges(int l, uint32_t cx0, uint32_t cy0, uint32_t cx1, uint32_t cy1,
                          std::vector<std::pair<uint64_t, uint64_t>>& out) {
  // recursive descent over the quadtree; a node fully inside the box is one contiguous key range
  struct Node { int d; uint32_t x, y; };
  std::vector<Node> st{{0, 0, 0}};
  size_t first = out.size();
  while (!st.empty()) {
    Node nd = st.back(); st.pop_back();
    int sh = l - nd.d;
    uint64_t nx0 = uint64_t(nd.x) << sh, ny0 = uint64_t(nd.y) << sh;
    uint64_t nx1 = nx0 + (uint64_t(1) << sh) - 1, ny1 = ny0 + (uint64_t(1) << sh) - 1;
    if (nx1 < cx0 || nx0 > cx1 || ny1 < cy0 || ny0 > cy1) continue;
    if (nx0 >= cx0 && nx1 <= cx1 && ny0 >= cy0 && ny1 <= cy1) {
      uint64_t lo = morton(nd.x, nd.y) << (2 * sh);
      out.push_back({lo, lo + (uint64_t(1) << (2 * sh))});
      continue;
    }
    // push children in reverse Morton order so ranges come out sorted
    for (int q = 3; q >= 0; --q) st.push_back({nd.d + 1, nd.x * 2 + (q & 1), nd.y * 2 + (q >> 1)});
  }
  // merge adjacent ranges
  size_t w = first;
  for (size_t r = first; r < out.size(); ++r) {
    if (w > first && out[w - 1].second == out[r].first) out[w - 1].second = out[r].second;
    else out[w++] = out[r];
  }
  out.resize(w);
}

std::vector<uint64_t> Database::query(int64_t x0, int64_t y0, int64_t x1, int64_t y1,
                                      const std::vector<uint8_t>& layer_on, uint64_t* n_candidates) const {
  std::vector<uint64_t> res;
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  uint64_t cand = 0;
  const Header& H = *hdr_;
  for (uint32_t l = 0; l <= H.leaf_level; ++l) {
    if (level_begin_[l] == level_begin_[l + 1]) continue;
    int sh = int(H.log2s) - int(l);
    int64_t half = (int64_t(1) << sh) / 2;   // loose quadtree: cells reach half a cell further out
    int64_t ncell = int64_t(1) << l;
    int64_t cx0 = std::max<int64_t>(0, (x0 - half - H.x0) >> sh), cy0 = std::max<int64_t>(0, (y0 - half - H.y0) >> sh);
    int64_t cx1 = std::min<int64_t>(ncell - 1, (x1 + half - H.x0) >> sh), cy1 = std::min<int64_t>(ncell - 1, (y1 + half - H.y0) >> sh);
    if (cx1 < cx0 || cy1 < cy0) continue;
    ranges.clear();
    key_ranges(int(l), uint32_t(cx0), uint32_t(cy0), uint32_t(cx1), uint32_t(cy1), ranges);
    const uint64_t* kb = keys_ + level_begin_[l];
    const uint64_t* ke = keys_ + level_begin_[l + 1];
    const uint64_t* cur = kb;
    for (auto& r : ranges) {
      cur = std::lower_bound(cur, ke, make_key(int(l), r.first));
      const uint64_t kend = make_key(int(l), r.second);
      for (; cur < ke && *cur < kend; ++cur) {
        uint64_t i = uint64_t(cur - keys_);
        ++cand;
        if (!layer_on.empty() && !layer_on[layer_[i]]) continue;
        const int32_t* b = bbox_ + 4 * i;
        if (b[2] < x0 || b[0] > x1 || b[3] < y0 || b[1] > y1) continue;
        res.push_back(i);
      }
    }
  }
  if (n_candidates) *n_candidates = cand;
  return res;
}

int Database::pyramid_switch_zoom(int px) const { return int(hdr_->pyr_level) - int(std::lround(std::log2(px))); }

// ------------------------------------------------------------------ tile renderer
TileStats Database::render_tile(int z, int64_t tx, int64_t ty, const std::vector<uint8_t>& layer_on,
                                const std::vector<uint32_t>& colors, uint8_t* rgba, int px) const {
  auto t0 = Clock::now();
  TileStats ts;
  const Header& H = *hdr_;
  const int NL = int(H.n_layers);
  int px_log = int(std::lround(std::log2(px)));
  std::vector<float> cov(size_t(NL) * px * px, 0.f);
  std::vector<uint8_t> used(NL, 0);
  int64_t ntiles = int64_t(1) << std::min(z, 62);
  bool inside = z >= 0 && tx >= 0 && ty >= 0 && tx < ntiles && ty < ntiles;
  if (inside && z + px_log <= int(H.pyr_level)) {
    // level of detail: read the density pyramid, touch no polygons
    ts.mode = 1;
    int lv = z + px_log; uint64_t side = uint64_t(1) << lv;
    for (int li = 0; li < NL; ++li) {
      if (!layer_on.empty() && !layer_on[li]) continue;
      const uint16_t* g = pyr(li, lv);
      float* c = cov.data() + size_t(li) * px * px;
      bool any = false;
      for (int y = 0; y < px; ++y) {
        const uint16_t* row = g + (uint64_t(ty) * px + y) * side + uint64_t(tx) * px;
        for (int x = 0; x < px; ++x) { c[y * px + x] = row[x] * (1.f / 65535.f); any |= row[x] != 0; }
      }
      used[li] = any;
    }
  } else if (inside) {
    ts.mode = 2;
    double T = std::ldexp(1.0, int(H.log2s) - z);
    double wx0 = H.x0 + tx * T, wy0 = H.y0 + ty * T, s = px / T;
    int64_t qx0 = int64_t(std::floor(wx0)), qy0 = int64_t(std::floor(wy0));
    int64_t qx1 = int64_t(std::ceil(wx0 + T)), qy1 = int64_t(std::ceil(wy0 + T));
    std::vector<uint64_t> ids = query(qx0, qy0, qx1, qy1, layer_on, &ts.n_candidates);
    ts.n_drawn = ids.size();
    std::vector<double> xs, ys, cross;
    for (uint64_t i : ids) {
      uint64_t a = voff_[i], b = voff_[i + 1]; int m = int(b - a);
      xs.resize(m); ys.resize(m);
      for (int k = 0; k < m; ++k) { xs[k] = (vtx_[2 * (a + k)] - wx0) * s; ys[k] = (vtx_[2 * (a + k) + 1] - wy0) * s; }
      int li = layer_[i]; used[li] = 1;
      rasterize(xs.data(), ys.data(), m, px, px, cov.data() + size_t(li) * px * px, 1.f, cross);
    }
  }
  // composite (opaque background, layers in order, outline in polygon mode)
  const float bg[3] = {14, 26, 24};
  std::vector<float> acc(size_t(px) * px * 3);
  for (size_t q = 0; q < size_t(px) * px; ++q) { acc[3 * q] = bg[0]; acc[3 * q + 1] = bg[1]; acc[3 * q + 2] = bg[2]; }
  for (int li = 0; li < NL; ++li) {
    if (!used[li]) continue;
    uint32_t col = li < int(colors.size()) ? colors[li] : 0x7fd8be;
    float cr = float(col >> 16 & 255), cg = float(col >> 8 & 255), cb = float(col & 255);
    const float* c = cov.data() + size_t(li) * px * px;
    float fill_a = ts.mode == 1 ? 0.85f : 0.45f;
    for (int y = 0; y < px; ++y)
      for (int x = 0; x < px; ++x) {
        float v = std::min(1.f, c[y * px + x]);
        if (v <= 0.f) continue;
        float a = fill_a * (ts.mode == 1 ? std::sqrt(v) : v);  // sqrt: make sparse areas visible when zoomed out
        if (ts.mode == 2 && v >= 0.5f) {
          bool edge = (x > 0 && c[y * px + x - 1] < 0.5f) || (x < px - 1 && c[y * px + x + 1] < 0.5f) ||
                      (y > 0 && c[(y - 1) * px + x] < 0.5f) || (y < px - 1 && c[(y + 1) * px + x] < 0.5f);
          if (edge) {  // outline: lighter tint of the layer colour
            float* o = &acc[3 * (size_t(y) * px + x)];
            o[0] = cr + (255 - cr) * 0.45f; o[1] = cg + (255 - cg) * 0.45f; o[2] = cb + (255 - cb) * 0.45f;
            continue;
          }
        }
        float* o = &acc[3 * (size_t(y) * px + x)];
        o[0] += (cr - o[0]) * a; o[1] += (cg - o[1]) * a; o[2] += (cb - o[2]) * a;
      }
  }
  for (int y = 0; y < px; ++y) {  // flip: image row 0 is the top
    const float* src = &acc[3 * size_t(px - 1 - y) * px];
    uint8_t* dst = rgba + 4 * size_t(y) * px;
    for (int x = 0; x < px; ++x) {
      dst[4 * x] = uint8_t(src[3 * x] + 0.5f); dst[4 * x + 1] = uint8_t(src[3 * x + 1] + 0.5f);
      dst[4 * x + 2] = uint8_t(src[3 * x + 2] + 0.5f); dst[4 * x + 3] = 255;
    }
  }
  ts.ms = secs(t0) * 1000.0;
  return ts;
}

}  // namespace bbo
