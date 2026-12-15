// Python bindings (nanobind). Module name: bbo._core
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/tuple.h>

#include <cstring>

#include "bbo_core.hpp"
#include "mesh.hpp"

#include <nanobind/stl/array.h>

namespace nb = nanobind;
using namespace nb::literals;

static std::vector<uint8_t> mask_from(const bbo::Database& db, nb::handle layers) {
  std::vector<uint8_t> on;
  if (layers.is_none()) return on;
  on.assign(db.header().n_layers, 0);
  for (nb::handle h : layers) { int i = nb::cast<int>(h); if (i >= 0 && i < int(on.size())) on[i] = 1; }
  return on;
}


namespace bm = bbo::mesh;

static bm::Params params_from(nb::dict d) {
  bm::Params p;
  for (auto [k, v] : d) {
    std::string key = nb::cast<std::string>(k);
    if (key == "halo") p.halo = nb::cast<int64_t>(v);
    else if (key == "fold_orient") p.fold_orient = nb::cast<bool>(v);
    else if (key == "q") p.q = nb::cast<int>(v);
    else if (key == "hmin") p.hmin = nb::cast<double>(v);
    else if (key == "hmax") p.hmax = nb::cast<double>(v);
    else if (key == "grade") p.grade = nb::cast<double>(v);
    else if (key == "own_dist") p.own_dist = nb::cast<double>(v);
    else if (key == "face_dist") p.face_dist = nb::cast<double>(v);
    else if (key == "snap_dist") p.snap_dist = nb::cast<double>(v);
    else if (key == "smooth_iters") p.smooth_iters = nb::cast<int>(v);
    else if (key == "territory") p.territory = nb::cast<bool>(v);
    else throw nb::value_error(("unknown mesh parameter: " + key).c_str());
  }
  return p;
}

template <class T> static nb::ndarray<nb::numpy, T> np_vec(const std::vector<T>& v) {
  T* buf = new T[v.size() ? v.size() : 1];
  std::copy(v.begin(), v.end(), buf);
  nb::capsule own(buf, [](void* q) noexcept { delete[] static_cast<T*>(q); });
  return nb::ndarray<nb::numpy, T>(buf, {v.size()}, own);
}
template <class T> static nb::ndarray<nb::numpy, T> np_mat(const std::vector<T>& v, size_t cols) {
  T* buf = new T[v.size() ? v.size() : 1];
  std::copy(v.begin(), v.end(), buf);
  nb::capsule own(buf, [](void* q) noexcept { delete[] static_cast<T*>(q); });
  return nb::ndarray<nb::numpy, T>(buf, {v.size() / cols, cols}, own);
}
static std::string hex128(const uint64_t h[2]) {
  char s[40]; std::snprintf(s, sizeof s, "%016llx%016llx", (unsigned long long)h[0], (unsigned long long)h[1]); return s;
}

static nb::dict context_dict(const bm::Context& c) {
  nb::dict d;
  d["hash"] = hex128(c.hash); d["orient"] = c.orient;
  d["anchor"] = nb::make_tuple(c.ax, c.ay); d["shift"] = nb::make_tuple(c.sx, c.sy);
  d["R"] = c.R; d["w"] = c.w; d["h"] = c.h;
  nb::list L;
  for (size_t i = 0; i < c.loops.size(); ++i) {
    std::vector<int64_t> xy;
    for (auto& v : c.loops[i]) { xy.push_back(v.x); xy.push_back(v.y); }
    L.append(nb::make_tuple(np_mat(xy, 2), bool(c.loop_target[i])));
  }
  d["loops"] = L;
  d["words"] = np_vec(c.words);
  return d;
}
static nb::dict mesh_dict(const bm::Context& c, const bm::Mesh& m) {
  nb::dict d = context_dict(c);
  std::vector<int64_t> xy; std::vector<int32_t> tr; std::vector<double> chip;
  for (auto& v : m.nodes) { xy.push_back(v.x); xy.push_back(v.y); }
  for (auto& t : m.tris) for (int k = 0; k < 3; ++k) tr.push_back(t[k]);
  for (auto& v : bm::nodes_to_chip(c, m)) { chip.push_back(v[0]); chip.push_back(v[1]); }
  d["q"] = m.q;
  d["nodes"] = np_mat(xy, 2); d["tris"] = np_mat(tr, 3);
  d["tri_material"] = np_vec(m.tri_material); d["node_kind"] = np_vec(m.node_kind); d["owned"] = np_vec(m.owned);
  d["nodes_chip"] = np_mat(chip, 2);
  d["fingerprint"] = hex128(m.fingerprint);
  d["min_angle_deg"] = m.min_angle_deg; d["front_steps"] = m.n_front_steps;
  d["check"] = bm::check_mesh(c, m);
  d["n_ties"] = m.n_ties;
  nb::list dom;
  for (auto& L : m.domain) { std::vector<int64_t> xy; for (auto& v : L) { xy.push_back(v.x); xy.push_back(v.y); } dom.append(np_mat(xy, 2)); }
  d["domain"] = dom;
  return d;
}
static std::vector<bm::Ring> rings_from(nb::list polys) {
  std::vector<bm::Ring> out;
  for (nb::handle h : polys) {
    bm::Ring r;
    for (nb::handle pt : h) {
      nb::sequence s = nb::borrow<nb::sequence>(pt);
      r.push_back({nb::cast<int32_t>(s[0]), nb::cast<int32_t>(s[1])});
    }
    out.push_back(std::move(r));
  }
  return out;
}

NB_MODULE(_core, m) {
  m.doc() = "BBO layout database core (C++)";

  nb::class_<bbo::Database>(m, "Database")
      .def(nb::init<>())
      .def_static("build", [](const std::string& gds, const std::string& out) {
          bbo::BuildStats s;
          { nb::gil_scoped_release r; s = bbo::Database::build(gds, out); }
          nb::dict d;
          d["t_parse"] = s.t_parse; d["t_flatten"] = s.t_flatten; d["t_index"] = s.t_index;
          d["t_pyramid"] = s.t_pyramid; d["t_write"] = s.t_write; d["n_cells"] = s.n_cells; d["n_refs"] = s.n_refs;
          return d;
        }, "gds_path"_a, "out_path"_a)
      .def("open", &bbo::Database::open)
      .def("info", [](const bbo::Database& db) {
          const auto& H = db.header();
          nb::dict d;
          d["n_poly"] = H.n_poly; d["n_vert"] = H.n_vert; d["x0"] = H.x0; d["y0"] = H.y0;
          d["log2s"] = H.log2s; d["leaf_level"] = H.leaf_level; d["pyr_level"] = H.pyr_level;
          d["dbu_m"] = H.dbu_m; d["file_size"] = H.file_size;
          d["bbox"] = nb::make_tuple(H.bbox[0], H.bbox[1], H.bbox[2], H.bbox[3]);
          nb::list L;
          for (uint32_t i = 0; i < H.n_layers; ++i) L.append(nb::make_tuple(H.layers[i].layer, H.layers[i].datatype));
          d["layers"] = L;
          d["pyramid_switch_zoom"] = db.pyramid_switch_zoom();
          return d;
        })
      // Every polygon whose bbox meets the window. Returns (index, offsets, xy, layer) as NumPy arrays.
      .def("query", [](const bbo::Database& db, int64_t x0, int64_t y0, int64_t x1, int64_t y1, nb::object layers, size_t limit) {
          std::vector<uint8_t> on = mask_from(db, layers);
          std::vector<uint64_t> ids; uint64_t cand = 0;
          { nb::gil_scoped_release r; ids = db.query(x0, y0, x1, y1, on, &cand); }
          size_t total = ids.size();
          if (limit && ids.size() > limit) ids.resize(limit);
          size_t n = ids.size(), nv = 0;
          for (uint64_t i : ids) nv += db.voff(i + 1) - db.voff(i);
          auto* idx = new uint64_t[n]; auto* off = new uint64_t[n + 1]; auto* xy = new int32_t[2 * nv]; auto* lay = new uint16_t[n];
          off[0] = 0;
          for (size_t k = 0; k < n; ++k) {
            uint64_t i = ids[k], a = db.voff(i), b = db.voff(i + 1);
            idx[k] = i; lay[k] = db.layer(i);
            std::memcpy(xy + 2 * off[k], db.vtx() + 2 * a, (b - a) * 8);
            off[k + 1] = off[k] + (b - a);
          }
          auto own = [](auto* p) { return nb::capsule(p, [](void* q) noexcept { delete[] static_cast<decltype(p)>(q); }); };
          return nb::make_tuple(
              nb::ndarray<nb::numpy, uint64_t>(idx, {n}, own(idx)),
              nb::ndarray<nb::numpy, uint64_t>(off, {n + 1}, own(off)),
              nb::ndarray<nb::numpy, int32_t>(xy, {nv, 2}, own(xy)),
              nb::ndarray<nb::numpy, uint16_t>(lay, {n}, own(lay)), total, cand);
        }, "x0"_a, "y0"_a, "x1"_a, "y1"_a, "layers"_a = nb::none(), "limit"_a = 0)
      .def("render_tile", [](const bbo::Database& db, int z, int64_t tx, int64_t ty, nb::object layers,
                             std::vector<uint32_t> colors, int px) {
          std::vector<uint8_t> on = mask_from(db, layers);
          std::string buf(size_t(px) * px * 4, '\0');
          bbo::TileStats ts;
          { nb::gil_scoped_release r; ts = db.render_tile(z, tx, ty, on, colors, reinterpret_cast<uint8_t*>(buf.data()), px); }
          nb::dict st; st["mode"] = ts.mode; st["drawn"] = ts.n_drawn; st["candidates"] = ts.n_candidates; st["ms"] = ts.ms;
          return nb::make_tuple(nb::bytes(buf.data(), buf.size()), st);
        }, "z"_a, "tx"_a, "ty"_a, "layers"_a = nb::none(), "colors"_a = std::vector<uint32_t>(), "px"_a = 256);

  m.def("morton", &bbo::morton);
  m.def("quadkey", &bbo::quadkey_string, "level"_a, "x"_a, "y"_a);
  // ---- meshing (guide Part 17: same hash, same mesh)
  m.def("context_polys", [](nb::list polys, size_t target, nb::dict params) {
      auto P = rings_from(polys); auto p = params_from(params);
      return context_dict(bm::make_context(P, target, p));
    }, "polys"_a, "target"_a, "params"_a = nb::dict());
  m.def("cells_polys", [](nb::list polys, size_t target, nb::dict params) {
      auto P = rings_from(polys); auto p = params_from(params);
      p.territory = true;
      auto c = bm::make_context(P, target, p);
      auto C = bm::target_cells(c, p);
      nb::list out;   // (label, material, loops) in the standard frame, mesh units; plus the frame placement
      for (auto& cl : C) {
        nb::list ll;
        for (auto& L : cl.loops) { std::vector<int64_t> xy; for (auto& v : L) { xy.push_back(v.x); xy.push_back(v.y); } ll.append(np_mat(xy, 2)); }
        out.append(nb::make_tuple(cl.label, int(cl.material), ll));
      }
      return nb::make_tuple(out, nb::make_tuple(c.ax, c.ay), nb::make_tuple(c.sx, c.sy));
    }, "polys"_a, "target"_a, "params"_a = nb::dict());
  m.def("mesh_polys", [](nb::list polys, size_t target, nb::dict params) {
      auto P = rings_from(polys); auto p = params_from(params);
      bm::Context c; bm::Mesh me;
      { nb::gil_scoped_release r; c = bm::make_context(P, target, p); me = bm::make_mesh(c, p); }
      return mesh_dict(c, me);
    }, "polys"_a, "target"_a, "params"_a = nb::dict());
  m.def("mesh_target", [](const bbo::Database& db, uint64_t target, nb::dict params) {
      auto p = params_from(params);
      bm::Context c; bm::Mesh me;
      { nb::gil_scoped_release r; size_t tp = 0; auto P = bm::window_polys(db, target, p, &tp);
        c = bm::make_context(P, tp, p); me = bm::make_mesh(c, p); }
      return mesh_dict(c, me);
    }, "db"_a, "target"_a, "params"_a = nb::dict());
  m.def("context_target", [](const bbo::Database& db, uint64_t target, nb::dict params) {
      auto p = params_from(params);
      bm::Context c;
      { nb::gil_scoped_release r; size_t tp = 0; auto P = bm::window_polys(db, target, p, &tp); c = bm::make_context(P, tp, p); }
      nb::dict d;
      d["hash"] = hex128(c.hash); d["orient"] = c.orient;
      d["anchor"] = nb::make_tuple(c.ax, c.ay); d["shift"] = nb::make_tuple(c.sx, c.sy);
      d["w"] = c.w; d["h"] = c.h; d["R"] = c.R;
      return d;
    }, "db"_a, "target"_a, "params"_a = nb::dict());
  m.def("territories_target", [](const bbo::Database& db, uint64_t target, nb::dict params) {
      auto p = params_from(params);
      p.territory = true;
      bm::Context c;
      std::vector<std::vector<std::vector<bm::Pt>>> T;
      { nb::gil_scoped_release r; size_t tp = 0; auto P = bm::window_polys(db, target, p, &tp); c = bm::make_context(P, tp, p); T = bm::territories(c, p, nullptr); }
      nb::list tl;   // target's territory first, then its neighbours'; loops in the standard frame, mesh units
      for (auto& terr : T) {
        nb::list ll;
        for (auto& L : terr) { std::vector<int64_t> xy; for (auto& v : L) { xy.push_back(v.x); xy.push_back(v.y); } ll.append(np_mat(xy, 2)); }
        tl.append(ll);
      }
      return tl;
    }, "db"_a, "target"_a, "params"_a = nb::dict());
  m.def("cells_target", [](const bbo::Database& db, uint64_t target, nb::dict params) {
      auto p = params_from(params);
      p.territory = true;
      std::vector<bm::Cell> C;
      { nb::gil_scoped_release r; size_t tp = 0; auto P = bm::window_polys(db, target, p, &tp); auto c = bm::make_context(P, tp, p); C = bm::target_cells(c, p); }
      nb::list out;   // (label, material, loops) in the standard frame, mesh units
      for (auto& cl : C) {
        nb::list ll;
        for (auto& L : cl.loops) { std::vector<int64_t> xy; for (auto& v : L) { xy.push_back(v.x); xy.push_back(v.y); } ll.append(np_mat(xy, 2)); }
        out.append(nb::make_tuple(cl.label, int(cl.material), ll));
      }
      return out;
    }, "db"_a, "target"_a, "params"_a = nb::dict());
  m.def("mesh_layout", [](const bbo::Database& db, int layer, nb::dict params, int threads, bool reuse, uint64_t seed, int64_t max_targets) {
      auto p = params_from(params);
      bm::LayoutResult R;
      { nb::gil_scoped_release r; R = bm::mesh_layout(db, layer, p, threads, reuse, seed, max_targets); }
      nb::dict d;
      d["target"] = np_vec(R.target); d["h0"] = np_vec(R.h0); d["h1"] = np_vec(R.h1);
      d["cls"] = np_vec(R.cls); d["rep"] = np_vec(R.rep); d["orient"] = np_vec(R.orient);
      d["ax"] = np_vec(R.ax); d["ay"] = np_vec(R.ay); d["sx"] = np_vec(R.sx); d["sy"] = np_vec(R.sy);
      d["f0"] = np_vec(R.f0); d["f1"] = np_vec(R.f1); d["n_nodes"] = np_vec(R.n_nodes); d["n_tris"] = np_vec(R.n_tris);
      d["meshed"] = np_vec(R.meshed); d["n_classes"] = R.n_classes;
      d["t_context"] = R.t_context; d["t_mesh"] = R.t_mesh; d["error"] = R.first_error;
      return d;
    }, "db"_a, "layer"_a, "params"_a = nb::dict(), "threads"_a = 1, "reuse"_a = true, "seed"_a = 0, "max_targets"_a = -1);
}
