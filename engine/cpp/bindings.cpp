// Python bindings (nanobind). Module name: bbo._core
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/tuple.h>

#include <cstring>

#include "bbo_core.hpp"

namespace nb = nanobind;
using namespace nb::literals;

static std::vector<uint8_t> mask_from(const bbo::Database& db, nb::handle layers) {
  std::vector<uint8_t> on;
  if (layers.is_none()) return on;
  on.assign(db.header().n_layers, 0);
  for (nb::handle h : layers) { int i = nb::cast<int>(h); if (i >= 0 && i < int(on.size())) on[i] = 1; }
  return on;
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
}
