// bbo_bench: build a .bbo from GDS (optional), check queries against a brute-force scan, time queries and tiles.
// usage: bbo_bench <file.gds|file.bbo> [out.bbo]
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "bbo_core.hpp"

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: bbo_bench <gds|bbo> [out.bbo]\n"); return 1; }
  std::string in = argv[1], bbo_path = in;
  if (in.size() > 4 && in.substr(in.size() - 4) == ".gds") {
    bbo_path = argc > 2 ? argv[2] : in.substr(0, in.size() - 4) + ".bbo";
    auto t = Clock::now();
    auto s = bbo::Database::build(in, bbo_path);
    std::printf("{\"build\":{\"total_s\":%.3f,\"parse_s\":%.3f,\"flatten_s\":%.3f,\"index_s\":%.3f,\"pyramid_s\":%.3f,\"write_s\":%.3f,\"cells\":%llu,\"refs\":%llu}}\n",
                ms(t) / 1000, s.t_parse, s.t_flatten, s.t_index, s.t_pyramid, s.t_write, (unsigned long long)s.n_cells, (unsigned long long)s.n_refs);
  }
  auto t = Clock::now();
  bbo::Database db; db.open(bbo_path);
  const auto& H = db.header();
  std::printf("{\"open_ms\":%.3f,\"n_poly\":%llu,\"n_vert\":%llu,\"log2s\":%u,\"leaf_level\":%u,\"pyr_level\":%u,\"layers\":%u,\"file_mb\":%.1f}\n",
              ms(t), (unsigned long long)H.n_poly, (unsigned long long)H.n_vert, H.log2s, H.leaf_level, H.pyr_level, H.n_layers, H.file_size / 1e6);

  std::mt19937_64 rng(7);
  int64_t W = H.bbox[2] - H.bbox[0], Hh = H.bbox[3] - H.bbox[1];
  // correctness: 30 random windows vs brute force
  int bad = 0;
  for (int k = 0; k < 30; ++k) {
    int64_t w = std::max<int64_t>(1, int64_t(W * std::pow(10.0, -1.0 - 3.0 * (rng() % 1000) / 1000.0)));
    int64_t x0 = H.bbox[0] + int64_t(rng() % uint64_t(std::max<int64_t>(1, W - w))), y0 = H.bbox[1] + int64_t(rng() % uint64_t(std::max<int64_t>(1, Hh - w)));
    auto got = db.query(x0, y0, x0 + w, y0 + w, {});
    uint64_t ref = 0;
    for (uint64_t i = 0; i < H.n_poly; ++i) { const int32_t* b = db.bbox(i); if (!(b[2] < x0 || b[0] > x0 + w || b[3] < y0 || b[1] > y0 + w)) ++ref; }
    if (ref != got.size()) ++bad;
  }
  std::printf("{\"check_windows\":30,\"mismatches\":%d}\n", bad);

  // query timing by window size
  for (double frac : {1e-4, 1e-3, 1e-2, 1e-1}) {
    int64_t w = std::max<int64_t>(1, int64_t(W * frac));
    const int N = frac < 1e-2 ? 2000 : 50;
    uint64_t found = 0, cand = 0; auto t1 = Clock::now();
    for (int k = 0; k < N; ++k) {
      int64_t x0 = H.bbox[0] + int64_t(rng() % uint64_t(std::max<int64_t>(1, W - w))), y0 = H.bbox[1] + int64_t(rng() % uint64_t(std::max<int64_t>(1, Hh - w)));
      uint64_t c = 0; found += db.query(x0, y0, x0 + w, y0 + w, {}, &c).size(); cand += c;
    }
    std::printf("{\"query_window_um\":%.2f,\"mean_ms\":%.4f,\"mean_polys\":%.1f,\"mean_candidates\":%.1f}\n",
                w * H.dbu_m * 1e6, ms(t1) / N, double(found) / N, double(cand) / N);
  }
  // tile timing per zoom (random tiles inside the chip)
  std::vector<uint8_t> rgba(256 * 256 * 4);
  std::vector<uint32_t> cols{0x7fd8be, 0xf28f6b, 0xf2c14e, 0x9d8df1};
  for (int z = 0; z <= int(H.log2s) - 6; ++z) {
    int64_t nt = int64_t(1) << z;
    double sx = double(W) / double(int64_t(1) << H.log2s), sy = double(Hh) / double(int64_t(1) << H.log2s);
    int N = 20; double tot = 0, mx = 0; uint64_t drawn = 0; int mode = 0;
    for (int k = 0; k < N; ++k) {
      int64_t tx = int64_t(rng() % uint64_t(std::max<int64_t>(1, int64_t(nt * sx)))), ty = int64_t(rng() % uint64_t(std::max<int64_t>(1, int64_t(nt * sy))));
      auto st = db.render_tile(z, tx, ty, {}, cols, rgba.data());
      tot += st.ms; mx = std::max(mx, st.ms); drawn += st.n_drawn; mode = st.mode;
    }
    std::printf("{\"tile_zoom\":%d,\"mode\":\"%s\",\"mean_ms\":%.2f,\"max_ms\":%.2f,\"mean_polys\":%.0f}\n", z,
                mode == 1 ? "pyramid" : "polygons", tot / N, mx, double(drawn) / N);
  }
  return 0;
}
