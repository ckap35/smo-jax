// bbo_core: layout database for the BBO OPC engine.
// GDS reader + loose quadtree over Morton (quadkey) keys + density pyramid + tile renderer.
// Design: guide Part 2 (quadkey index) and Part 3 (C++ core, Python wrapper).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace bbo {

struct LayerId { int16_t layer, datatype; };

// On-disk header of a .bbo file (fixed 8 KiB, little endian, sections 64-byte aligned).
struct Header {
  char magic[8];          // "BBODB01"
  uint64_t n_poly, n_vert;
  int64_t x0, y0;         // world origin (db units)
  uint32_t log2s;         // world side = 2^log2s db units
  uint32_t leaf_level;    // deepest quadtree level used by the index
  uint32_t pyr_level;     // finest density-pyramid level (grid 2^pyr_level per side)
  uint32_t n_layers;
  double dbu_m;           // database unit in meters
  int64_t bbox[4];        // tight chip bbox
  uint64_t off_keys, off_bbox, off_voff, off_vtx, off_layer, off_pyr;
  uint64_t file_size;
  LayerId layers[1024];
};

struct BuildStats {
  double t_parse = 0, t_flatten = 0, t_index = 0, t_pyramid = 0, t_write = 0;
  uint64_t n_cells = 0, n_refs = 0;
};

struct TileStats { uint64_t n_candidates = 0, n_drawn = 0; int mode = 0; double ms = 0; };

class Database {
 public:
  ~Database();
  // Read a GDS file, flatten it, build the index and write it to `out_path`.
  static BuildStats build(const std::string& gds_path, const std::string& out_path);
  // Memory-map a .bbo file. Opening does not read the polygons.
  void open(const std::string& path);

  const Header& header() const { return *hdr_; }
  uint64_t n_poly() const { return hdr_->n_poly; }

  // Indices of every polygon whose bbox intersects the window, on layers in mask (bit i = layer i).
  std::vector<uint64_t> query(int64_t x0, int64_t y0, int64_t x1, int64_t y1,
                              const std::vector<uint8_t>& layer_on, uint64_t* n_candidates = nullptr) const;

  // Render map tile (z, tx, ty) of 256x256 px into RGBA. ty counts from the bottom of the world.
  TileStats render_tile(int z, int64_t tx, int64_t ty, const std::vector<uint8_t>& layer_on,
                        const std::vector<uint32_t>& colors, uint8_t* rgba, int px = 256) const;

  const int32_t* bbox(uint64_t i) const { return bbox_ + 4 * i; }
  uint64_t voff(uint64_t i) const { return voff_[i]; }
  const int32_t* vtx() const { return vtx_; }
  uint16_t layer(uint64_t i) const { return layer_[i]; }
  const uint64_t* keys() const { return keys_; }

  // Morton-key ranges at quadtree level l covering cells [cx0..cx1] x [cy0..cy1].
  static void key_ranges(int l, uint32_t cx0, uint32_t cy0, uint32_t cx1, uint32_t cy1,
                         std::vector<std::pair<uint64_t, uint64_t>>& out);
  int pyramid_switch_zoom(int px = 256) const;

 private:
  const uint16_t* pyr(int layer, int level) const;
  Header* hdr_ = nullptr;
  void* map_ = nullptr;
  size_t map_len_ = 0;
  const uint64_t* keys_ = nullptr;
  const int32_t* bbox_ = nullptr;
  const uint64_t* voff_ = nullptr;
  const int32_t* vtx_ = nullptr;
  const uint16_t* layer_ = nullptr;
  std::vector<uint64_t> level_begin_;  // first polygon of each level (keys sorted by level, then morton)
  std::vector<uint64_t> pyr_off_;      // per (layer, level) byte offset
};

inline uint64_t part1by1(uint64_t x) {
  x &= 0xffffffffull;
  x = (x | (x << 16)) & 0x0000FFFF0000FFFFull;
  x = (x | (x << 8)) & 0x00FF00FF00FF00FFull;
  x = (x | (x << 4)) & 0x0F0F0F0F0F0F0F0Full;
  x = (x | (x << 2)) & 0x3333333333333333ull;
  x = (x | (x << 1)) & 0x5555555555555555ull;
  return x;
}
// Quadkey digit = 2*ybit + xbit (guide, Figure 3).
inline uint64_t morton(uint32_t x, uint32_t y) { return part1by1(x) | (part1by1(y) << 1); }
constexpr int kLevelShift = 58;
inline uint64_t make_key(int level, uint64_t m) { return (uint64_t(level) << kLevelShift) | m; }

std::string quadkey_string(int level, uint32_t x, uint32_t y);

}  // namespace bbo
