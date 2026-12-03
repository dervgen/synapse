/// @file inspector_mesh_io.cc
/// @brief Mesh (OBJ/GLB), FGPP EXR AOV, and PPM screenshot I/O backed by @aether//fs & @aether//io.

#include "inspector_mesh_io.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <aether/fs/file_stream.h>
#include <aether/fs/file_utils.h>
#include <aether/io/exr_io.h>
#include <aether/json.h>

namespace synapse::inspector {

namespace {

constexpr size_t kMaxObjSize = 128u * 1024u * 1024u;  // 128 MiB
constexpr size_t kMaxGlbSize = 256u * 1024u * 1024u;  // 256 MiB
constexpr size_t kMaxMeshVertices = 16u * 1024u * 1024u;
constexpr size_t kMaxMeshIndices = 48u * 1024u * 1024u;

}  // namespace

void normalize_mesh_to_unit_cube(std::vector<float>& vertices) noexcept {
  if (vertices.size() < 3u) return;

  float min_b[3] = {1e9f, 1e9f, 1e9f};
  float max_b[3] = {-1e9f, -1e9f, -1e9f};
  for (size_t i = 0; i + 2 < vertices.size(); i += 3u) {
    for (size_t c = 0; c < 3u; ++c) {
      min_b[c] = std::min(min_b[c], vertices[i + c]);
      max_b[c] = std::max(max_b[c], vertices[i + c]);
    }
  }
  const float center[3] = {
      (min_b[0] + max_b[0]) * 0.5f,
      (min_b[1] + max_b[1]) * 0.5f,
      (min_b[2] + max_b[2]) * 0.5f,
  };
  const float max_dim = std::max({max_b[0] - min_b[0], max_b[1] - min_b[1], max_b[2] - min_b[2]});
  const float scale = max_dim > 1e-6f ? (2.0f / max_dim) : 1.0f;

  for (size_t i = 0; i + 2 < vertices.size(); i += 3u) {
    vertices[i + 0u] = (vertices[i + 0u] - center[0]) * scale;
    vertices[i + 1u] = (vertices[i + 1u] - center[1]) * scale;
    vertices[i + 2u] = (vertices[i + 2u] - center[2]) * scale;
  }
}

void compute_face_normals(InspectorMesh& mesh) {
  mesh.face_normals.clear();
  const size_t vertex_count = mesh.vertices.size();
  mesh.face_normals.reserve(mesh.faces.size());

  for (size_t f = 0; f + 2 < mesh.faces.size(); f += 3u) {
    const uint32_t i0 = mesh.faces[f + 0u];
    const uint32_t i1 = mesh.faces[f + 1u];
    const uint32_t i2 = mesh.faces[f + 2u];
    if (static_cast<size_t>(i0) * 3u + 2u >= vertex_count ||
        static_cast<size_t>(i1) * 3u + 2u >= vertex_count ||
        static_cast<size_t>(i2) * 3u + 2u >= vertex_count) {
      mesh.face_normals.push_back(0.0f);
      mesh.face_normals.push_back(1.0f);
      mesh.face_normals.push_back(0.0f);
      continue;
    }
    const float v0x = mesh.vertices[static_cast<size_t>(i0) * 3u + 0u];
    const float v0y = mesh.vertices[static_cast<size_t>(i0) * 3u + 1u];
    const float v0z = mesh.vertices[static_cast<size_t>(i0) * 3u + 2u];
    const float e1x = mesh.vertices[static_cast<size_t>(i1) * 3u + 0u] - v0x;
    const float e1y = mesh.vertices[static_cast<size_t>(i1) * 3u + 1u] - v0y;
    const float e1z = mesh.vertices[static_cast<size_t>(i1) * 3u + 2u] - v0z;
    const float e2x = mesh.vertices[static_cast<size_t>(i2) * 3u + 0u] - v0x;
    const float e2y = mesh.vertices[static_cast<size_t>(i2) * 3u + 1u] - v0y;
    const float e2z = mesh.vertices[static_cast<size_t>(i2) * 3u + 2u] - v0z;
    float nx = e1y * e2z - e1z * e2y;
    float ny = e1z * e2x - e1x * e2z;
    float nz = e1x * e2y - e1y * e2x;
    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1e-6f) {
      nx /= len;
      ny /= len;
      nz /= len;
    }
    mesh.face_normals.push_back(nx);
    mesh.face_normals.push_back(ny);
    mesh.face_normals.push_back(nz);
  }
}

void build_default_cube_mesh(InspectorMesh& out_mesh) {
  out_mesh.vertices = {
      -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f,
      -1.0f, -1.0f, 1.0f,  1.0f, -1.0f, 1.0f,  1.0f, 1.0f, 1.0f,  -1.0f, 1.0f, 1.0f,
  };
  out_mesh.faces = {
      0, 2, 1, 0, 3, 2,  // Front (-Z)
      4, 5, 6, 4, 6, 7,  // Back (+Z)
      0, 1, 5, 0, 5, 4,  // Bottom (-Y)
      3, 6, 2, 3, 7, 6,  // Top (+Y)
      0, 4, 7, 0, 7, 3,  // Left (-X)
      1, 2, 6, 1, 6, 5,  // Right (+X)
  };
  out_mesh.uvs.clear();
  out_mesh.albedo_colors.clear();
  compute_face_normals(out_mesh);
}

bool load_obj_mesh_from_file(std::string_view obj_path, InspectorMesh& out_mesh) {
  auto size_res = aether::fs::get_file_size(obj_path);
  if (size_res.is_error()) return false;
  if (size_res.value() > kMaxObjSize) {
    std::cerr << "[inspector] OBJ file rejected (size=" << size_res.value()
              << ", limit=" << kMaxObjSize << "): " << obj_path << "\n";
    return false;
  }

  auto text_res = aether::fs::read_all_text(obj_path);
  if (text_res.is_error()) return false;

  std::vector<float> loaded_verts;
  std::vector<uint32_t> loaded_faces;
  std::istringstream stream(text_res.value());
  std::string line;

  while (std::getline(stream, line)) {
    if (line.size() < 2u) continue;
    if (line[0] == 'v' && line[1] == ' ') {
      std::istringstream iss(line.substr(2));
      float x = 0.0f, y = 0.0f, z = 0.0f;
      if (iss >> x >> y >> z) {
        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
          loaded_verts.push_back(x);
          loaded_verts.push_back(y);
          loaded_verts.push_back(z);
        } else {
          // Preserve OBJ vertex index order when encountering non-finite coordinates.
          loaded_verts.push_back(0.0f);
          loaded_verts.push_back(0.0f);
          loaded_verts.push_back(0.0f);
        }
      }
    } else if (line[0] == 'f' && line[1] == ' ') {
      std::istringstream iss(line.substr(2));
      std::vector<uint32_t> face_indices;
      std::string token;
      const auto vert_count = static_cast<int64_t>(loaded_verts.size() / 3u);

      while (iss >> token) {
        char* end_ptr = nullptr;
        const int64_t idx = std::strtoll(token.c_str(), &end_ptr, 10);
        if (idx == 0) continue;

        uint32_t resolved = 0;
        if (idx > 0) {
          resolved = static_cast<uint32_t>(idx - 1);
        } else {
          const int64_t abs_idx = vert_count + idx;
          if (abs_idx < 0) continue;
          resolved = static_cast<uint32_t>(abs_idx);
        }
        if (resolved >= static_cast<uint32_t>(vert_count)) continue;
        face_indices.push_back(resolved);
      }

      if (face_indices.size() >= 3u) {
        for (size_t i = 1u; i + 1u < face_indices.size(); ++i) {
          loaded_faces.push_back(face_indices[0]);
          loaded_faces.push_back(face_indices[i]);
          loaded_faces.push_back(face_indices[i + 1u]);
        }
      }
    }
  }

  if (loaded_verts.empty() || loaded_faces.empty()) return false;

  normalize_mesh_to_unit_cube(loaded_verts);
  out_mesh.vertices = std::move(loaded_verts);
  out_mesh.faces = std::move(loaded_faces);
  compute_face_normals(out_mesh);
  return true;
}

bool load_glb_mesh_from_file(std::string_view glb_path, InspectorMesh& out_mesh) {
  auto size_res = aether::fs::get_file_size(glb_path);
  if (size_res.is_error()) return false;
  const aether::u64 file_size = size_res.value();
  if (file_size < 12u) return false;
  if (file_size > kMaxGlbSize) {
    std::cerr << "[inspector] GLB file exceeds 256 MiB limit: " << glb_path << "\n";
    return false;
  }

  auto bytes_res = aether::fs::read_all_bytes(glb_path);
  if (bytes_res.is_error()) return false;
  const std::vector<aether::u8>& buffer = bytes_res.value();
  if (buffer.size() < 12u) return false;

  const uint8_t* ptr = buffer.data();
  uint32_t magic = 0, version = 0, length = 0;
  std::memcpy(&magic, ptr, 4);
  std::memcpy(&version, ptr + 4, 4);
  std::memcpy(&length, ptr + 8, 4);

  if (magic != 0x46546C67u || version != 2u || length > static_cast<uint32_t>(buffer.size())) {
    return false;
  }

  std::string_view json_chunk;
  std::span<const uint8_t> bin_chunk;

  size_t pos = 12u;
  while (pos + 8u <= buffer.size()) {
    uint32_t chunk_length = 0;
    uint32_t chunk_type = 0;
    std::memcpy(&chunk_length, ptr + pos, 4);
    std::memcpy(&chunk_type, ptr + pos + 4, 4);
    pos += 8u;

    if (pos + chunk_length > buffer.size()) break;

    if (chunk_type == 0x4E4F534Au && json_chunk.empty()) {
      json_chunk = std::string_view(reinterpret_cast<const char*>(ptr + pos), chunk_length);
    } else if (chunk_type == 0x004E4942u && bin_chunk.empty()) {
      bin_chunk = std::span<const uint8_t>(ptr + pos, chunk_length);
    }

    pos += (chunk_length + 3u) & ~3u;
  }

  if (json_chunk.empty()) return false;

  auto doc_res = aether::json::JsonDocument::parse(json_chunk);
  if (doc_res.is_error()) return false;
  const auto& root = doc_res.value().root();
  if (!root.is_object()) return false;

  const auto accessors = root["accessors"];
  const auto buffer_views = root["bufferViews"];
  const auto meshes = root["meshes"];

  if (!accessors.is_array() || !buffer_views.is_array() || !meshes.is_array() ||
      meshes.size() == 0u) {
    return false;
  }

  std::vector<float> loaded_verts;
  std::vector<uint32_t> loaded_faces;

  for (size_t m = 0; m < meshes.size(); ++m) {
    const auto mesh = meshes[m];
    if (!mesh.is_object()) continue;
    const auto prims = mesh["primitives"];
    if (!prims.is_array()) continue;

    for (size_t p = 0; p < prims.size(); ++p) {
      const auto prim = prims[p];
      if (!prim.is_object()) continue;

      if (prim["mode"].get_int_or(4) != 4) continue;

      const auto attrs = prim["attributes"];
      if (!attrs.is_object() || !attrs.has_key("POSITION")) continue;

      const int64_t raw_pos_acc_idx = attrs["POSITION"].get_int_or(-1);
      if (raw_pos_acc_idx < 0) continue;
      const uint32_t pos_acc_idx = static_cast<uint32_t>(raw_pos_acc_idx);
      if (pos_acc_idx >= accessors.size()) continue;

      const auto pos_acc = accessors[pos_acc_idx];
      if (!pos_acc.is_object() || pos_acc["type"].get_string_or("") != "VEC3") continue;

      const int64_t raw_pos_count = pos_acc["count"].get_int_or(0);
      const int64_t raw_pos_comp_type = pos_acc["componentType"].get_int_or(0);
      const int64_t raw_pos_view_idx = pos_acc["bufferView"].get_int_or(-1);
      const int64_t raw_pos_acc_offset = pos_acc["byteOffset"].get_int_or(0);

      if (raw_pos_count <= 0 || raw_pos_comp_type < 0 || raw_pos_view_idx < 0 ||
          raw_pos_acc_offset < 0) {
        continue;
      }

      const size_t current_verts = loaded_verts.size() / 3u;
      if (static_cast<uint64_t>(raw_pos_count) > kMaxMeshVertices ||
          static_cast<uint64_t>(raw_pos_count) > (kMaxMeshVertices - current_verts)) {
        std::cerr << "[inspector] GLB vertex count exceeds 16M limit: " << raw_pos_count << "\n";
        continue;
      }

      const uint32_t pos_count = static_cast<uint32_t>(raw_pos_count);
      const uint32_t pos_comp_type = static_cast<uint32_t>(raw_pos_comp_type);
      const uint32_t pos_view_idx = static_cast<uint32_t>(raw_pos_view_idx);
      const size_t pos_acc_offset = static_cast<size_t>(raw_pos_acc_offset);

      if (pos_comp_type != 5126u || pos_view_idx >= buffer_views.size()) continue;

      const auto pos_view = buffer_views[pos_view_idx];
      if (!pos_view.is_object()) continue;

      const int64_t raw_pos_view_offset = pos_view["byteOffset"].get_int_or(0);
      const int64_t raw_pos_view_byte_length = pos_view["byteLength"].get_int_or(0);
      if (raw_pos_view_offset < 0 || raw_pos_view_byte_length <= 0) continue;

      const size_t pos_view_offset = static_cast<size_t>(raw_pos_view_offset);
      const size_t pos_view_byte_length = static_cast<size_t>(raw_pos_view_byte_length);

      if (pos_view_offset > bin_chunk.size() ||
          pos_view_byte_length > bin_chunk.size() - pos_view_offset) {
        continue;
      }
      if (pos_acc_offset > pos_view_byte_length) continue;
      const size_t pos_byte_offset = pos_view_offset + pos_acc_offset;

      const int64_t raw_byte_stride = pos_view["byteStride"].get_int_or(0);
      if (raw_byte_stride < 0) continue;
      const size_t byte_stride =
          (raw_byte_stride > 0) ? static_cast<size_t>(raw_byte_stride) : (3u * sizeof(float));
      if (byte_stride < 3u * sizeof(float)) continue;

      const size_t last_stride_bytes =
          (pos_count > 1u) ? (static_cast<size_t>(pos_count - 1u) * byte_stride) : 0u;
      if (last_stride_bytes > pos_view_byte_length - pos_acc_offset ||
          (3u * sizeof(float)) > (pos_view_byte_length - pos_acc_offset - last_stride_bytes)) {
        continue;
      }

      const uint32_t base_vertex = static_cast<uint32_t>(loaded_verts.size() / 3u);
      bool verts_ok = true;
      for (size_t vi = 0; vi < pos_count; ++vi) {
        if (byte_stride != 0u && vi > (bin_chunk.size() / byte_stride)) {
          verts_ok = false;
          break;
        }
        const size_t stride_offset = vi * byte_stride;
        if (stride_offset > bin_chunk.size() ||
            pos_byte_offset > bin_chunk.size() - stride_offset) {
          verts_ok = false;
          break;
        }
        const size_t src_offset = pos_byte_offset + stride_offset;
        if (src_offset + 3u * sizeof(float) > bin_chunk.size()) {
          verts_ok = false;
          break;
        }
        float vx = 0.0f, vy = 0.0f, vz = 0.0f;
        std::memcpy(&vx, bin_chunk.data() + src_offset + 0u, sizeof(float));
        std::memcpy(&vy, bin_chunk.data() + src_offset + sizeof(float), sizeof(float));
        std::memcpy(&vz, bin_chunk.data() + src_offset + 2u * sizeof(float), sizeof(float));
        if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) {
          verts_ok = false;
          break;
        }
        loaded_verts.push_back(vx);
        loaded_verts.push_back(vy);
        loaded_verts.push_back(vz);
      }
      if (!verts_ok) {
        loaded_verts.resize(static_cast<size_t>(base_vertex) * 3u);
        continue;
      }

      if (prim.has_key("indices")) {
        const int64_t raw_idx_acc_idx = prim["indices"].get_int_or(-1);
        if (raw_idx_acc_idx < 0) continue;
        const uint32_t idx_acc_idx = static_cast<uint32_t>(raw_idx_acc_idx);
        if (idx_acc_idx >= accessors.size()) continue;
        const auto idx_acc = accessors[idx_acc_idx];

        const int64_t raw_idx_count = idx_acc["count"].get_int_or(0);
        const int64_t raw_idx_comp_type = idx_acc["componentType"].get_int_or(0);
        const int64_t raw_idx_view_idx = idx_acc["bufferView"].get_int_or(-1);
        const int64_t raw_idx_acc_offset = idx_acc["byteOffset"].get_int_or(0);

        if (raw_idx_count <= 0 || raw_idx_comp_type < 0 || raw_idx_view_idx < 0 ||
            raw_idx_acc_offset < 0) {
          continue;
        }

        if (static_cast<uint64_t>(raw_idx_count) > kMaxMeshIndices ||
            static_cast<uint64_t>(raw_idx_count) > (kMaxMeshIndices - loaded_faces.size())) {
          std::cerr << "[inspector] GLB index count exceeds 48M limit: " << raw_idx_count << "\n";
          continue;
        }

        const uint32_t idx_count = static_cast<uint32_t>(raw_idx_count);
        const uint32_t idx_comp_type = static_cast<uint32_t>(raw_idx_comp_type);
        const uint32_t idx_view_idx = static_cast<uint32_t>(raw_idx_view_idx);
        const size_t idx_acc_offset = static_cast<size_t>(raw_idx_acc_offset);
        if (idx_view_idx >= buffer_views.size()) continue;

        const auto idx_view = buffer_views[idx_view_idx];
        const int64_t raw_idx_view_offset = idx_view["byteOffset"].get_int_or(0);
        const int64_t raw_idx_view_byte_length = idx_view["byteLength"].get_int_or(0);
        if (raw_idx_view_offset < 0 || raw_idx_view_byte_length <= 0) continue;
        const size_t idx_view_offset = static_cast<size_t>(raw_idx_view_offset);
        const size_t idx_view_byte_length = static_cast<size_t>(raw_idx_view_byte_length);

        if (idx_view_offset > bin_chunk.size() ||
            idx_view_byte_length > bin_chunk.size() - idx_view_offset) {
          continue;
        }
        if (idx_acc_offset > idx_view_byte_length) continue;
        const size_t idx_byte_offset = idx_view_offset + idx_acc_offset;
        const size_t idx_view_remaining = idx_view_byte_length - idx_acc_offset;

        if (idx_comp_type == 5121u) {
          const size_t total_idx_bytes = static_cast<size_t>(idx_count);
          if (total_idx_bytes > idx_view_remaining) continue;
          const uint8_t* idx_data = bin_chunk.data() + idx_byte_offset;
          for (size_t i = 0; i + 2u < idx_count; i += 3u) {
            if (idx_data[i] < pos_count && idx_data[i + 1u] < pos_count &&
                idx_data[i + 2u] < pos_count) {
              loaded_faces.push_back(base_vertex + idx_data[i]);
              loaded_faces.push_back(base_vertex + idx_data[i + 1u]);
              loaded_faces.push_back(base_vertex + idx_data[i + 2u]);
            }
          }
        } else if (idx_comp_type == 5123u) {
          const size_t total_idx_bytes = static_cast<size_t>(idx_count) * sizeof(uint16_t);
          if (total_idx_bytes > idx_view_remaining) continue;
          for (size_t i = 0; i + 2u < idx_count; i += 3u) {
            uint16_t idx0 = 0, idx1 = 0, idx2 = 0;
            std::memcpy(&idx0, bin_chunk.data() + idx_byte_offset + i * 2u, sizeof(uint16_t));
            std::memcpy(&idx1, bin_chunk.data() + idx_byte_offset + (i + 1u) * 2u,
                        sizeof(uint16_t));
            std::memcpy(&idx2, bin_chunk.data() + idx_byte_offset + (i + 2u) * 2u,
                        sizeof(uint16_t));
            if (idx0 < pos_count && idx1 < pos_count && idx2 < pos_count) {
              loaded_faces.push_back(base_vertex + idx0);
              loaded_faces.push_back(base_vertex + idx1);
              loaded_faces.push_back(base_vertex + idx2);
            }
          }
        } else if (idx_comp_type == 5125u) {
          const size_t total_idx_bytes = static_cast<size_t>(idx_count) * sizeof(uint32_t);
          if (total_idx_bytes > idx_view_remaining) continue;
          for (size_t i = 0; i + 2u < idx_count; i += 3u) {
            uint32_t idx0 = 0, idx1 = 0, idx2 = 0;
            std::memcpy(&idx0, bin_chunk.data() + idx_byte_offset + i * 4u, sizeof(uint32_t));
            std::memcpy(&idx1, bin_chunk.data() + idx_byte_offset + (i + 1u) * 4u,
                        sizeof(uint32_t));
            std::memcpy(&idx2, bin_chunk.data() + idx_byte_offset + (i + 2u) * 4u,
                        sizeof(uint32_t));
            if (idx0 < pos_count && idx1 < pos_count && idx2 < pos_count) {
              loaded_faces.push_back(base_vertex + idx0);
              loaded_faces.push_back(base_vertex + idx1);
              loaded_faces.push_back(base_vertex + idx2);
            }
          }
        }
      } else {
        for (uint32_t i = 0; i + 2u < pos_count; i += 3u) {
          loaded_faces.push_back(base_vertex + i);
          loaded_faces.push_back(base_vertex + i + 1u);
          loaded_faces.push_back(base_vertex + i + 2u);
        }
      }
    }
  }

  if (loaded_verts.empty() || loaded_faces.empty()) return false;

  normalize_mesh_to_unit_cube(loaded_verts);
  out_mesh.vertices = std::move(loaded_verts);
  out_mesh.faces = std::move(loaded_faces);
  compute_face_normals(out_mesh);
  return true;
}

bool load_exr_aov_from_file(std::string_view path, FgppAovData& out_aov,
                            std::vector<float>& out_legacy_rgba, uint32_t& out_width,
                            uint32_t& out_height) {
  auto result = aether::io::ExrIO::load_exr(std::string(path));
  if (result.is_error()) {
    std::cerr << "[inspector] EXR load error: " << result.error() << "\n";
    return false;
  }

  const auto& img = result.value();
  if (img.width == 0u || img.height == 0u) return false;

  const size_t pixel_count = static_cast<size_t>(img.width) * img.height;

  auto extract_float = [&](const std::string& ch_name) -> std::vector<float> {
    const auto* ch = img.find_channel(ch_name);
    if (!ch) return {};
    std::vector<float> out(pixel_count);
    if (ch->pixel_type == aether::io::ExrPixelType::kFloat) {
      const float* src = ch->as_float();
      if (src) std::memcpy(out.data(), src, pixel_count * sizeof(float));
    } else if (ch->pixel_type == aether::io::ExrPixelType::kHalf) {
      const uint16_t* src = ch->as_half();
      if (src) {
        for (size_t i = 0; i < pixel_count; ++i) {
          out[i] = aether::io::float16_to_float32(src[i]);
        }
      }
    }
    return out;
  };

  auto extract_uint32 = [&](const std::string& ch_name) -> std::vector<uint32_t> {
    const auto* ch = img.find_channel(ch_name);
    if (!ch || ch->pixel_type != aether::io::ExrPixelType::kUint32) return {};
    std::vector<uint32_t> out(pixel_count);
    const uint32_t* src = ch->as_uint32();
    if (src) std::memcpy(out.data(), src, pixel_count * sizeof(uint32_t));
    return out;
  };

  out_aov = FgppAovData{};
  out_aov.width = img.width;
  out_aov.height = img.height;

  auto rad_r = extract_float("DirectRadiance.R");
  auto rad_g = extract_float("DirectRadiance.G");
  auto rad_b = extract_float("DirectRadiance.B");
  if (!rad_r.empty() && !rad_g.empty() && !rad_b.empty()) {
    out_aov.radiance.resize(pixel_count * 3u);
    for (size_t i = 0; i < pixel_count; ++i) {
      out_aov.radiance[i * 3u + 0u] = rad_r[i];
      out_aov.radiance[i * 3u + 1u] = rad_g[i];
      out_aov.radiance[i * 3u + 2u] = rad_b[i];
    }
  }

  out_aov.depth = extract_float("CameraLinearDepth.Z");

  auto norm_x = extract_float("WorldNormal.X");
  auto norm_y = extract_float("WorldNormal.Y");
  auto norm_z = extract_float("WorldNormal.Z");
  if (!norm_x.empty() && !norm_y.empty() && !norm_z.empty()) {
    out_aov.normal.resize(pixel_count * 3u);
    for (size_t i = 0; i < pixel_count; ++i) {
      out_aov.normal[i * 3u + 0u] = norm_x[i];
      out_aov.normal[i * 3u + 1u] = norm_y[i];
      out_aov.normal[i * 3u + 2u] = norm_z[i];
    }
  }

  auto mot_x = extract_float("MotionVector.X");
  auto mot_y = extract_float("MotionVector.Y");
  if (!mot_x.empty() && !mot_y.empty()) {
    out_aov.motion.resize(pixel_count * 2u);
    for (size_t i = 0; i < pixel_count; ++i) {
      out_aov.motion[i * 2u + 0u] = mot_x[i];
      out_aov.motion[i * 2u + 1u] = mot_y[i];
    }
  }

  auto bc_r = extract_float("BaseColor.R");
  auto bc_g = extract_float("BaseColor.G");
  auto bc_b = extract_float("BaseColor.B");
  if (!bc_r.empty() && !bc_g.empty() && !bc_b.empty()) {
    out_aov.base_color.resize(pixel_count * 3u);
    for (size_t i = 0; i < pixel_count; ++i) {
      out_aov.base_color[i * 3u + 0u] = bc_r[i];
      out_aov.base_color[i * 3u + 1u] = bc_g[i];
      out_aov.base_color[i * 3u + 2u] = bc_b[i];
    }
  }

  auto rm_r = extract_float("RoughnessMetallic.R");
  auto rm_g = extract_float("RoughnessMetallic.G");
  if (!rm_r.empty() && !rm_g.empty()) {
    out_aov.roughness_metallic.resize(pixel_count * 2u);
    for (size_t i = 0; i < pixel_count; ++i) {
      out_aov.roughness_metallic[i * 2u + 0u] = rm_r[i];
      out_aov.roughness_metallic[i * 2u + 1u] = rm_g[i];
    }
  }

  out_aov.cryptomatte = extract_uint32("Cryptomatte.ID");
  out_aov.has_data = !out_aov.radiance.empty() || !out_aov.depth.empty();

  if (!rad_r.empty()) {
    out_legacy_rgba.resize(pixel_count * 4u);
    for (size_t i = 0; i < pixel_count; ++i) {
      out_legacy_rgba[i * 4u + 0u] = rad_r[i];
      out_legacy_rgba[i * 4u + 1u] = !rad_g.empty() ? rad_g[i] : 0.0f;
      out_legacy_rgba[i * 4u + 2u] = !rad_b.empty() ? rad_b[i] : 0.0f;
      out_legacy_rgba[i * 4u + 3u] = 1.0f;
    }
    out_width = img.width;
    out_height = img.height;
  }

  std::cerr << "[inspector] Loaded EXR AOV: " << path << " (" << img.width << "x" << img.height
            << ", " << img.channels.size() << " channels)\n";
  return true;
}

bool export_screenshot_ppm_file(std::string_view output_path, const uint8_t* rgba_pixels,
                                uint32_t width, uint32_t height) {
  if (output_path.empty() || !rgba_pixels || width == 0u || height == 0u) return false;

  auto stream_res = aether::fs::NativeFileStream::open(output_path, aether::fs::FileMode::kWrite);
  if (stream_res.is_error()) return false;
  auto& stream = stream_res.value();

  const std::string header =
      "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
  if (stream
          .write(
              aether::ByteSpan(reinterpret_cast<const aether::u8*>(header.data()), header.size()))
          .is_error()) {
    stream.close();
    return false;
  }

  std::vector<uint8_t> rgb_row(static_cast<size_t>(width) * 3u);
  for (uint32_t y = 0; y < height; ++y) {
    for (uint32_t x = 0; x < width; ++x) {
      const size_t src_off = (static_cast<size_t>(y) * width + x) * 4u;
      const size_t dst_off = static_cast<size_t>(x) * 3u;
      rgb_row[dst_off + 0u] = rgba_pixels[src_off + 0u];
      rgb_row[dst_off + 1u] = rgba_pixels[src_off + 1u];
      rgb_row[dst_off + 2u] = rgba_pixels[src_off + 2u];
    }
    if (stream.write(aether::ByteSpan(rgb_row.data(), rgb_row.size())).is_error()) {
      stream.close();
      return false;
    }
  }
  const bool flushed = stream.flush().is_ok();
  stream.close();
  return flushed;
}

}  // namespace synapse::inspector
