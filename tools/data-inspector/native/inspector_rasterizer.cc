/// @file inspector_rasterizer.cc
/// @brief Software triangle rasterizer, ground grid, and deduplicated FGPP AOV shading.

#include "inspector_rasterizer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

namespace synapse::inspector {

namespace {

[[nodiscard]] uint8_t clamp_byte(float v) noexcept {
  return static_cast<uint8_t>(std::clamp(v, 0.0f, 255.0f));
}

void shade_pixel_aov(DebugViewMode debug_view, const FgppAovData& aov, size_t aov_idx, uint8_t& cr,
                     uint8_t& cg, uint8_t& cb) noexcept {
  switch (debug_view) {
    case DebugViewMode::kDepth: {
      if (aov_idx < aov.depth.size()) {
        const float d = std::clamp(aov.depth[aov_idx] / 20.0f, 0.0f, 1.0f);
        cr = cg = cb = clamp_byte((1.0f - d) * 255.0f);
      }
      break;
    }
    case DebugViewMode::kNormal: {
      if (aov_idx * 3u + 2u < aov.normal.size()) {
        cr = clamp_byte((aov.normal[aov_idx * 3u + 0u] * 0.5f + 0.5f) * 255.0f);
        cg = clamp_byte((aov.normal[aov_idx * 3u + 1u] * 0.5f + 0.5f) * 255.0f);
        cb = clamp_byte((aov.normal[aov_idx * 3u + 2u] * 0.5f + 0.5f) * 255.0f);
      }
      break;
    }
    case DebugViewMode::kAlbedo: {
      if (aov_idx * 3u + 2u < aov.base_color.size()) {
        cr = clamp_byte(aov.base_color[aov_idx * 3u + 0u] * 255.0f);
        cg = clamp_byte(aov.base_color[aov_idx * 3u + 1u] * 255.0f);
        cb = clamp_byte(aov.base_color[aov_idx * 3u + 2u] * 255.0f);
      }
      break;
    }
    case DebugViewMode::kMotion: {
      if (aov_idx * 2u + 1u < aov.motion.size()) {
        cr = clamp_byte((aov.motion[aov_idx * 2u + 0u] * 0.5f + 0.5f) * 255.0f);
        cg = clamp_byte((aov.motion[aov_idx * 2u + 1u] * 0.5f + 0.5f) * 255.0f);
        cb = 128u;
      }
      break;
    }
    case DebugViewMode::kRoughnessMetallic: {
      if (aov_idx * 2u + 1u < aov.roughness_metallic.size()) {
        cr = clamp_byte(aov.roughness_metallic[aov_idx * 2u + 0u] * 255.0f);
        cg = clamp_byte(aov.roughness_metallic[aov_idx * 2u + 1u] * 255.0f);
        cb = 0u;
      }
      break;
    }
    case DebugViewMode::kCryptomatte: {
      if (aov_idx < aov.cryptomatte.size()) {
        const uint32_t id = aov.cryptomatte[aov_idx];
        cr = static_cast<uint8_t>((id * 73u) & 0xFFu);
        cg = static_cast<uint8_t>((id * 151u) & 0xFFu);
        cb = static_cast<uint8_t>((id * 223u) & 0xFFu);
      }
      break;
    }
    case DebugViewMode::kLit:
    case DebugViewMode::kWireframe:
    case DebugViewMode::kUv:
    default: {
      if (aov_idx * 3u + 2u < aov.radiance.size()) {
        auto tonemap = [](float v) -> uint8_t { return clamp_byte((v / (1.0f + v)) * 255.0f); };
        cr = tonemap(aov.radiance[aov_idx * 3u + 0u]);
        cg = tonemap(aov.radiance[aov_idx * 3u + 1u]);
        cb = tonemap(aov.radiance[aov_idx * 3u + 2u]);
      }
      break;
    }
  }
}

void shade_face_color(DebugViewMode debug_view, size_t face_idx, float nx, float ny, float nz,
                      float avg_z, float cent_x, float cent_y, uint32_t screen_w, uint32_t screen_h,
                      const FgppAovData& aov, uint8_t& cr, uint8_t& cg, uint8_t& cb) noexcept {
  constexpr float kLx = 0.577f;
  constexpr float kLy = 0.577f;
  constexpr float kLz = 0.577f;

  cr = 200u;
  cg = 210u;
  cb = 225u;

  const bool has_aov_grid = aov.has_data && aov.width > 0u && aov.height > 0u;
  const size_t aov_idx = has_aov_grid
                             ? sample_aov_index_at_screen_pos(aov.width, aov.height, cent_x, cent_y,
                                                              screen_w, screen_h)
                             : 0u;

  switch (debug_view) {
    case DebugViewMode::kLit: {
      const float ndotl = std::max(0.0f, nx * kLx + ny * kLy + nz * kLz);
      const float intensity = 0.25f + 0.75f * ndotl;
      cr = clamp_byte(intensity * 210.0f);
      cg = clamp_byte(intensity * 225.0f);
      cb = clamp_byte(intensity * 245.0f);
      break;
    }
    case DebugViewMode::kNormal: {
      cr = clamp_byte((nx * 0.5f + 0.5f) * 255.0f);
      cg = clamp_byte((ny * 0.5f + 0.5f) * 255.0f);
      cb = clamp_byte((nz * 0.5f + 0.5f) * 255.0f);
      break;
    }
    case DebugViewMode::kDepth: {
      if (has_aov_grid && !aov.depth.empty()) {
        shade_pixel_aov(DebugViewMode::kDepth, aov, aov_idx, cr, cg, cb);
      } else {
        const float norm_z = std::clamp((avg_z - 1.5f) / 4.0f, 0.0f, 1.0f);
        cr = cg = cb = clamp_byte((1.0f - norm_z) * 255.0f);
      }
      break;
    }
    case DebugViewMode::kCryptomatte: {
      if (has_aov_grid && !aov.cryptomatte.empty()) {
        shade_pixel_aov(DebugViewMode::kCryptomatte, aov, aov_idx, cr, cg, cb);
      } else {
        const uint32_t entity_id = static_cast<uint32_t>((face_idx * 37u) % 256u);
        cr = static_cast<uint8_t>((entity_id * 73u) & 0xFFu);
        cg = static_cast<uint8_t>((entity_id * 151u) & 0xFFu);
        cb = static_cast<uint8_t>((entity_id * 223u) & 0xFFu);
      }
      break;
    }
    case DebugViewMode::kUv: {
      cr = static_cast<uint8_t>((face_idx * 20u) % 255u);
      cg = static_cast<uint8_t>(255u - (face_idx * 20u) % 255u);
      cb = 128u;
      break;
    }
    case DebugViewMode::kAlbedo: {
      if (has_aov_grid && !aov.base_color.empty()) {
        shade_pixel_aov(DebugViewMode::kAlbedo, aov, aov_idx, cr, cg, cb);
      } else {
        const uint32_t fmod = static_cast<uint32_t>(face_idx % 7u);
        cr = static_cast<uint8_t>(200u + fmod * 5u);
        cg = static_cast<uint8_t>(180u + fmod * 7u);
        cb = static_cast<uint8_t>(150u + fmod * 9u);
      }
      break;
    }
    case DebugViewMode::kMotion: {
      if (has_aov_grid && !aov.motion.empty()) {
        shade_pixel_aov(DebugViewMode::kMotion, aov, aov_idx, cr, cg, cb);
      } else {
        cr = clamp_byte((nx * 0.5f + 0.5f) * 255.0f);
        cg = clamp_byte((ny * 0.5f + 0.5f) * 255.0f);
        cb = 128u;
      }
      break;
    }
    case DebugViewMode::kRoughnessMetallic: {
      if (has_aov_grid && !aov.roughness_metallic.empty()) {
        shade_pixel_aov(DebugViewMode::kRoughnessMetallic, aov, aov_idx, cr, cg, cb);
      } else {
        cr = 128u;
        cg = 32u;
        cb = 0u;
      }
      break;
    }
    case DebugViewMode::kWireframe:
    default:
      break;
  }
}

void draw_line_clipped(uint8_t* buf, uint32_t w, uint32_t h, int x0, int y0, int x1, int y1,
                       uint8_t r, uint8_t g, uint8_t b) noexcept {
  constexpr int kClipMargin = 4096;
  const int clip_min_x = -kClipMargin;
  const int clip_min_y = -kClipMargin;
  const int clip_max_x = static_cast<int>(w) + kClipMargin;
  const int clip_max_y = static_cast<int>(h) + kClipMargin;
  if ((x0 < clip_min_x && x1 < clip_min_x) || (x0 > clip_max_x && x1 > clip_max_x) ||
      (y0 < clip_min_y && y1 < clip_min_y) || (y0 > clip_max_y && y1 > clip_max_y)) {
    return;
  }
  x0 = std::clamp(x0, clip_min_x, clip_max_x);
  y0 = std::clamp(y0, clip_min_y, clip_max_y);
  x1 = std::clamp(x1, clip_min_x, clip_max_x);
  y1 = std::clamp(y1, clip_min_y, clip_max_y);

  const int dx = std::abs(x1 - x0);
  const int dy = -std::abs(y1 - y0);
  const int sx = x0 < x1 ? 1 : -1;
  const int sy = y0 < y1 ? 1 : -1;
  int err = dx + dy;
  int max_iter = dx - dy + 2;
  if (max_iter < 0) max_iter = 2;

  while (max_iter-- > 0) {
    if (x0 >= 0 && x0 < static_cast<int>(w) && y0 >= 0 && y0 < static_cast<int>(h)) {
      const size_t off = (static_cast<size_t>(y0) * w + static_cast<size_t>(x0)) * 4u;
      buf[off + 0u] = r;
      buf[off + 1u] = g;
      buf[off + 2u] = b;
      buf[off + 3u] = 255u;
    }
    if (x0 == x1 && y0 == y1) break;
    const int e2 = 2 * err;
    if (e2 >= dy) {
      err += dy;
      x0 += sx;
    }
    if (e2 <= dx) {
      err += dx;
      y0 += sy;
    }
  }
}

}  // namespace

size_t sample_aov_index_at_screen_pos(uint32_t aov_width, uint32_t aov_height, float screen_x,
                                      float screen_y, uint32_t screen_width,
                                      uint32_t screen_height) noexcept {
  if (aov_width == 0u || aov_height == 0u || screen_width == 0u || screen_height == 0u) return 0u;
  const uint32_t aov_x = static_cast<uint32_t>(
      std::clamp(screen_x * static_cast<float>(aov_width) / static_cast<float>(screen_width), 0.0f,
                 static_cast<float>(aov_width - 1u)));
  const uint32_t aov_y = static_cast<uint32_t>(
      std::clamp(screen_y * static_cast<float>(aov_height) / static_cast<float>(screen_height),
                 0.0f, static_cast<float>(aov_height - 1u)));
  return static_cast<size_t>(aov_y) * aov_width + aov_x;
}

void rasterize_scene_frame(uint8_t* buf, uint32_t w, uint32_t h, DebugViewMode debug_view,
                           std::string_view active_tab, bool entity_visible, const CameraState& cam,
                           const std::vector<MeshEntity>& entities,
                           const InspectorMesh& fallback_mesh, const FgppAovData& aov,
                           std::vector<float>& z_buffer) {
  if (!buf || w == 0u || h == 0u) return;

  const size_t pixel_count = static_cast<size_t>(w) * h;
  for (size_t i = 0; i < pixel_count; ++i) {
    buf[i * 4u + 0u] = 16u;
    buf[i * 4u + 1u] = 20u;
    buf[i * 4u + 2u] = 28u;
    buf[i * 4u + 3u] = 255u;
  }

  // Tab 2 — AOV Channel Viewer: blit FGPP AOV directly to framebuffer.
  if (active_tab == "video" && aov.has_data) {
    const uint32_t aov_w = aov.width;
    const uint32_t aov_h = aov.height;
    if (aov_w > 0u && aov_h > 0u) {
      const uint32_t blit_w = std::min(w, aov_w);
      const uint32_t blit_h = std::min(h, aov_h);
      for (uint32_t y = 0; y < blit_h; ++y) {
        for (uint32_t x = 0; x < blit_w; ++x) {
          const size_t src_idx = static_cast<size_t>(y) * aov_w + x;
          const size_t dst_idx = static_cast<size_t>(y) * w + x;
          uint8_t cr = 0, cg = 0, cb = 0;
          shade_pixel_aov(debug_view, aov, src_idx, cr, cg, cb);
          buf[dst_idx * 4u + 0u] = cr;
          buf[dst_idx * 4u + 1u] = cg;
          buf[dst_idx * 4u + 2u] = cb;
          buf[dst_idx * 4u + 3u] = 255u;
        }
      }
    }
    return;
  }

  if (!entity_visible) return;

  if (z_buffer.size() != pixel_count) {
    z_buffer.resize(pixel_count);
  }
  std::fill(z_buffer.begin(), z_buffer.end(), std::numeric_limits<float>::max());

  const float cy = std::cos(cam.orbit_yaw);
  const float sy = std::sin(cam.orbit_yaw);
  const float cp = std::cos(cam.orbit_pitch);
  const float sp = std::sin(cam.orbit_pitch);
  const float fov_scale = static_cast<float>(std::min(w, h)) * 0.9f;
  const float cx = static_cast<float>(w) * 0.5f;
  const float cy_screen = static_cast<float>(h) * 0.5f;

  auto project_point = [&](float x, float y, float z, float& out_sx, float& out_sy,
                           float& out_cam_z) -> bool {
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) return false;
    const float x1 = cy * x + sy * z;
    const float z1 = -sy * x + cy * z;
    const float y2 = cp * y - sp * z1;
    const float z2 = sp * y + cp * z1;
    const float xc = x1 + cam.pan_x;
    const float yc = y2 + cam.pan_y;
    const float zc = z2 + cam.orbit_distance;
    out_cam_z = zc;
    if (zc <= 0.2f || !std::isfinite(zc)) return false;
    out_sx = cx + (xc / zc) * fov_scale;
    out_sy = cy_screen - (yc / zc) * fov_scale;
    return std::isfinite(out_sx) && std::isfinite(out_sy);
  };

  constexpr float kGridY = -1.0f;
  for (int g = -2; g <= 2; ++g) {
    const float gx = static_cast<float>(g);
    float p0x = 0.0f, p0y = 0.0f, p0z = 0.0f;
    float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f;
    if (project_point(gx, kGridY, -2.0f, p0x, p0y, p0z) &&
        project_point(gx, kGridY, 2.0f, p1x, p1y, p1z)) {
      draw_line_clipped(buf, w, h, static_cast<int>(p0x), static_cast<int>(p0y),
                        static_cast<int>(p1x), static_cast<int>(p1y), 32u, 40u, 56u);
    }
    if (project_point(-2.0f, kGridY, gx, p0x, p0y, p0z) &&
        project_point(2.0f, kGridY, gx, p1x, p1y, p1z)) {
      draw_line_clipped(buf, w, h, static_cast<int>(p0x), static_cast<int>(p0y),
                        static_cast<int>(p1x), static_cast<int>(p1y), 32u, 40u, 56u);
    }
  }

  struct RenderTarget {
    const InspectorMesh* mesh;
    uint32_t clip_min_x;
    uint32_t clip_max_x;
  };
  std::vector<RenderTarget> targets;

  const bool comparison_mode = (active_tab == "comparison" && entities.size() >= 2u);
  if (comparison_mode) {
    const MeshEntity* src_entity = nullptr;
    const MeshEntity* recon_entity = nullptr;
    for (const auto& ent : entities) {
      if (ent.name == "source") {
        src_entity = &ent;
        break;
      }
    }
    for (auto it = entities.rbegin(); it != entities.rend(); ++it) {
      if (it->name != "source") {
        recon_entity = &(*it);
        break;
      }
    }
    if (src_entity && src_entity->visible) targets.push_back({&src_entity->mesh, 0u, w / 2u});
    if (recon_entity && recon_entity->visible) targets.push_back({&recon_entity->mesh, w / 2u, w});
  } else if (!entities.empty()) {
    for (const auto& ent : entities) {
      if (ent.visible) targets.push_back({&ent.mesh, 0u, w});
    }
  } else {
    targets.push_back({&fallback_mesh, 0u, w});
  }

  for (const auto& target : targets) {
    const InspectorMesh& render_mesh = *target.mesh;
    const size_t vertex_count = render_mesh.vertices.size();
    const size_t num_faces = render_mesh.faces.size() / 3u;

    for (size_t f = 0; f < num_faces; ++f) {
      if (f * 3u + 2u >= render_mesh.faces.size()) break;
      const uint32_t i0 = render_mesh.faces[f * 3u + 0u];
      const uint32_t i1 = render_mesh.faces[f * 3u + 1u];
      const uint32_t i2 = render_mesh.faces[f * 3u + 2u];
      if (static_cast<size_t>(i0) * 3u + 2u >= vertex_count ||
          static_cast<size_t>(i1) * 3u + 2u >= vertex_count ||
          static_cast<size_t>(i2) * 3u + 2u >= vertex_count) {
        continue;
      }

      float sx0 = 0.0f, sy0 = 0.0f, sz0 = 0.0f;
      float sx1 = 0.0f, sy1 = 0.0f, sz1 = 0.0f;
      float sx2 = 0.0f, sy2 = 0.0f, sz2 = 0.0f;
      if (!project_point(render_mesh.vertices[i0 * 3u + 0u], render_mesh.vertices[i0 * 3u + 1u],
                         render_mesh.vertices[i0 * 3u + 2u], sx0, sy0, sz0) ||
          !project_point(render_mesh.vertices[i1 * 3u + 0u], render_mesh.vertices[i1 * 3u + 1u],
                         render_mesh.vertices[i1 * 3u + 2u], sx1, sy1, sz1) ||
          !project_point(render_mesh.vertices[i2 * 3u + 0u], render_mesh.vertices[i2 * 3u + 1u],
                         render_mesh.vertices[i2 * 3u + 2u], sx2, sy2, sz2)) {
        continue;
      }

      if (debug_view == DebugViewMode::kWireframe) {
        draw_line_clipped(buf, w, h, static_cast<int>(sx0), static_cast<int>(sy0),
                          static_cast<int>(sx1), static_cast<int>(sy1), 70u, 200u, 235u);
        draw_line_clipped(buf, w, h, static_cast<int>(sx1), static_cast<int>(sy1),
                          static_cast<int>(sx2), static_cast<int>(sy2), 70u, 200u, 235u);
        draw_line_clipped(buf, w, h, static_cast<int>(sx2), static_cast<int>(sy2),
                          static_cast<int>(sx0), static_cast<int>(sy0), 70u, 200u, 235u);
        continue;
      }

      float nx = 0.0f, ny = 1.0f, nz = 0.0f;
      if (f * 3u + 2u < render_mesh.face_normals.size()) {
        nx = render_mesh.face_normals[f * 3u + 0u];
        ny = render_mesh.face_normals[f * 3u + 1u];
        nz = render_mesh.face_normals[f * 3u + 2u];
      }

      uint8_t cr = 200u, cg = 210u, cb = 225u;
      shade_face_color(debug_view, f, nx, ny, nz, (sz0 + sz1 + sz2) / 3.0f,
                       (sx0 + sx1 + sx2) / 3.0f, (sy0 + sy1 + sy2) / 3.0f, w, h, aov, cr, cg, cb);

      const int min_x = std::max(static_cast<int>(target.clip_min_x),
                                 static_cast<int>(std::floor(std::min({sx0, sx1, sx2}))));
      const int max_x = std::min(static_cast<int>(target.clip_max_x) - 1,
                                 static_cast<int>(std::ceil(std::max({sx0, sx1, sx2}))));
      const int min_y = std::max(0, static_cast<int>(std::floor(std::min({sy0, sy1, sy2}))));
      const int max_y =
          std::min(static_cast<int>(h) - 1, static_cast<int>(std::ceil(std::max({sy0, sy1, sy2}))));
      if (min_x > max_x || min_y > max_y) continue;

      auto edge_func = [](float ax, float ay, float bx, float by, float px, float py) -> float {
        return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
      };
      const float area = edge_func(sx0, sy0, sx1, sy1, sx2, sy2);
      if (std::abs(area) <= 1e-4f) continue;
      const float inv_area = 1.0f / area;

      const float inv_z0 = 1.0f / sz0;
      const float inv_z1 = 1.0f / sz1;
      const float inv_z2 = 1.0f / sz2;

      for (int y = min_y; y <= max_y; ++y) {
        for (int x = min_x; x <= max_x; ++x) {
          const float px = static_cast<float>(x) + 0.5f;
          const float py = static_cast<float>(y) + 0.5f;
          const float w0 = edge_func(sx1, sy1, sx2, sy2, px, py);
          const float w1 = edge_func(sx2, sy2, sx0, sy0, px, py);
          const float w2 = edge_func(sx0, sy0, sx1, sy1, px, py);

          if ((w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) ||
              (w0 <= 0.0f && w1 <= 0.0f && w2 <= 0.0f)) {
            const float bary0 = w0 * inv_area;
            const float bary1 = w1 * inv_area;
            const float bary2 = w2 * inv_area;
            const float interp_inv_z = bary0 * inv_z0 + bary1 * inv_z1 + bary2 * inv_z2;
            const float frag_z = (interp_inv_z > 1e-7f) ? (1.0f / interp_inv_z) : sz0;

            const size_t pix_idx = static_cast<size_t>(y) * w + static_cast<size_t>(x);
            if (frag_z < z_buffer[pix_idx]) {
              z_buffer[pix_idx] = frag_z;
              const size_t off = pix_idx * 4u;
              buf[off + 0u] = cr;
              buf[off + 1u] = cg;
              buf[off + 2u] = cb;
              buf[off + 3u] = 255u;
            }
          }
        }
      }
    }
  }
}

}  // namespace synapse::inspector
