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

[[nodiscard]] uint8_t clampByte(float v) noexcept {
  return static_cast<uint8_t>(std::clamp(v, 0.0f, 255.0f));
}

void shadePixelAov(DebugViewMode debugView, const FgppAovData& aov, size_t aovIdx, uint8_t& cr,
                   uint8_t& cg, uint8_t& cb) noexcept {
  switch (debugView) {
    case DebugViewMode::kDepth: {
      if (aovIdx < aov.depth.size()) {
        const float d = std::clamp(aov.depth[aovIdx] / 20.0f, 0.0f, 1.0f);
        cr = cg = cb = clampByte((1.0f - d) * 255.0f);
      }
      break;
    }
    case DebugViewMode::kNormal: {
      if (aovIdx * 3u + 2u < aov.normal.size()) {
        cr = clampByte((aov.normal[aovIdx * 3u + 0u] * 0.5f + 0.5f) * 255.0f);
        cg = clampByte((aov.normal[aovIdx * 3u + 1u] * 0.5f + 0.5f) * 255.0f);
        cb = clampByte((aov.normal[aovIdx * 3u + 2u] * 0.5f + 0.5f) * 255.0f);
      }
      break;
    }
    case DebugViewMode::kAlbedo: {
      if (aovIdx * 3u + 2u < aov.baseColor.size()) {
        cr = clampByte(aov.baseColor[aovIdx * 3u + 0u] * 255.0f);
        cg = clampByte(aov.baseColor[aovIdx * 3u + 1u] * 255.0f);
        cb = clampByte(aov.baseColor[aovIdx * 3u + 2u] * 255.0f);
      }
      break;
    }
    case DebugViewMode::kMotion: {
      if (aovIdx * 2u + 1u < aov.motion.size()) {
        cr = clampByte((aov.motion[aovIdx * 2u + 0u] * 0.5f + 0.5f) * 255.0f);
        cg = clampByte((aov.motion[aovIdx * 2u + 1u] * 0.5f + 0.5f) * 255.0f);
        cb = 128u;
      }
      break;
    }
    case DebugViewMode::kRoughnessMetallic: {
      if (aovIdx * 2u + 1u < aov.roughnessMetallic.size()) {
        cr = clampByte(aov.roughnessMetallic[aovIdx * 2u + 0u] * 255.0f);
        cg = clampByte(aov.roughnessMetallic[aovIdx * 2u + 1u] * 255.0f);
        cb = 0u;
      }
      break;
    }
    case DebugViewMode::kCryptomatte: {
      if (aovIdx < aov.cryptomatte.size()) {
        const uint32_t id = aov.cryptomatte[aovIdx];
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
      if (aovIdx * 3u + 2u < aov.radiance.size()) {
        auto tonemap = [](float v) -> uint8_t { return clampByte((v / (1.0f + v)) * 255.0f); };
        cr = tonemap(aov.radiance[aovIdx * 3u + 0u]);
        cg = tonemap(aov.radiance[aovIdx * 3u + 1u]);
        cb = tonemap(aov.radiance[aovIdx * 3u + 2u]);
      }
      break;
    }
  }
}

void shadeFaceColor(DebugViewMode debugView, size_t faceIdx, float nx, float ny, float nz,
                    float avgZ, float centX, float centY, uint32_t screenW, uint32_t screenH,
                    const FgppAovData& aov, uint8_t& cr, uint8_t& cg, uint8_t& cb) noexcept {
  constexpr float lx = 0.577f;
  constexpr float ly = 0.577f;
  constexpr float lz = 0.577f;

  cr = 200u;
  cg = 210u;
  cb = 225u;

  const bool hasAovGrid = aov.hasData && aov.width > 0u && aov.height > 0u;
  const size_t aovIdx = hasAovGrid
                            ? sampleAovIndexAtScreenPos(aov.width, aov.height, centX, centY, screenW,
                                                        screenH)
                            : 0u;

  switch (debugView) {
    case DebugViewMode::kLit: {
      const float ndotl = std::max(0.0f, nx * lx + ny * ly + nz * lz);
      const float intensity = 0.25f + 0.75f * ndotl;
      cr = clampByte(intensity * 210.0f);
      cg = clampByte(intensity * 225.0f);
      cb = clampByte(intensity * 245.0f);
      break;
    }
    case DebugViewMode::kNormal: {
      cr = clampByte((nx * 0.5f + 0.5f) * 255.0f);
      cg = clampByte((ny * 0.5f + 0.5f) * 255.0f);
      cb = clampByte((nz * 0.5f + 0.5f) * 255.0f);
      break;
    }
    case DebugViewMode::kDepth: {
      if (hasAovGrid && !aov.depth.empty()) {
        shadePixelAov(DebugViewMode::kDepth, aov, aovIdx, cr, cg, cb);
      } else {
        const float normZ = std::clamp((avgZ - 1.5f) / 4.0f, 0.0f, 1.0f);
        cr = cg = cb = clampByte((1.0f - normZ) * 255.0f);
      }
      break;
    }
    case DebugViewMode::kCryptomatte: {
      if (hasAovGrid && !aov.cryptomatte.empty()) {
        shadePixelAov(DebugViewMode::kCryptomatte, aov, aovIdx, cr, cg, cb);
      } else {
        const uint32_t entityId = static_cast<uint32_t>((faceIdx * 37u) % 256u);
        cr = static_cast<uint8_t>((entityId * 73u) & 0xFFu);
        cg = static_cast<uint8_t>((entityId * 151u) & 0xFFu);
        cb = static_cast<uint8_t>((entityId * 223u) & 0xFFu);
      }
      break;
    }
    case DebugViewMode::kUv: {
      cr = static_cast<uint8_t>((faceIdx * 20u) % 255u);
      cg = static_cast<uint8_t>(255u - (faceIdx * 20u) % 255u);
      cb = 128u;
      break;
    }
    case DebugViewMode::kAlbedo: {
      if (hasAovGrid && !aov.baseColor.empty()) {
        shadePixelAov(DebugViewMode::kAlbedo, aov, aovIdx, cr, cg, cb);
      } else {
        const uint32_t fmod = static_cast<uint32_t>(faceIdx % 7u);
        cr = static_cast<uint8_t>(200u + fmod * 5u);
        cg = static_cast<uint8_t>(180u + fmod * 7u);
        cb = static_cast<uint8_t>(150u + fmod * 9u);
      }
      break;
    }
    case DebugViewMode::kMotion: {
      if (hasAovGrid && !aov.motion.empty()) {
        shadePixelAov(DebugViewMode::kMotion, aov, aovIdx, cr, cg, cb);
      } else {
        cr = clampByte((nx * 0.5f + 0.5f) * 255.0f);
        cg = clampByte((ny * 0.5f + 0.5f) * 255.0f);
        cb = 128u;
      }
      break;
    }
    case DebugViewMode::kRoughnessMetallic: {
      if (hasAovGrid && !aov.roughnessMetallic.empty()) {
        shadePixelAov(DebugViewMode::kRoughnessMetallic, aov, aovIdx, cr, cg, cb);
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

void drawLineClipped(uint8_t* buf, uint32_t w, uint32_t h, int x0, int y0, int x1, int y1, uint8_t r,
                     uint8_t g, uint8_t b) noexcept {
  constexpr int kClipMargin = 4096;
  const int clipMinX = -kClipMargin;
  const int clipMinY = -kClipMargin;
  const int clipMaxX = static_cast<int>(w) + kClipMargin;
  const int clipMaxY = static_cast<int>(h) + kClipMargin;
  if ((x0 < clipMinX && x1 < clipMinX) || (x0 > clipMaxX && x1 > clipMaxX) ||
      (y0 < clipMinY && y1 < clipMinY) || (y0 > clipMaxY && y1 > clipMaxY)) {
    return;
  }
  x0 = std::clamp(x0, clipMinX, clipMaxX);
  y0 = std::clamp(y0, clipMinY, clipMaxY);
  x1 = std::clamp(x1, clipMinX, clipMaxX);
  y1 = std::clamp(y1, clipMinY, clipMaxY);

  const int dx = std::abs(x1 - x0);
  const int dy = -std::abs(y1 - y0);
  const int sx = x0 < x1 ? 1 : -1;
  const int sy = y0 < y1 ? 1 : -1;
  int err = dx + dy;
  int maxIter = dx - dy + 2;
  if (maxIter < 0) maxIter = 2;

  while (maxIter-- > 0) {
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

size_t sampleAovIndexAtScreenPos(uint32_t aovWidth, uint32_t aovHeight, float screenX,
                                 float screenY, uint32_t screenWidth,
                                 uint32_t screenHeight) noexcept {
  if (aovWidth == 0u || aovHeight == 0u || screenWidth == 0u || screenHeight == 0u) return 0u;
  const uint32_t aovX = static_cast<uint32_t>(
      std::clamp(screenX * static_cast<float>(aovWidth) / static_cast<float>(screenWidth), 0.0f,
                 static_cast<float>(aovWidth - 1u)));
  const uint32_t aovY = static_cast<uint32_t>(
      std::clamp(screenY * static_cast<float>(aovHeight) / static_cast<float>(screenHeight), 0.0f,
                 static_cast<float>(aovHeight - 1u)));
  return static_cast<size_t>(aovY) * aovWidth + aovX;
}

void rasterizeSceneFrame(uint8_t* buf, uint32_t w, uint32_t h, DebugViewMode debugView,
                         std::string_view activeTab, bool entityVisible, const CameraState& cam,
                         const std::vector<MeshEntity>& entities, const InspectorMesh& fallbackMesh,
                         const FgppAovData& aov, std::vector<float>& zBuffer) {
  if (!buf || w == 0u || h == 0u) return;

  const size_t pixelCount = static_cast<size_t>(w) * h;
  for (size_t i = 0; i < pixelCount; ++i) {
    buf[i * 4u + 0u] = 16u;
    buf[i * 4u + 1u] = 20u;
    buf[i * 4u + 2u] = 28u;
    buf[i * 4u + 3u] = 255u;
  }

  // Tab 2 — AOV Channel Viewer: blit FGPP AOV directly to framebuffer.
  if (activeTab == "video" && aov.hasData) {
    const uint32_t aovW = aov.width;
    const uint32_t aovH = aov.height;
    if (aovW > 0u && aovH > 0u) {
      const uint32_t blitW = std::min(w, aovW);
      const uint32_t blitH = std::min(h, aovH);
      for (uint32_t y = 0; y < blitH; ++y) {
        for (uint32_t x = 0; x < blitW; ++x) {
          const size_t srcIdx = static_cast<size_t>(y) * aovW + x;
          const size_t dstIdx = static_cast<size_t>(y) * w + x;
          uint8_t cr = 0, cg = 0, cb = 0;
          shadePixelAov(debugView, aov, srcIdx, cr, cg, cb);
          buf[dstIdx * 4u + 0u] = cr;
          buf[dstIdx * 4u + 1u] = cg;
          buf[dstIdx * 4u + 2u] = cb;
          buf[dstIdx * 4u + 3u] = 255u;
        }
      }
    }
    return;
  }

  if (!entityVisible) return;

  if (zBuffer.size() != pixelCount) {
    zBuffer.resize(pixelCount);
  }
  std::fill(zBuffer.begin(), zBuffer.end(), std::numeric_limits<float>::max());

  const float cy = std::cos(cam.orbitYaw);
  const float sy = std::sin(cam.orbitYaw);
  const float cp = std::cos(cam.orbitPitch);
  const float sp = std::sin(cam.orbitPitch);
  const float fovScale = static_cast<float>(std::min(w, h)) * 0.9f;
  const float cx = static_cast<float>(w) * 0.5f;
  const float cyScreen = static_cast<float>(h) * 0.5f;

  auto projectPoint = [&](float x, float y, float z, float& outSx, float& outSy,
                          float& outCamZ) -> bool {
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) return false;
    const float x1 = cy * x + sy * z;
    const float z1 = -sy * x + cy * z;
    const float y2 = cp * y - sp * z1;
    const float z2 = sp * y + cp * z1;
    const float xc = x1 + cam.panX;
    const float yc = y2 + cam.panY;
    const float zc = z2 + cam.orbitDistance;
    outCamZ = zc;
    if (zc <= 0.2f || !std::isfinite(zc)) return false;
    outSx = cx + (xc / zc) * fovScale;
    outSy = cyScreen - (yc / zc) * fovScale;
    return std::isfinite(outSx) && std::isfinite(outSy);
  };

  constexpr float kGridY = -1.0f;
  for (int g = -2; g <= 2; ++g) {
    const float gx = static_cast<float>(g);
    float p0x = 0.0f, p0y = 0.0f, p0z = 0.0f;
    float p1x = 0.0f, p1y = 0.0f, p1z = 0.0f;
    if (projectPoint(gx, kGridY, -2.0f, p0x, p0y, p0z) &&
        projectPoint(gx, kGridY, 2.0f, p1x, p1y, p1z)) {
      drawLineClipped(buf, w, h, static_cast<int>(p0x), static_cast<int>(p0y),
                      static_cast<int>(p1x), static_cast<int>(p1y), 32u, 40u, 56u);
    }
    if (projectPoint(-2.0f, kGridY, gx, p0x, p0y, p0z) &&
        projectPoint(2.0f, kGridY, gx, p1x, p1y, p1z)) {
      drawLineClipped(buf, w, h, static_cast<int>(p0x), static_cast<int>(p0y),
                      static_cast<int>(p1x), static_cast<int>(p1y), 32u, 40u, 56u);
    }
  }

  struct RenderTarget {
    const InspectorMesh* mesh;
    uint32_t clipMinX;
    uint32_t clipMaxX;
  };
  std::vector<RenderTarget> targets;

  const bool comparisonMode = (activeTab == "comparison" && entities.size() >= 2u);
  if (comparisonMode) {
    const MeshEntity* srcEntity = nullptr;
    const MeshEntity* reconEntity = nullptr;
    for (const auto& ent : entities) {
      if (ent.name == "source") {
        srcEntity = &ent;
        break;
      }
    }
    for (auto it = entities.rbegin(); it != entities.rend(); ++it) {
      if (it->name != "source") {
        reconEntity = &(*it);
        break;
      }
    }
    if (srcEntity && srcEntity->visible) targets.push_back({&srcEntity->mesh, 0u, w / 2u});
    if (reconEntity && reconEntity->visible) targets.push_back({&reconEntity->mesh, w / 2u, w});
  } else if (!entities.empty()) {
    for (const auto& ent : entities) {
      if (ent.visible) targets.push_back({&ent.mesh, 0u, w});
    }
  } else {
    targets.push_back({&fallbackMesh, 0u, w});
  }

  for (const auto& target : targets) {
    const InspectorMesh& renderMesh = *target.mesh;
    const size_t vertexCount = renderMesh.vertices.size();
    const size_t numFaces = renderMesh.faces.size() / 3u;

    for (size_t f = 0; f < numFaces; ++f) {
      if (f * 3u + 2u >= renderMesh.faces.size()) break;
      const uint32_t i0 = renderMesh.faces[f * 3u + 0u];
      const uint32_t i1 = renderMesh.faces[f * 3u + 1u];
      const uint32_t i2 = renderMesh.faces[f * 3u + 2u];
      if (static_cast<size_t>(i0) * 3u + 2u >= vertexCount ||
          static_cast<size_t>(i1) * 3u + 2u >= vertexCount ||
          static_cast<size_t>(i2) * 3u + 2u >= vertexCount) {
        continue;
      }

      float sx0 = 0.0f, sy0 = 0.0f, sz0 = 0.0f;
      float sx1 = 0.0f, sy1 = 0.0f, sz1 = 0.0f;
      float sx2 = 0.0f, sy2 = 0.0f, sz2 = 0.0f;
      if (!projectPoint(renderMesh.vertices[i0 * 3u + 0u], renderMesh.vertices[i0 * 3u + 1u],
                        renderMesh.vertices[i0 * 3u + 2u], sx0, sy0, sz0) ||
          !projectPoint(renderMesh.vertices[i1 * 3u + 0u], renderMesh.vertices[i1 * 3u + 1u],
                        renderMesh.vertices[i1 * 3u + 2u], sx1, sy1, sz1) ||
          !projectPoint(renderMesh.vertices[i2 * 3u + 0u], renderMesh.vertices[i2 * 3u + 1u],
                        renderMesh.vertices[i2 * 3u + 2u], sx2, sy2, sz2)) {
        continue;
      }

      if (debugView == DebugViewMode::kWireframe) {
        drawLineClipped(buf, w, h, static_cast<int>(sx0), static_cast<int>(sy0),
                        static_cast<int>(sx1), static_cast<int>(sy1), 70u, 200u, 235u);
        drawLineClipped(buf, w, h, static_cast<int>(sx1), static_cast<int>(sy1),
                        static_cast<int>(sx2), static_cast<int>(sy2), 70u, 200u, 235u);
        drawLineClipped(buf, w, h, static_cast<int>(sx2), static_cast<int>(sy2),
                        static_cast<int>(sx0), static_cast<int>(sy0), 70u, 200u, 235u);
        continue;
      }

      float nx = 0.0f, ny = 1.0f, nz = 0.0f;
      if (f * 3u + 2u < renderMesh.faceNormals.size()) {
        nx = renderMesh.faceNormals[f * 3u + 0u];
        ny = renderMesh.faceNormals[f * 3u + 1u];
        nz = renderMesh.faceNormals[f * 3u + 2u];
      }

      uint8_t cr = 200u, cg = 210u, cb = 225u;
      shadeFaceColor(debugView, f, nx, ny, nz, (sz0 + sz1 + sz2) / 3.0f, (sx0 + sx1 + sx2) / 3.0f,
                     (sy0 + sy1 + sy2) / 3.0f, w, h, aov, cr, cg, cb);

      const int minX = std::max(static_cast<int>(target.clipMinX),
                                static_cast<int>(std::floor(std::min({sx0, sx1, sx2}))));
      const int maxX = std::min(static_cast<int>(target.clipMaxX) - 1,
                                static_cast<int>(std::ceil(std::max({sx0, sx1, sx2}))));
      const int minY = std::max(0, static_cast<int>(std::floor(std::min({sy0, sy1, sy2}))));
      const int maxY = std::min(static_cast<int>(h) - 1,
                                static_cast<int>(std::ceil(std::max({sy0, sy1, sy2}))));
      if (minX > maxX || minY > maxY) continue;

      auto edgeFunc = [](float ax, float ay, float bx, float by, float px, float py) -> float {
        return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
      };
      const float area = edgeFunc(sx0, sy0, sx1, sy1, sx2, sy2);
      if (std::abs(area) <= 1e-4f) continue;
      const float invArea = 1.0f / area;

      const float invZ0 = 1.0f / sz0;
      const float invZ1 = 1.0f / sz1;
      const float invZ2 = 1.0f / sz2;

      for (int y = minY; y <= maxY; ++y) {
        for (int x = minX; x <= maxX; ++x) {
          const float px = static_cast<float>(x) + 0.5f;
          const float py = static_cast<float>(y) + 0.5f;
          const float w0 = edgeFunc(sx1, sy1, sx2, sy2, px, py);
          const float w1 = edgeFunc(sx2, sy2, sx0, sy0, px, py);
          const float w2 = edgeFunc(sx0, sy0, sx1, sy1, px, py);

          if ((w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) ||
              (w0 <= 0.0f && w1 <= 0.0f && w2 <= 0.0f)) {
            const float bary0 = w0 * invArea;
            const float bary1 = w1 * invArea;
            const float bary2 = w2 * invArea;
            const float interpInvZ = bary0 * invZ0 + bary1 * invZ1 + bary2 * invZ2;
            const float fragZ = (interpInvZ > 1e-7f) ? (1.0f / interpInvZ) : sz0;

            const size_t pixIdx = static_cast<size_t>(y) * w + static_cast<size_t>(x);
            if (fragZ < zBuffer[pixIdx]) {
              zBuffer[pixIdx] = fragZ;
              const size_t off = pixIdx * 4u;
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
