#pragma once
/// @file inspector_rasterizer.h
/// @brief Software CPU rasterizer and FGPP AOV shading helpers for Data Inspector.

#include "inspector_mesh_io.h"

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace synapse::inspector {

/// @brief Debug view modes supported by the inspector.
enum class DebugViewMode : uint8_t {
  kLit = 0,                ///< Diagnostic lit shading view (default).
  kWireframe = 1,          ///< Wireframe mesh / grid overlay.
  kNormal = 2,             ///< World-space normal visualisation.
  kUv = 3,                 ///< UV coordinate visualisation.
  kDepth = 4,              ///< Camera linear depth visualisation.
  kCryptomatte = 5,        ///< Entity ID segmentation mask visualisation.
  kAlbedo = 6,             ///< Base color / diffuse reflectance visualisation.
  kMotion = 7,             ///< Screen-space velocity / motion flow visualisation.
  kRoughnessMetallic = 8,  ///< Roughness (R) / Metallic (G) PBR AOV visualisation.
};

/// @brief Orbit camera state used by software projection.
struct CameraState {
  float orbitYaw = 0.4f;
  float orbitPitch = 0.35f;
  float orbitDistance = 3.5f;
  float panX = 0.0f;
  float panY = 0.0f;
};

/// @brief Map screen-space coordinates to a bounded FGPP AOV pixel index.
[[nodiscard]] size_t sampleAovIndexAtScreenPos(uint32_t aovWidth, uint32_t aovHeight,
                                               float screenX, float screenY, uint32_t screenWidth,
                                               uint32_t screenHeight) noexcept;

/// @brief Render one diagnostic RGBA8 frame into *buf* and reuse *zBuffer*.
void rasterizeSceneFrame(uint8_t* buf, uint32_t width, uint32_t height, DebugViewMode debugView,
                         std::string_view activeTab, bool entityVisible, const CameraState& camera,
                         const std::vector<MeshEntity>& entities, const InspectorMesh& fallbackMesh,
                         const FgppAovData& fgppAov, std::vector<float>& zBuffer);

}  // namespace synapse::inspector
