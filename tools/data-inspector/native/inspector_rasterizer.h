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
  float orbit_yaw = 0.4f;
  float orbit_pitch = 0.35f;
  float orbit_distance = 3.5f;
  float pan_x = 0.0f;
  float pan_y = 0.0f;
};

/// @brief Map screen-space coordinates to a bounded FGPP AOV pixel index.
[[nodiscard]] size_t sample_aov_index_at_screen_pos(uint32_t aov_width, uint32_t aov_height,
                                                    float screen_x, float screen_y,
                                                    uint32_t screen_width,
                                                    uint32_t screen_height) noexcept;

/// @brief Render one diagnostic RGBA8 frame into *buf* and reuse *zBuffer*.
void rasterize_scene_frame(uint8_t* buf, uint32_t width, uint32_t height, DebugViewMode debug_view,
                           std::string_view active_tab, bool entity_visible,
                           const CameraState& camera, const std::vector<MeshEntity>& entities,
                           const InspectorMesh& fallback_mesh, const FgppAovData& fgpp_aov,
                           std::vector<float>& z_buffer);

}  // namespace synapse::inspector
