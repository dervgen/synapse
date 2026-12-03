#pragma once
/// @file inspector_mesh_io.h
/// @brief Mesh, 15-channel FGPP OpenEXR AOV, and PPM screenshot I/O helpers for Data Inspector.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace synapse::inspector {

/// @brief Simple CPU mesh container for wireframe & AOV rasterisation.
struct InspectorMesh {
  std::vector<float> vertices;       ///< 3 floats per vertex (x, y, z)
  std::vector<uint32_t> faces;       ///< 3 vertex indices per triangle
  std::vector<float> face_normals;   ///< 3 floats per triangle face normal
  std::vector<float> uvs;            ///< 2 floats per vertex (u, v) (optional)
  std::vector<float> albedo_colors;  ///< 3 floats per vertex or face (RGB) (optional)
};

/// @brief Named mesh entity slot (e.g. source, animation, reconstructed).
struct MeshEntity {
  std::string name;           ///< Entity identifier ("source", "animation", "reconstructed")
  std::string file_path;      ///< Relative or resolved path to model asset
  InspectorMesh mesh;         ///< Geometry container
  bool visible = true;        ///< Independent visibility toggle
  size_t submesh_count = 1;   ///< Submesh partition count
  size_t material_count = 1;  ///< Material slot count
};

/// @brief Decoded 15-channel FGPP OpenEXR AOV container.
struct FgppAovData {
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<float> radiance;            ///< 3 floats/px (DirectRadiance R, G, B)
  std::vector<float> depth;               ///< 1 float/px (CameraLinearDepth Z in meters)
  std::vector<float> normal;              ///< 3 floats/px (WorldNormal X, Y, Z)
  std::vector<float> motion;              ///< 2 floats/px (MotionVector X, Y)
  std::vector<float> base_color;          ///< 3 floats/px (BaseColor R, G, B)
  std::vector<float> roughness_metallic;  ///< 2 floats/px (Roughness, Metallic)
  std::vector<uint32_t> cryptomatte;      ///< 1 u32/px (Cryptomatte ID)
  bool has_data = false;
};

/// @brief Populate *out_mesh* with the canonical unit cube (8 vertices, 12 triangles).
void build_default_cube_mesh(InspectorMesh& out_mesh);

/// @brief Center and uniformly scale *vertices* into [-1, 1]^3.
void normalize_mesh_to_unit_cube(std::vector<float>& vertices) noexcept;

/// @brief Compute unit triangle face normals for *mesh*.
void compute_face_normals(InspectorMesh& mesh);

/// @brief Load and normalize a Wavefront OBJ mesh from *obj_path* via aether's `fs` module.
[[nodiscard]] bool load_obj_mesh_from_file(std::string_view obj_path, InspectorMesh& out_mesh);

/// @brief Load and normalize a binary glTF 2.0 (.glb) mesh from *glb_path* via aether's `fs`
/// module.
[[nodiscard]] bool load_glb_mesh_from_file(std::string_view glb_path, InspectorMesh& out_mesh);

/// @brief Load a 15-channel FGPP OpenEXR AOV image via aether's `io` module.
[[nodiscard]] bool load_exr_aov_from_file(std::string_view path, FgppAovData& out_aov,
                                          std::vector<float>& out_legacy_rgba, uint32_t& out_width,
                                          uint32_t& out_height);

/// @brief Export an RGBA8 framebuffer as a binary PPM (P6) image via aether's `fs` module.
[[nodiscard]] bool export_screenshot_ppm_file(std::string_view output_path,
                                              const uint8_t* rgba_pixels, uint32_t width,
                                              uint32_t height);

}  // namespace synapse::inspector
