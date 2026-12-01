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
  std::vector<float> vertices;      ///< 3 floats per vertex (x, y, z)
  std::vector<uint32_t> faces;      ///< 3 vertex indices per triangle
  std::vector<float> faceNormals;   ///< 3 floats per triangle face normal
  std::vector<float> uvs;           ///< 2 floats per vertex (u, v) (optional)
  std::vector<float> albedoColors;  ///< 3 floats per vertex or face (RGB) (optional)
};

/// @brief Named mesh entity slot (e.g. source, animation, reconstructed).
struct MeshEntity {
  std::string name;          ///< Entity identifier ("source", "animation", "reconstructed")
  std::string filePath;      ///< Relative or resolved path to model asset
  InspectorMesh mesh;        ///< Geometry container
  bool visible = true;       ///< Independent visibility toggle
  size_t submeshCount = 1;   ///< Submesh partition count
  size_t materialCount = 1;  ///< Material slot count
};

/// @brief Decoded 15-channel FGPP OpenEXR AOV container.
struct FgppAovData {
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<float> radiance;           ///< 3 floats/px (DirectRadiance R, G, B)
  std::vector<float> depth;              ///< 1 float/px (CameraLinearDepth Z in meters)
  std::vector<float> normal;             ///< 3 floats/px (WorldNormal X, Y, Z)
  std::vector<float> motion;             ///< 2 floats/px (MotionVector X, Y)
  std::vector<float> baseColor;          ///< 3 floats/px (BaseColor R, G, B)
  std::vector<float> roughnessMetallic;  ///< 2 floats/px (Roughness, Metallic)
  std::vector<uint32_t> cryptomatte;     ///< 1 u32/px (Cryptomatte ID)
  bool hasData = false;
};

/// @brief Populate *outMesh* with the canonical unit cube (8 vertices, 12 triangles).
void buildDefaultCubeMesh(InspectorMesh& outMesh);

/// @brief Center and uniformly scale *vertices* into [-1, 1]^3.
void normalizeMeshToUnitCube(std::vector<float>& vertices) noexcept;

/// @brief Compute unit triangle face normals for *mesh*.
void computeFaceNormals(InspectorMesh& mesh);

/// @brief Load and normalize a Wavefront OBJ mesh from *objPath* via @aether//fs.
[[nodiscard]] bool loadObjMeshFromFile(std::string_view objPath, InspectorMesh& outMesh);

/// @brief Load and normalize a binary glTF 2.0 (.glb) mesh from *glbPath* via @aether//fs.
[[nodiscard]] bool loadGlbMeshFromFile(std::string_view glbPath, InspectorMesh& outMesh);

/// @brief Load a 15-channel FGPP OpenEXR AOV image via @aether//io.
[[nodiscard]] bool loadExrAovFromFile(std::string_view path, FgppAovData& outAov,
                                      std::vector<float>& outLegacyRgba, uint32_t& outWidth,
                                      uint32_t& outHeight);

/// @brief Export an RGBA8 framebuffer as a binary PPM (P6) image via @aether//fs.
[[nodiscard]] bool exportScreenshotPpmFile(std::string_view outputPath, const uint8_t* rgbaPixels,
                                           uint32_t width, uint32_t height);

}  // namespace synapse::inspector
