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

void normalizeMeshToUnitCube(std::vector<float>& vertices) noexcept {
  if (vertices.size() < 3u) return;

  float minB[3] = {1e9f, 1e9f, 1e9f};
  float maxB[3] = {-1e9f, -1e9f, -1e9f};
  for (size_t i = 0; i + 2 < vertices.size(); i += 3u) {
    for (size_t c = 0; c < 3u; ++c) {
      minB[c] = std::min(minB[c], vertices[i + c]);
      maxB[c] = std::max(maxB[c], vertices[i + c]);
    }
  }
  const float center[3] = {
      (minB[0] + maxB[0]) * 0.5f,
      (minB[1] + maxB[1]) * 0.5f,
      (minB[2] + maxB[2]) * 0.5f,
  };
  const float maxDim = std::max({maxB[0] - minB[0], maxB[1] - minB[1], maxB[2] - minB[2]});
  const float scale = maxDim > 1e-6f ? (2.0f / maxDim) : 1.0f;

  for (size_t i = 0; i + 2 < vertices.size(); i += 3u) {
    vertices[i + 0u] = (vertices[i + 0u] - center[0]) * scale;
    vertices[i + 1u] = (vertices[i + 1u] - center[1]) * scale;
    vertices[i + 2u] = (vertices[i + 2u] - center[2]) * scale;
  }
}

void computeFaceNormals(InspectorMesh& mesh) {
  mesh.faceNormals.clear();
  const size_t vertexCount = mesh.vertices.size();
  mesh.faceNormals.reserve(mesh.faces.size());

  for (size_t f = 0; f + 2 < mesh.faces.size(); f += 3u) {
    const uint32_t i0 = mesh.faces[f + 0u];
    const uint32_t i1 = mesh.faces[f + 1u];
    const uint32_t i2 = mesh.faces[f + 2u];
    if (static_cast<size_t>(i0) * 3u + 2u >= vertexCount ||
        static_cast<size_t>(i1) * 3u + 2u >= vertexCount ||
        static_cast<size_t>(i2) * 3u + 2u >= vertexCount) {
      mesh.faceNormals.push_back(0.0f);
      mesh.faceNormals.push_back(1.0f);
      mesh.faceNormals.push_back(0.0f);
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
    mesh.faceNormals.push_back(nx);
    mesh.faceNormals.push_back(ny);
    mesh.faceNormals.push_back(nz);
  }
}

void buildDefaultCubeMesh(InspectorMesh& outMesh) {
  outMesh.vertices = {
      -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f,
      -1.0f, -1.0f, 1.0f,  1.0f, -1.0f, 1.0f,  1.0f, 1.0f, 1.0f,  -1.0f, 1.0f, 1.0f,
  };
  outMesh.faces = {
      0, 2, 1, 0, 3, 2,  // Front (-Z)
      4, 5, 6, 4, 6, 7,  // Back (+Z)
      0, 1, 5, 0, 5, 4,  // Bottom (-Y)
      3, 6, 2, 3, 7, 6,  // Top (+Y)
      0, 4, 7, 0, 7, 3,  // Left (-X)
      1, 2, 6, 1, 6, 5,  // Right (+X)
  };
  outMesh.uvs.clear();
  outMesh.albedoColors.clear();
  computeFaceNormals(outMesh);
}

bool loadObjMeshFromFile(std::string_view objPath, InspectorMesh& outMesh) {
  auto sizeRes = aether::fs::getFileSize(objPath);
  if (sizeRes.isError()) return false;
  if (sizeRes.value() > kMaxObjSize) {
    std::cerr << "[inspector] OBJ file rejected (size=" << sizeRes.value()
              << ", limit=" << kMaxObjSize << "): " << objPath << "\n";
    return false;
  }

  auto textRes = aether::fs::readAllText(objPath);
  if (textRes.isError()) return false;

  std::vector<float> loadedVerts;
  std::vector<uint32_t> loadedFaces;
  std::istringstream stream(textRes.value());
  std::string line;

  while (std::getline(stream, line)) {
    if (line.size() < 2u) continue;
    if (line[0] == 'v' && line[1] == ' ') {
      std::istringstream iss(line.substr(2));
      float x = 0.0f, y = 0.0f, z = 0.0f;
      if (iss >> x >> y >> z) {
        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
          loadedVerts.push_back(x);
          loadedVerts.push_back(y);
          loadedVerts.push_back(z);
        } else {
          // Preserve OBJ vertex index order when encountering non-finite coordinates.
          loadedVerts.push_back(0.0f);
          loadedVerts.push_back(0.0f);
          loadedVerts.push_back(0.0f);
        }
      }
    } else if (line[0] == 'f' && line[1] == ' ') {
      std::istringstream iss(line.substr(2));
      std::vector<uint32_t> faceIndices;
      std::string token;
      const auto vertCount = static_cast<int64_t>(loadedVerts.size() / 3u);

      while (iss >> token) {
        char* endPtr = nullptr;
        const int64_t idx = std::strtoll(token.c_str(), &endPtr, 10);
        if (idx == 0) continue;

        uint32_t resolved = 0;
        if (idx > 0) {
          resolved = static_cast<uint32_t>(idx - 1);
        } else {
          const int64_t absIdx = vertCount + idx;
          if (absIdx < 0) continue;
          resolved = static_cast<uint32_t>(absIdx);
        }
        if (resolved >= static_cast<uint32_t>(vertCount)) continue;
        faceIndices.push_back(resolved);
      }

      if (faceIndices.size() >= 3u) {
        for (size_t i = 1u; i + 1u < faceIndices.size(); ++i) {
          loadedFaces.push_back(faceIndices[0]);
          loadedFaces.push_back(faceIndices[i]);
          loadedFaces.push_back(faceIndices[i + 1u]);
        }
      }
    }
  }

  if (loadedVerts.empty() || loadedFaces.empty()) return false;

  normalizeMeshToUnitCube(loadedVerts);
  outMesh.vertices = std::move(loadedVerts);
  outMesh.faces = std::move(loadedFaces);
  computeFaceNormals(outMesh);
  return true;
}

bool loadGlbMeshFromFile(std::string_view glbPath, InspectorMesh& outMesh) {
  auto sizeRes = aether::fs::getFileSize(glbPath);
  if (sizeRes.isError()) return false;
  const aether::u64 fileSize = sizeRes.value();
  if (fileSize < 12u) return false;
  if (fileSize > kMaxGlbSize) {
    std::cerr << "[inspector] GLB file exceeds 256 MiB limit: " << glbPath << "\n";
    return false;
  }

  auto bytesRes = aether::fs::readAllBytes(glbPath);
  if (bytesRes.isError()) return false;
  const std::vector<aether::u8>& buffer = bytesRes.value();
  if (buffer.size() < 12u) return false;

  const uint8_t* ptr = buffer.data();
  uint32_t magic = 0, version = 0, length = 0;
  std::memcpy(&magic, ptr, 4);
  std::memcpy(&version, ptr + 4, 4);
  std::memcpy(&length, ptr + 8, 4);

  if (magic != 0x46546C67u || version != 2u || length > static_cast<uint32_t>(buffer.size())) {
    return false;
  }

  std::string_view jsonChunk;
  std::span<const uint8_t> binChunk;

  size_t pos = 12u;
  while (pos + 8u <= buffer.size()) {
    uint32_t chunkLength = 0;
    uint32_t chunkType = 0;
    std::memcpy(&chunkLength, ptr + pos, 4);
    std::memcpy(&chunkType, ptr + pos + 4, 4);
    pos += 8u;

    if (pos + chunkLength > buffer.size()) break;

    if (chunkType == 0x4E4F534Au && jsonChunk.empty()) {
      jsonChunk = std::string_view(reinterpret_cast<const char*>(ptr + pos), chunkLength);
    } else if (chunkType == 0x004E4942u && binChunk.empty()) {
      binChunk = std::span<const uint8_t>(ptr + pos, chunkLength);
    }

    pos += (chunkLength + 3u) & ~3u;
  }

  if (jsonChunk.empty()) return false;

  auto docRes = aether::json::JsonDocument::parse(jsonChunk);
  if (docRes.isError()) return false;
  const auto& root = docRes.value().root();
  if (!root.isObject()) return false;

  const auto accessors = root["accessors"];
  const auto bufferViews = root["bufferViews"];
  const auto meshes = root["meshes"];

  if (!accessors.isArray() || !bufferViews.isArray() || !meshes.isArray() || meshes.size() == 0u) {
    return false;
  }

  std::vector<float> loadedVerts;
  std::vector<uint32_t> loadedFaces;

  for (size_t m = 0; m < meshes.size(); ++m) {
    const auto mesh = meshes[m];
    if (!mesh.isObject()) continue;
    const auto prims = mesh["primitives"];
    if (!prims.isArray()) continue;

    for (size_t p = 0; p < prims.size(); ++p) {
      const auto prim = prims[p];
      if (!prim.isObject()) continue;

      if (prim["mode"].getIntOr(4) != 4) continue;

      const auto attrs = prim["attributes"];
      if (!attrs.isObject() || !attrs.hasKey("POSITION")) continue;

      const int64_t rawPosAccIdx = attrs["POSITION"].getIntOr(-1);
      if (rawPosAccIdx < 0) continue;
      const uint32_t posAccIdx = static_cast<uint32_t>(rawPosAccIdx);
      if (posAccIdx >= accessors.size()) continue;

      const auto posAcc = accessors[posAccIdx];
      if (!posAcc.isObject() || posAcc["type"].getStringOr("") != "VEC3") continue;

      const int64_t rawPosCount = posAcc["count"].getIntOr(0);
      const int64_t rawPosCompType = posAcc["componentType"].getIntOr(0);
      const int64_t rawPosViewIdx = posAcc["bufferView"].getIntOr(-1);
      const int64_t rawPosAccOffset = posAcc["byteOffset"].getIntOr(0);

      if (rawPosCount <= 0 || rawPosCompType < 0 || rawPosViewIdx < 0 || rawPosAccOffset < 0) {
        continue;
      }

      const size_t currentVerts = loadedVerts.size() / 3u;
      if (static_cast<uint64_t>(rawPosCount) > kMaxMeshVertices ||
          static_cast<uint64_t>(rawPosCount) > (kMaxMeshVertices - currentVerts)) {
        std::cerr << "[inspector] GLB vertex count exceeds 16M limit: " << rawPosCount << "\n";
        continue;
      }

      const uint32_t posCount = static_cast<uint32_t>(rawPosCount);
      const uint32_t posCompType = static_cast<uint32_t>(rawPosCompType);
      const uint32_t posViewIdx = static_cast<uint32_t>(rawPosViewIdx);
      const size_t posAccOffset = static_cast<size_t>(rawPosAccOffset);

      if (posCompType != 5126u || posViewIdx >= bufferViews.size()) continue;

      const auto posView = bufferViews[posViewIdx];
      if (!posView.isObject()) continue;

      const int64_t rawPosViewOffset = posView["byteOffset"].getIntOr(0);
      const int64_t rawPosViewByteLength = posView["byteLength"].getIntOr(0);
      if (rawPosViewOffset < 0 || rawPosViewByteLength <= 0) continue;

      const size_t posViewOffset = static_cast<size_t>(rawPosViewOffset);
      const size_t posViewByteLength = static_cast<size_t>(rawPosViewByteLength);

      if (posViewOffset > binChunk.size() || posViewByteLength > binChunk.size() - posViewOffset) {
        continue;
      }
      if (posAccOffset > posViewByteLength) continue;
      const size_t posByteOffset = posViewOffset + posAccOffset;

      const int64_t rawByteStride = posView["byteStride"].getIntOr(0);
      if (rawByteStride < 0) continue;
      const size_t byteStride =
          (rawByteStride > 0) ? static_cast<size_t>(rawByteStride) : (3u * sizeof(float));
      if (byteStride < 3u * sizeof(float)) continue;

      const size_t lastStrideBytes =
          (posCount > 1u) ? (static_cast<size_t>(posCount - 1u) * byteStride) : 0u;
      if (lastStrideBytes > posViewByteLength - posAccOffset ||
          (3u * sizeof(float)) > (posViewByteLength - posAccOffset - lastStrideBytes)) {
        continue;
      }

      const uint32_t baseVertex = static_cast<uint32_t>(loadedVerts.size() / 3u);
      bool vertsOk = true;
      for (size_t vi = 0; vi < posCount; ++vi) {
        if (byteStride != 0u && vi > (binChunk.size() / byteStride)) {
          vertsOk = false;
          break;
        }
        const size_t strideOffset = vi * byteStride;
        if (strideOffset > binChunk.size() || posByteOffset > binChunk.size() - strideOffset) {
          vertsOk = false;
          break;
        }
        const size_t srcOffset = posByteOffset + strideOffset;
        if (srcOffset + 3u * sizeof(float) > binChunk.size()) {
          vertsOk = false;
          break;
        }
        float vx = 0.0f, vy = 0.0f, vz = 0.0f;
        std::memcpy(&vx, binChunk.data() + srcOffset + 0u, sizeof(float));
        std::memcpy(&vy, binChunk.data() + srcOffset + sizeof(float), sizeof(float));
        std::memcpy(&vz, binChunk.data() + srcOffset + 2u * sizeof(float), sizeof(float));
        if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) {
          vertsOk = false;
          break;
        }
        loadedVerts.push_back(vx);
        loadedVerts.push_back(vy);
        loadedVerts.push_back(vz);
      }
      if (!vertsOk) {
        loadedVerts.resize(static_cast<size_t>(baseVertex) * 3u);
        continue;
      }

      if (prim.hasKey("indices")) {
        const int64_t rawIdxAccIdx = prim["indices"].getIntOr(-1);
        if (rawIdxAccIdx < 0) continue;
        const uint32_t idxAccIdx = static_cast<uint32_t>(rawIdxAccIdx);
        if (idxAccIdx >= accessors.size()) continue;
        const auto idxAcc = accessors[idxAccIdx];

        const int64_t rawIdxCount = idxAcc["count"].getIntOr(0);
        const int64_t rawIdxCompType = idxAcc["componentType"].getIntOr(0);
        const int64_t rawIdxViewIdx = idxAcc["bufferView"].getIntOr(-1);
        const int64_t rawIdxAccOffset = idxAcc["byteOffset"].getIntOr(0);

        if (rawIdxCount <= 0 || rawIdxCompType < 0 || rawIdxViewIdx < 0 || rawIdxAccOffset < 0) {
          continue;
        }

        if (static_cast<uint64_t>(rawIdxCount) > kMaxMeshIndices ||
            static_cast<uint64_t>(rawIdxCount) > (kMaxMeshIndices - loadedFaces.size())) {
          std::cerr << "[inspector] GLB index count exceeds 48M limit: " << rawIdxCount << "\n";
          continue;
        }

        const uint32_t idxCount = static_cast<uint32_t>(rawIdxCount);
        const uint32_t idxCompType = static_cast<uint32_t>(rawIdxCompType);
        const uint32_t idxViewIdx = static_cast<uint32_t>(rawIdxViewIdx);
        const size_t idxAccOffset = static_cast<size_t>(rawIdxAccOffset);
        if (idxViewIdx >= bufferViews.size()) continue;

        const auto idxView = bufferViews[idxViewIdx];
        const int64_t rawIdxViewOffset = idxView["byteOffset"].getIntOr(0);
        const int64_t rawIdxViewByteLength = idxView["byteLength"].getIntOr(0);
        if (rawIdxViewOffset < 0 || rawIdxViewByteLength <= 0) continue;
        const size_t idxViewOffset = static_cast<size_t>(rawIdxViewOffset);
        const size_t idxViewByteLength = static_cast<size_t>(rawIdxViewByteLength);

        if (idxViewOffset > binChunk.size() || idxViewByteLength > binChunk.size() - idxViewOffset) {
          continue;
        }
        if (idxAccOffset > idxViewByteLength) continue;
        const size_t idxByteOffset = idxViewOffset + idxAccOffset;
        const size_t idxViewRemaining = idxViewByteLength - idxAccOffset;

        if (idxCompType == 5121u) {
          const size_t totalIdxBytes = static_cast<size_t>(idxCount);
          if (totalIdxBytes > idxViewRemaining) continue;
          const uint8_t* idxData = binChunk.data() + idxByteOffset;
          for (size_t i = 0; i + 2u < idxCount; i += 3u) {
            if (idxData[i] < posCount && idxData[i + 1u] < posCount &&
                idxData[i + 2u] < posCount) {
              loadedFaces.push_back(baseVertex + idxData[i]);
              loadedFaces.push_back(baseVertex + idxData[i + 1u]);
              loadedFaces.push_back(baseVertex + idxData[i + 2u]);
            }
          }
        } else if (idxCompType == 5123u) {
          const size_t totalIdxBytes = static_cast<size_t>(idxCount) * sizeof(uint16_t);
          if (totalIdxBytes > idxViewRemaining) continue;
          for (size_t i = 0; i + 2u < idxCount; i += 3u) {
            uint16_t idx0 = 0, idx1 = 0, idx2 = 0;
            std::memcpy(&idx0, binChunk.data() + idxByteOffset + i * 2u, sizeof(uint16_t));
            std::memcpy(&idx1, binChunk.data() + idxByteOffset + (i + 1u) * 2u, sizeof(uint16_t));
            std::memcpy(&idx2, binChunk.data() + idxByteOffset + (i + 2u) * 2u, sizeof(uint16_t));
            if (idx0 < posCount && idx1 < posCount && idx2 < posCount) {
              loadedFaces.push_back(baseVertex + idx0);
              loadedFaces.push_back(baseVertex + idx1);
              loadedFaces.push_back(baseVertex + idx2);
            }
          }
        } else if (idxCompType == 5125u) {
          const size_t totalIdxBytes = static_cast<size_t>(idxCount) * sizeof(uint32_t);
          if (totalIdxBytes > idxViewRemaining) continue;
          for (size_t i = 0; i + 2u < idxCount; i += 3u) {
            uint32_t idx0 = 0, idx1 = 0, idx2 = 0;
            std::memcpy(&idx0, binChunk.data() + idxByteOffset + i * 4u, sizeof(uint32_t));
            std::memcpy(&idx1, binChunk.data() + idxByteOffset + (i + 1u) * 4u, sizeof(uint32_t));
            std::memcpy(&idx2, binChunk.data() + idxByteOffset + (i + 2u) * 4u, sizeof(uint32_t));
            if (idx0 < posCount && idx1 < posCount && idx2 < posCount) {
              loadedFaces.push_back(baseVertex + idx0);
              loadedFaces.push_back(baseVertex + idx1);
              loadedFaces.push_back(baseVertex + idx2);
            }
          }
        }
      } else {
        for (uint32_t i = 0; i + 2u < posCount; i += 3u) {
          loadedFaces.push_back(baseVertex + i);
          loadedFaces.push_back(baseVertex + i + 1u);
          loadedFaces.push_back(baseVertex + i + 2u);
        }
      }
    }
  }

  if (loadedVerts.empty() || loadedFaces.empty()) return false;

  normalizeMeshToUnitCube(loadedVerts);
  outMesh.vertices = std::move(loadedVerts);
  outMesh.faces = std::move(loadedFaces);
  computeFaceNormals(outMesh);
  return true;
}

bool loadExrAovFromFile(std::string_view path, FgppAovData& outAov,
                        std::vector<float>& outLegacyRgba, uint32_t& outWidth,
                        uint32_t& outHeight) {
  auto result = aether::io::ExrIO::loadExr(std::string(path));
  if (result.isError()) {
    std::cerr << "[inspector] EXR load error: " << result.error() << "\n";
    return false;
  }

  const auto& img = result.value();
  if (img.width == 0u || img.height == 0u) return false;

  const size_t pixelCount = static_cast<size_t>(img.width) * img.height;

  auto extractFloat = [&](const std::string& chName) -> std::vector<float> {
    const auto* ch = img.findChannel(chName);
    if (!ch) return {};
    std::vector<float> out(pixelCount);
    if (ch->pixelType == aether::io::ExrPixelType::Float) {
      const float* src = ch->asFloat();
      if (src) std::memcpy(out.data(), src, pixelCount * sizeof(float));
    } else if (ch->pixelType == aether::io::ExrPixelType::Half) {
      const uint16_t* src = ch->asHalf();
      if (src) {
        for (size_t i = 0; i < pixelCount; ++i) {
          out[i] = aether::io::float16ToFloat32(src[i]);
        }
      }
    }
    return out;
  };

  auto extractUint32 = [&](const std::string& chName) -> std::vector<uint32_t> {
    const auto* ch = img.findChannel(chName);
    if (!ch || ch->pixelType != aether::io::ExrPixelType::Uint32) return {};
    std::vector<uint32_t> out(pixelCount);
    const uint32_t* src = ch->asUint32();
    if (src) std::memcpy(out.data(), src, pixelCount * sizeof(uint32_t));
    return out;
  };

  outAov = FgppAovData{};
  outAov.width = img.width;
  outAov.height = img.height;

  auto radR = extractFloat("DirectRadiance.R");
  auto radG = extractFloat("DirectRadiance.G");
  auto radB = extractFloat("DirectRadiance.B");
  if (!radR.empty() && !radG.empty() && !radB.empty()) {
    outAov.radiance.resize(pixelCount * 3u);
    for (size_t i = 0; i < pixelCount; ++i) {
      outAov.radiance[i * 3u + 0u] = radR[i];
      outAov.radiance[i * 3u + 1u] = radG[i];
      outAov.radiance[i * 3u + 2u] = radB[i];
    }
  }

  outAov.depth = extractFloat("CameraLinearDepth.Z");

  auto normX = extractFloat("WorldNormal.X");
  auto normY = extractFloat("WorldNormal.Y");
  auto normZ = extractFloat("WorldNormal.Z");
  if (!normX.empty() && !normY.empty() && !normZ.empty()) {
    outAov.normal.resize(pixelCount * 3u);
    for (size_t i = 0; i < pixelCount; ++i) {
      outAov.normal[i * 3u + 0u] = normX[i];
      outAov.normal[i * 3u + 1u] = normY[i];
      outAov.normal[i * 3u + 2u] = normZ[i];
    }
  }

  auto motX = extractFloat("MotionVector.X");
  auto motY = extractFloat("MotionVector.Y");
  if (!motX.empty() && !motY.empty()) {
    outAov.motion.resize(pixelCount * 2u);
    for (size_t i = 0; i < pixelCount; ++i) {
      outAov.motion[i * 2u + 0u] = motX[i];
      outAov.motion[i * 2u + 1u] = motY[i];
    }
  }

  auto bcR = extractFloat("BaseColor.R");
  auto bcG = extractFloat("BaseColor.G");
  auto bcB = extractFloat("BaseColor.B");
  if (!bcR.empty() && !bcG.empty() && !bcB.empty()) {
    outAov.baseColor.resize(pixelCount * 3u);
    for (size_t i = 0; i < pixelCount; ++i) {
      outAov.baseColor[i * 3u + 0u] = bcR[i];
      outAov.baseColor[i * 3u + 1u] = bcG[i];
      outAov.baseColor[i * 3u + 2u] = bcB[i];
    }
  }

  auto rmR = extractFloat("RoughnessMetallic.R");
  auto rmG = extractFloat("RoughnessMetallic.G");
  if (!rmR.empty() && !rmG.empty()) {
    outAov.roughnessMetallic.resize(pixelCount * 2u);
    for (size_t i = 0; i < pixelCount; ++i) {
      outAov.roughnessMetallic[i * 2u + 0u] = rmR[i];
      outAov.roughnessMetallic[i * 2u + 1u] = rmG[i];
    }
  }

  outAov.cryptomatte = extractUint32("Cryptomatte.ID");
  outAov.hasData = !outAov.radiance.empty() || !outAov.depth.empty();

  if (!radR.empty()) {
    outLegacyRgba.resize(pixelCount * 4u);
    for (size_t i = 0; i < pixelCount; ++i) {
      outLegacyRgba[i * 4u + 0u] = radR[i];
      outLegacyRgba[i * 4u + 1u] = !radG.empty() ? radG[i] : 0.0f;
      outLegacyRgba[i * 4u + 2u] = !radB.empty() ? radB[i] : 0.0f;
      outLegacyRgba[i * 4u + 3u] = 1.0f;
    }
    outWidth = img.width;
    outHeight = img.height;
  }

  std::cerr << "[inspector] Loaded EXR AOV: " << path << " (" << img.width << "x" << img.height
            << ", " << img.channels.size() << " channels)\n";
  return true;
}

bool exportScreenshotPpmFile(std::string_view outputPath, const uint8_t* rgbaPixels, uint32_t width,
                             uint32_t height) {
  if (outputPath.empty() || !rgbaPixels || width == 0u || height == 0u) return false;

  auto streamRes = aether::fs::NativeFileStream::open(outputPath, aether::fs::FileMode::Write);
  if (streamRes.isError()) return false;
  auto& stream = streamRes.value();

  const std::string header =
      "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
  if (stream.write(aether::ByteSpan(reinterpret_cast<const aether::u8*>(header.data()),
                                    header.size()))
          .isError()) {
    stream.close();
    return false;
  }

  std::vector<uint8_t> rgbRow(static_cast<size_t>(width) * 3u);
  for (uint32_t y = 0; y < height; ++y) {
    for (uint32_t x = 0; x < width; ++x) {
      const size_t srcOff = (static_cast<size_t>(y) * width + x) * 4u;
      const size_t dstOff = static_cast<size_t>(x) * 3u;
      rgbRow[dstOff + 0u] = rgbaPixels[srcOff + 0u];
      rgbRow[dstOff + 1u] = rgbaPixels[srcOff + 1u];
      rgbRow[dstOff + 2u] = rgbaPixels[srcOff + 2u];
    }
    if (stream.write(aether::ByteSpan(rgbRow.data(), rgbRow.size())).isError()) {
      stream.close();
      return false;
    }
  }
  const bool flushed = stream.flush().isOk();
  stream.close();
  return flushed;
}

}  // namespace synapse::inspector
