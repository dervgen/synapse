/// @file inspector_app.cc
/// @brief Implementation of Data Inspector native application.

#include "inspector_app.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <aether/fs/file_utils.h>
#include <aether/fs/filesystem.h>
#include <aether/io/exr_io.h>
#include <aether/json.h>
#include <aether/pal/console.h>

#ifdef SYNAPSE_HAS_TINYEXR
#include "tinyexr.h"
#endif

namespace synapse::inspector {

namespace {

std::string_view jsonStringOr(const aether::json::JsonValue& val, std::string_view key,
                              std::string_view fallback = "") noexcept {
  if (!val.isObject() || !val.hasKey(key)) return fallback;
  const auto child = val[key];
  if (!child.isString()) return fallback;
  return child.getStringOr(fallback);
}

double jsonNumberOr(const aether::json::JsonValue& val, std::string_view key,
                    double fallback = 0.0) noexcept {
  if (!val.isObject() || !val.hasKey(key)) return fallback;
  const auto child = val[key];
  if (!child.isNumber()) return fallback;
  return child.getRealOr(fallback);
}

bool jsonBoolOr(const aether::json::JsonValue& val, std::string_view key,
                bool fallback = false) noexcept {
  if (!val.isObject() || !val.hasKey(key)) return fallback;
  const auto child = val[key];
  if (!child.isBool()) return fallback;
  return child.getBoolOr(fallback);
}

}  // namespace

struct StdinQueueState {
  std::mutex mtx;
  std::vector<std::string> lines;
  std::atomic<bool> eof{false};
  std::atomic<bool> stop{false};
};

InspectorApp::InspectorApp(InspectorConfig config)
    : config_(std::move(config)), stdin_state_(std::make_shared<StdinQueueState>()) {
  initDefaultMesh();
}

InspectorApp::~InspectorApp() {
  requestQuit();
  if (stdin_state_) {
    stdin_state_->stop.store(true, std::memory_order_release);
  }
  if (stdin_thread_.joinable()) {
    stdin_thread_.join();
  }
  shm_.close();
}

void InspectorApp::initDefaultMesh() {
  // Canonical 3D cube (8 vertices, 12 triangles)
  mesh_.vertices = {
      -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f,
      -1.0f, -1.0f, 1.0f,  1.0f, -1.0f, 1.0f,  1.0f, 1.0f, 1.0f,  -1.0f, 1.0f, 1.0f,
  };
  mesh_.faces = {
      0, 2, 1, 0, 3, 2,  // Front (-Z)
      4, 5, 6, 4, 6, 7,  // Back (+Z)
      0, 1, 5, 0, 5, 4,  // Bottom (-Y)
      3, 6, 2, 3, 7, 6,  // Top (+Y)
      0, 4, 7, 0, 7, 3,  // Left (-X)
      1, 2, 6, 1, 6, 5,  // Right (+X)
  };
  mesh_.faceNormals.clear();
  for (size_t f = 0; f < mesh_.faces.size(); f += 3) {
    const uint32_t i0 = mesh_.faces[f + 0];
    const uint32_t i1 = mesh_.faces[f + 1];
    const uint32_t i2 = mesh_.faces[f + 2];
    const float v0x = mesh_.vertices[i0 * 3 + 0];
    const float v0y = mesh_.vertices[i0 * 3 + 1];
    const float v0z = mesh_.vertices[i0 * 3 + 2];
    const float e1x = mesh_.vertices[i1 * 3 + 0] - v0x;
    const float e1y = mesh_.vertices[i1 * 3 + 1] - v0y;
    const float e1z = mesh_.vertices[i1 * 3 + 2] - v0z;
    const float e2x = mesh_.vertices[i2 * 3 + 0] - v0x;
    const float e2y = mesh_.vertices[i2 * 3 + 1] - v0y;
    const float e2z = mesh_.vertices[i2 * 3 + 2] - v0z;
    float nx = e1y * e2z - e1z * e2y;
    float ny = e1z * e2x - e1x * e2z;
    float nz = e1x * e2y - e1y * e2x;
    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1e-6f) {
      nx /= len;
      ny /= len;
      nz /= len;
    }
    mesh_.faceNormals.push_back(nx);
    mesh_.faceNormals.push_back(ny);
    mesh_.faceNormals.push_back(nz);
  }
  has_custom_mesh_ = false;
  entities_.clear();
  fgpp_aov_ = FgppAovData{};
}

bool InspectorApp::loadObjMesh(std::string_view objPath, InspectorMesh& outMesh) {
  const std::string pathStr(objPath);

  // OBJ file size limit: reject files exceeding 128 MiB to prevent OOM.
  constexpr size_t kMaxObjSize = 128u * 1024u * 1024u;  // 128 MiB
  std::error_code ec;
  const auto fileSize = std::filesystem::file_size(std::filesystem::path(pathStr), ec);
  if (ec || fileSize > kMaxObjSize) {
    std::cerr << "[inspector] OBJ file rejected (size=" << fileSize << ", limit=" << kMaxObjSize
              << "): " << pathStr << "\n";
    return false;
  }

  std::ifstream ifs(pathStr);
  if (!ifs.is_open()) return false;

  std::vector<float> loadedVerts;
  std::vector<uint32_t> loadedFaces;
  std::string line;

  while (std::getline(ifs, line)) {
    if (line.size() < 2) continue;
    if (line[0] == 'v' && line[1] == ' ') {
      std::istringstream iss(line.substr(2));
      float x = 0.0f, y = 0.0f, z = 0.0f;
      if (iss >> x >> y >> z) {
        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
          loadedVerts.push_back(x);
          loadedVerts.push_back(y);
          loadedVerts.push_back(z);
        } else {
          // Keep non-finite vertex placeholder at (0,0,0) to preserve index stability.
          loadedVerts.push_back(0.0f);
          loadedVerts.push_back(0.0f);
          loadedVerts.push_back(0.0f);
        }
      }
    } else if (line[0] == 'f' && line[1] == ' ') {
      std::istringstream iss(line.substr(2));
      std::vector<uint32_t> faceIndices;
      std::string token;
      const auto vertCount = static_cast<int64_t>(loadedVerts.size() / 3);

      while (iss >> token) {
        char* endPtr = nullptr;
        int64_t idx = std::strtoll(token.c_str(), &endPtr, 10);
        if (idx == 0) continue;  // invalid OBJ index

        uint32_t resolved = 0;
        if (idx > 0) {
          resolved = static_cast<uint32_t>(idx - 1);
        } else {
          // Negative relative index: -1 = last vertex, etc.
          int64_t absIdx = vertCount + idx;
          if (absIdx < 0) continue;  // out of range
          resolved = static_cast<uint32_t>(absIdx);
        }

        // Drop out-of-bounds indices
        if (resolved >= static_cast<uint32_t>(vertCount)) continue;

        faceIndices.push_back(resolved);
      }

      // Fan-triangulate: works for triangles, quads, and N-gons
      if (faceIndices.size() >= 3) {
        for (size_t i = 1; i + 1 < faceIndices.size(); ++i) {
          loadedFaces.push_back(faceIndices[0]);
          loadedFaces.push_back(faceIndices[i]);
          loadedFaces.push_back(faceIndices[i + 1]);
        }
      }
    }
  }

  if (loadedVerts.empty() || loadedFaces.empty()) return false;

  // Center and normalize loaded mesh
  float minB[3] = {1e9f, 1e9f, 1e9f};
  float maxB[3] = {-1e9f, -1e9f, -1e9f};
  for (size_t i = 0; i < loadedVerts.size(); i += 3) {
    for (size_t c = 0; c < 3; ++c) {
      minB[c] = std::min(minB[c], loadedVerts[i + c]);
      maxB[c] = std::max(maxB[c], loadedVerts[i + c]);
    }
  }
  const float center[3] = {
      (minB[0] + maxB[0]) * 0.5f,
      (minB[1] + maxB[1]) * 0.5f,
      (minB[2] + maxB[2]) * 0.5f,
  };
  const float maxDim = std::max({maxB[0] - minB[0], maxB[1] - minB[1], maxB[2] - minB[2]});
  const float scale = maxDim > 1e-6f ? (2.0f / maxDim) : 1.0f;

  for (size_t i = 0; i < loadedVerts.size(); i += 3) {
    loadedVerts[i + 0] = (loadedVerts[i + 0] - center[0]) * scale;
    loadedVerts[i + 1] = (loadedVerts[i + 1] - center[1]) * scale;
    loadedVerts[i + 2] = (loadedVerts[i + 2] - center[2]) * scale;
  }

  outMesh.vertices = std::move(loadedVerts);
  outMesh.faces = std::move(loadedFaces);
  outMesh.faceNormals.clear();

  const auto vertexCount = outMesh.vertices.size();
  for (size_t f = 0; f < outMesh.faces.size(); f += 3) {
    const uint32_t i0 = outMesh.faces[f + 0];
    const uint32_t i1 = outMesh.faces[f + 1];
    const uint32_t i2 = outMesh.faces[f + 2];
    if (i0 * 3 + 2 >= vertexCount || i1 * 3 + 2 >= vertexCount || i2 * 3 + 2 >= vertexCount) {
      outMesh.faceNormals.push_back(0.0f);
      outMesh.faceNormals.push_back(1.0f);
      outMesh.faceNormals.push_back(0.0f);
      continue;
    }
    const float v0x = outMesh.vertices[i0 * 3 + 0];
    const float v0y = outMesh.vertices[i0 * 3 + 1];
    const float v0z = outMesh.vertices[i0 * 3 + 2];
    const float e1x = outMesh.vertices[i1 * 3 + 0] - v0x;
    const float e1y = outMesh.vertices[i1 * 3 + 1] - v0y;
    const float e1z = outMesh.vertices[i1 * 3 + 2] - v0z;
    const float e2x = outMesh.vertices[i2 * 3 + 0] - v0x;
    const float e2y = outMesh.vertices[i2 * 3 + 1] - v0y;
    const float e2z = outMesh.vertices[i2 * 3 + 2] - v0z;
    float nx = e1y * e2z - e1z * e2y;
    float ny = e1z * e2x - e1x * e2z;
    float nz = e1x * e2y - e1y * e2x;
    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1e-6f) {
      nx /= len;
      ny /= len;
      nz /= len;
    }
    outMesh.faceNormals.push_back(nx);
    outMesh.faceNormals.push_back(ny);
    outMesh.faceNormals.push_back(nz);
  }

  has_custom_mesh_ = true;
  return true;
}

bool InspectorApp::loadGlbMesh(std::string_view glbPath, InspectorMesh& outMesh) {
  // --- Overflow safety constants ---
  // Maximum allowed mesh element counts to prevent integer overflow in byte calculations.
  constexpr size_t kMaxMeshVertices = 16u * 1024u * 1024u;  // 16M vertices
  constexpr size_t kMaxMeshIndices = 48u * 1024u * 1024u;   // 48M indices

  const std::string pathStr(glbPath);
  std::ifstream ifs(pathStr, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) return false;

  const std::streamsize fileSize = ifs.tellg();
  if (fileSize < 12) return false;

  // GLB file size limit: reject files exceeding 256 MiB to prevent heap overflow.
  constexpr size_t kMaxGlbSize = 256u * 1024u * 1024u;  // 256 MiB
  if (static_cast<size_t>(fileSize) > kMaxGlbSize) {
    std::cerr << "[inspector] GLB file exceeds 256 MiB limit: " << pathStr << "\n";
    return false;
  }

  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> buffer(static_cast<size_t>(fileSize));
  if (!ifs.read(reinterpret_cast<char*>(buffer.data()), fileSize)) {
    return false;
  }

  const uint8_t* ptr = buffer.data();
  uint32_t magic = 0, version = 0, length = 0;
  std::memcpy(&magic, ptr, 4);
  std::memcpy(&version, ptr + 4, 4);
  std::memcpy(&length, ptr + 8, 4);

  // glTF binary format magic: 0x46546C67 ("glTF")
  if (magic != 0x46546C67u || version != 2u || length > static_cast<uint32_t>(fileSize)) {
    return false;
  }

  std::string_view jsonChunk;
  std::span<const uint8_t> binChunk;

  size_t pos = 12;
  while (pos + 8 <= buffer.size()) {
    uint32_t chunkLength = 0;
    uint32_t chunkType = 0;
    std::memcpy(&chunkLength, ptr + pos, 4);
    std::memcpy(&chunkType, ptr + pos + 4, 4);
    pos += 8;

    if (pos + chunkLength > buffer.size()) break;

    if (chunkType == 0x4E4F534Au && jsonChunk.empty()) {  // "JSON"
      jsonChunk = std::string_view(reinterpret_cast<const char*>(ptr + pos), chunkLength);
    } else if (chunkType == 0x004E4942u && binChunk.empty()) {  // "BIN\0"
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

  if (!accessors.isArray() || !bufferViews.isArray() || !meshes.isArray() || meshes.size() == 0) {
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

      // Validate primitive mode: only TRIANGLES (4) is supported.
      const int64_t rawMode = prim["mode"].getIntOr(4);
      if (rawMode != 4) continue;

      const auto attrs = prim["attributes"];
      if (!attrs.isObject() || !attrs.hasKey("POSITION")) continue;

      const int64_t rawPosAccIdx = attrs["POSITION"].getIntOr(-1);
      if (rawPosAccIdx < 0) continue;
      const uint32_t posAccIdx = static_cast<uint32_t>(rawPosAccIdx);
      if (posAccIdx >= accessors.size()) continue;

      const auto posAcc = accessors[posAccIdx];
      if (!posAcc.isObject()) continue;

      // Validate accessor type: POSITION must be VEC3.
      const std::string_view posType = posAcc["type"].getStringOr("");
      if (posType != "VEC3") continue;

      // Signed int64_t pre-validation for all accessor numeric fields.
      const int64_t rawPosCount = posAcc["count"].getIntOr(0);
      const int64_t rawPosCompType = posAcc["componentType"].getIntOr(0);
      const int64_t rawPosViewIdx = posAcc["bufferView"].getIntOr(-1);
      const int64_t rawPosAccOffset = posAcc["byteOffset"].getIntOr(0);

      if (rawPosCount <= 0 || rawPosCompType < 0 || rawPosViewIdx < 0 || rawPosAccOffset < 0)
        continue;

      // Overflow-safe upper bound check (per-primitive AND cumulative across meshes).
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

      // POSITION must be FLOAT (5126)
      if (posCompType != 5126u || posViewIdx >= bufferViews.size()) continue;

      const auto posView = bufferViews[posViewIdx];
      if (!posView.isObject()) continue;

      const int64_t rawPosViewOffset = posView["byteOffset"].getIntOr(0);
      const int64_t rawPosViewByteLength = posView["byteLength"].getIntOr(0);
      if (rawPosViewOffset < 0 || rawPosViewByteLength <= 0) continue;

      const size_t posViewOffset = static_cast<size_t>(rawPosViewOffset);
      const size_t posViewByteLength = static_cast<size_t>(rawPosViewByteLength);

      // Enforce bufferView bounds against binChunk AND accessor bounds against
      // bufferView.byteLength
      if (posViewOffset > binChunk.size() || posViewByteLength > binChunk.size() - posViewOffset) {
        continue;
      }
      if (posAccOffset > posViewByteLength) continue;
      const size_t posByteOffset = posViewOffset + posAccOffset;

      // Parse byteStride for interleaved vertex buffers (0 means tightly packed).
      const int64_t rawByteStride = posView["byteStride"].getIntOr(0);
      if (rawByteStride < 0) continue;  // Reject negative byteStride
      const size_t byteStride =
          (rawByteStride > 0) ? static_cast<size_t>(rawByteStride) : (3u * sizeof(float));
      if (byteStride < 3u * sizeof(float)) continue;  // stride too small for VEC3

      // Enforce full strided extent stays within bufferView.byteLength
      const size_t lastStrideBytes =
          (posCount > 1u) ? (static_cast<size_t>(posCount - 1u) * byteStride) : 0u;
      if (lastStrideBytes > posViewByteLength - posAccOffset ||
          (3u * sizeof(float)) > (posViewByteLength - posAccOffset - lastStrideBytes)) {
        continue;
      }

      const uint32_t baseVertex = static_cast<uint32_t>(loadedVerts.size() / 3);

      // Use std::memcpy instead of reinterpret_cast to avoid alignment UB on ARM64.
      bool vertsOk = true;
      for (size_t vi = 0; vi < posCount; ++vi) {
        // Overflow-safe multiplication: vi * byteStride
        if (byteStride != 0 && vi > (binChunk.size() / byteStride)) {
          vertsOk = false;
          break;
        }
        const size_t strideOffset = vi * byteStride;
        // Overflow-safe addition: posByteOffset + strideOffset
        if (strideOffset > binChunk.size() || posByteOffset > binChunk.size() - strideOffset) {
          vertsOk = false;
          break;
        }
        const size_t srcOffset = posByteOffset + strideOffset;
        if (srcOffset + 3u * sizeof(float) > binChunk.size()) {
          vertsOk = false;
          break;
        }
        float vx, vy, vz;
        std::memcpy(&vx, binChunk.data() + srcOffset + 0, sizeof(float));
        std::memcpy(&vy, binChunk.data() + srcOffset + sizeof(float), sizeof(float));
        std::memcpy(&vz, binChunk.data() + srcOffset + 2 * sizeof(float), sizeof(float));
        if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) {
          vertsOk = false;
          break;
        }
        loadedVerts.push_back(vx);
        loadedVerts.push_back(vy);
        loadedVerts.push_back(vz);
      }
      if (!vertsOk) {
        // Rollback partial vertex data for this primitive.
        loadedVerts.resize(static_cast<size_t>(baseVertex) * 3u);
        continue;
      }

      // Load indices if present
      if (prim.hasKey("indices")) {
        const int64_t rawIdxAccIdx = prim["indices"].getIntOr(-1);
        if (rawIdxAccIdx < 0) continue;
        const uint32_t idxAccIdx = static_cast<uint32_t>(rawIdxAccIdx);
        if (idxAccIdx < accessors.size()) {
          const auto idxAcc = accessors[idxAccIdx];

          // Signed pre-validation for index accessor fields.
          const int64_t rawIdxCount = idxAcc["count"].getIntOr(0);
          const int64_t rawIdxCompType = idxAcc["componentType"].getIntOr(0);
          const int64_t rawIdxViewIdx = idxAcc["bufferView"].getIntOr(-1);
          const int64_t rawIdxAccOffset = idxAcc["byteOffset"].getIntOr(0);

          if (rawIdxCount <= 0 || rawIdxCompType < 0 || rawIdxViewIdx < 0 || rawIdxAccOffset < 0)
            continue;

          // Overflow-safe upper bound check (per-primitive AND cumulative).
          if (static_cast<uint64_t>(rawIdxCount) > kMaxMeshIndices ||
              static_cast<uint64_t>(rawIdxCount) > (kMaxMeshIndices - loadedFaces.size())) {
            std::cerr << "[inspector] GLB index count exceeds 48M limit: " << rawIdxCount << "\n";
            continue;
          }

          const uint32_t idxCount = static_cast<uint32_t>(rawIdxCount);
          const uint32_t idxCompType = static_cast<uint32_t>(rawIdxCompType);
          const uint32_t idxViewIdx = static_cast<uint32_t>(rawIdxViewIdx);
          const size_t idxAccOffset = static_cast<size_t>(rawIdxAccOffset);

          if (idxViewIdx < bufferViews.size()) {
            const auto idxView = bufferViews[idxViewIdx];
            const int64_t rawIdxViewOffset = idxView["byteOffset"].getIntOr(0);
            const int64_t rawIdxViewByteLength = idxView["byteLength"].getIntOr(0);
            if (rawIdxViewOffset < 0 || rawIdxViewByteLength <= 0) continue;
            const size_t idxViewOffset = static_cast<size_t>(rawIdxViewOffset);
            const size_t idxViewByteLength = static_cast<size_t>(rawIdxViewByteLength);

            // Enforce bufferView bounds against binChunk and accessor offset within bufferView
            if (idxViewOffset > binChunk.size() ||
                idxViewByteLength > binChunk.size() - idxViewOffset) {
              continue;
            }
            if (idxAccOffset > idxViewByteLength) continue;
            const size_t idxByteOffset = idxViewOffset + idxAccOffset;
            const size_t idxViewRemaining = idxViewByteLength - idxAccOffset;

            // Compute total index byte size with size_t to prevent uint32_t wraparound.
            // Cast idxCount to size_t BEFORE multiplying by element size.
            if (idxCompType == 5121u) {
              // UNSIGNED_BYTE — 1 byte per index, no overflow concern
              const size_t totalIdxBytes = static_cast<size_t>(idxCount);
              if (totalIdxBytes > idxViewRemaining) continue;
              const uint8_t* idxData = binChunk.data() + idxByteOffset;
              for (size_t i = 0; i + 2 < idxCount; i += 3) {
                if (idxData[i] < posCount && idxData[i + 1] < posCount &&
                    idxData[i + 2] < posCount) {
                  loadedFaces.push_back(baseVertex + idxData[i]);
                  loadedFaces.push_back(baseVertex + idxData[i + 1]);
                  loadedFaces.push_back(baseVertex + idxData[i + 2]);
                }
              }
            } else if (idxCompType == 5123u) {
              // UNSIGNED_SHORT — cast to size_t BEFORE multiply to prevent uint32_t overflow
              const size_t totalIdxBytes = static_cast<size_t>(idxCount) * sizeof(uint16_t);
              if (totalIdxBytes > idxViewRemaining) continue;
              for (size_t i = 0; i + 2 < idxCount; i += 3) {
                uint16_t idx0, idx1, idx2;
                std::memcpy(&idx0, binChunk.data() + idxByteOffset + i * 2, sizeof(uint16_t));
                std::memcpy(&idx1, binChunk.data() + idxByteOffset + (i + 1) * 2, sizeof(uint16_t));
                std::memcpy(&idx2, binChunk.data() + idxByteOffset + (i + 2) * 2, sizeof(uint16_t));
                if (idx0 < posCount && idx1 < posCount && idx2 < posCount) {
                  loadedFaces.push_back(baseVertex + idx0);
                  loadedFaces.push_back(baseVertex + idx1);
                  loadedFaces.push_back(baseVertex + idx2);
                }
              }
            } else if (idxCompType == 5125u) {
              // UNSIGNED_INT — cast to size_t BEFORE multiply to prevent uint32_t overflow
              const size_t totalIdxBytes = static_cast<size_t>(idxCount) * sizeof(uint32_t);
              if (totalIdxBytes > idxViewRemaining) continue;
              for (size_t i = 0; i + 2 < idxCount; i += 3) {
                uint32_t idx0, idx1, idx2;
                std::memcpy(&idx0, binChunk.data() + idxByteOffset + i * 4, sizeof(uint32_t));
                std::memcpy(&idx1, binChunk.data() + idxByteOffset + (i + 1) * 4, sizeof(uint32_t));
                std::memcpy(&idx2, binChunk.data() + idxByteOffset + (i + 2) * 4, sizeof(uint32_t));
                if (idx0 < posCount && idx1 < posCount && idx2 < posCount) {
                  loadedFaces.push_back(baseVertex + idx0);
                  loadedFaces.push_back(baseVertex + idx1);
                  loadedFaces.push_back(baseVertex + idx2);
                }
              }
            }
          }
        }
      } else {
        // No indices -> sequential triangles
        for (uint32_t i = 0; i + 2 < posCount; i += 3) {
          loadedFaces.push_back(baseVertex + i);
          loadedFaces.push_back(baseVertex + i + 1);
          loadedFaces.push_back(baseVertex + i + 2);
        }
      }
    }
  }

  if (loadedVerts.empty() || loadedFaces.empty()) return false;

  // Center and normalize loaded mesh
  float minB[3] = {1e9f, 1e9f, 1e9f};
  float maxB[3] = {-1e9f, -1e9f, -1e9f};
  for (size_t i = 0; i < loadedVerts.size(); i += 3) {
    for (size_t c = 0; c < 3; ++c) {
      minB[c] = std::min(minB[c], loadedVerts[i + c]);
      maxB[c] = std::max(maxB[c], loadedVerts[i + c]);
    }
  }
  const float center[3] = {
      (minB[0] + maxB[0]) * 0.5f,
      (minB[1] + maxB[1]) * 0.5f,
      (minB[2] + maxB[2]) * 0.5f,
  };
  const float maxDim = std::max({maxB[0] - minB[0], maxB[1] - minB[1], maxB[2] - minB[2]});
  const float scale = maxDim > 1e-6f ? (2.0f / maxDim) : 1.0f;

  for (size_t i = 0; i < loadedVerts.size(); i += 3) {
    loadedVerts[i + 0] = (loadedVerts[i + 0] - center[0]) * scale;
    loadedVerts[i + 1] = (loadedVerts[i + 1] - center[1]) * scale;
    loadedVerts[i + 2] = (loadedVerts[i + 2] - center[2]) * scale;
  }

  outMesh.vertices = std::move(loadedVerts);
  outMesh.faces = std::move(loadedFaces);
  outMesh.faceNormals.clear();

  const auto vertexCount = outMesh.vertices.size();
  for (size_t f = 0; f < outMesh.faces.size(); f += 3) {
    const uint32_t i0 = outMesh.faces[f + 0];
    const uint32_t i1 = outMesh.faces[f + 1];
    const uint32_t i2 = outMesh.faces[f + 2];
    if (i0 * 3 + 2 >= vertexCount || i1 * 3 + 2 >= vertexCount || i2 * 3 + 2 >= vertexCount) {
      outMesh.faceNormals.push_back(0.0f);
      outMesh.faceNormals.push_back(1.0f);
      outMesh.faceNormals.push_back(0.0f);
      continue;
    }
    const float v0x = outMesh.vertices[i0 * 3 + 0];
    const float v0y = outMesh.vertices[i0 * 3 + 1];
    const float v0z = outMesh.vertices[i0 * 3 + 2];
    const float e1x = outMesh.vertices[i1 * 3 + 0] - v0x;
    const float e1y = outMesh.vertices[i1 * 3 + 1] - v0y;
    const float e1z = outMesh.vertices[i1 * 3 + 2] - v0z;
    const float e2x = outMesh.vertices[i2 * 3 + 0] - v0x;
    const float e2y = outMesh.vertices[i2 * 3 + 1] - v0y;
    const float e2z = outMesh.vertices[i2 * 3 + 2] - v0z;
    float nx = e1y * e2z - e1z * e2y;
    float ny = e1z * e2x - e1x * e2z;
    float nz = e1x * e2y - e1y * e2x;
    const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (len > 1e-6f) {
      nx /= len;
      ny /= len;
      nz /= len;
    }
    outMesh.faceNormals.push_back(nx);
    outMesh.faceNormals.push_back(ny);
    outMesh.faceNormals.push_back(nz);
  }

  has_custom_mesh_ = true;
  return true;
}

bool InspectorApp::loadExrAov(const std::string& path) {
  auto result = aether::io::ExrIO::loadExr(path);
  if (result.isError()) {
    std::cerr << "[inspector] EXR load error: " << result.error() << "\n";
    return false;
  }

  const auto& img = result.value();
  if (img.width == 0 || img.height == 0) return false;

  const size_t pixelCount = static_cast<size_t>(img.width) * img.height;

  // Helper: extract float channel data (handles Half→Float conversion).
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

  // Helper: extract uint32 channel data.
  auto extractUint32 = [&](const std::string& chName) -> std::vector<uint32_t> {
    const auto* ch = img.findChannel(chName);
    if (!ch || ch->pixelType != aether::io::ExrPixelType::Uint32) return {};
    std::vector<uint32_t> out(pixelCount);
    const uint32_t* src = ch->asUint32();
    if (src) std::memcpy(out.data(), src, pixelCount * sizeof(uint32_t));
    return out;
  };

  // Populate 15-channel FGPP AOV container.
  fgpp_aov_ = FgppAovData{};
  fgpp_aov_.width = img.width;
  fgpp_aov_.height = img.height;

  // DirectRadiance (R, G, B) → radiance
  auto radR = extractFloat("DirectRadiance.R");
  auto radG = extractFloat("DirectRadiance.G");
  auto radB = extractFloat("DirectRadiance.B");
  if (!radR.empty() && !radG.empty() && !radB.empty()) {
    fgpp_aov_.radiance.resize(pixelCount * 3);
    for (size_t i = 0; i < pixelCount; ++i) {
      fgpp_aov_.radiance[i * 3 + 0] = radR[i];
      fgpp_aov_.radiance[i * 3 + 1] = radG[i];
      fgpp_aov_.radiance[i * 3 + 2] = radB[i];
    }
  }

  // CameraLinearDepth.Z → depth
  fgpp_aov_.depth = extractFloat("CameraLinearDepth.Z");

  // WorldNormal (X, Y, Z) → normal
  auto normX = extractFloat("WorldNormal.X");
  auto normY = extractFloat("WorldNormal.Y");
  auto normZ = extractFloat("WorldNormal.Z");
  if (!normX.empty() && !normY.empty() && !normZ.empty()) {
    fgpp_aov_.normal.resize(pixelCount * 3);
    for (size_t i = 0; i < pixelCount; ++i) {
      fgpp_aov_.normal[i * 3 + 0] = normX[i];
      fgpp_aov_.normal[i * 3 + 1] = normY[i];
      fgpp_aov_.normal[i * 3 + 2] = normZ[i];
    }
  }

  // MotionVector (X, Y) → motion
  auto motX = extractFloat("MotionVector.X");
  auto motY = extractFloat("MotionVector.Y");
  if (!motX.empty() && !motY.empty()) {
    fgpp_aov_.motion.resize(pixelCount * 2);
    for (size_t i = 0; i < pixelCount; ++i) {
      fgpp_aov_.motion[i * 2 + 0] = motX[i];
      fgpp_aov_.motion[i * 2 + 1] = motY[i];
    }
  }

  // BaseColor (R, G, B) → baseColor
  auto bcR = extractFloat("BaseColor.R");
  auto bcG = extractFloat("BaseColor.G");
  auto bcB = extractFloat("BaseColor.B");
  if (!bcR.empty() && !bcG.empty() && !bcB.empty()) {
    fgpp_aov_.baseColor.resize(pixelCount * 3);
    for (size_t i = 0; i < pixelCount; ++i) {
      fgpp_aov_.baseColor[i * 3 + 0] = bcR[i];
      fgpp_aov_.baseColor[i * 3 + 1] = bcG[i];
      fgpp_aov_.baseColor[i * 3 + 2] = bcB[i];
    }
  }

  // RoughnessMetallic (R, G) → roughnessMetallic
  auto rmR = extractFloat("RoughnessMetallic.R");
  auto rmG = extractFloat("RoughnessMetallic.G");
  if (!rmR.empty() && !rmG.empty()) {
    fgpp_aov_.roughnessMetallic.resize(pixelCount * 2);
    for (size_t i = 0; i < pixelCount; ++i) {
      fgpp_aov_.roughnessMetallic[i * 2 + 0] = rmR[i];
      fgpp_aov_.roughnessMetallic[i * 2 + 1] = rmG[i];
    }
  }

  // Cryptomatte.ID → cryptomatte
  fgpp_aov_.cryptomatte = extractUint32("Cryptomatte.ID");

  fgpp_aov_.hasData = !fgpp_aov_.radiance.empty() || !fgpp_aov_.depth.empty();

  // Backward-compatible RGBA overlay from DirectRadiance.
  if (!radR.empty()) {
    exr_aov_data_.resize(pixelCount * 4);
    for (size_t i = 0; i < pixelCount; ++i) {
      exr_aov_data_[i * 4 + 0] = radR[i];
      exr_aov_data_[i * 4 + 1] = !radG.empty() ? radG[i] : 0.0f;
      exr_aov_data_[i * 4 + 2] = !radB.empty() ? radB[i] : 0.0f;
      exr_aov_data_[i * 4 + 3] = 1.0f;
    }
    exr_aov_width_ = img.width;
    exr_aov_height_ = img.height;
    has_exr_aov_ = true;
  }

  std::cerr << "[inspector] Loaded EXR AOV: " << path << " (" << img.width << "x" << img.height
            << ", " << img.channels.size() << " channels)\n";
  return true;
}

const MeshEntity* InspectorApp::findEntity(std::string_view name) const noexcept {
  for (const auto& e : entities_) {
    if (e.name == name) return &e;
  }
  return nullptr;
}

MeshEntity* InspectorApp::findEntity(std::string_view name) noexcept {
  for (auto& e : entities_) {
    if (e.name == name) return &e;
  }
  return nullptr;
}

bool InspectorApp::setEntityVisible(std::string_view name, bool visible) noexcept {
  auto* e = findEntity(name);
  if (!e) return false;
  e->visible = visible;
  return true;
}

bool InspectorApp::isEntityVisible(std::string_view name) const noexcept {
  const auto* e = findEntity(name);
  return e ? e->visible : false;
}

void InspectorApp::setActiveTab(std::string_view tab) noexcept {
  static const std::array<std::string_view, 4> kValidTabs = {"source", "animation", "video",
                                                             "comparison"};
  for (const auto& t : kValidTabs) {
    if (t == tab) {
      active_tab_ = std::string(tab);
      return;
    }
  }
}

bool InspectorApp::resizeViewport(uint32_t width, uint32_t height) {
  if (width == 0 || height == 0 || width > 8192 || height > 8192) return false;
  if (width == config_.width && height == config_.height) return true;
  config_.width = width;
  config_.height = height;
  z_buffer_.resize(static_cast<size_t>(width) * height);
  // Reopen SHM with new dimensions.
  shm_.close();
  bool shmOk = false;
  if (config_.useShmFile && !config_.shmFilePath.empty()) {
    shmOk = shm_.openFile(config_.shmFilePath, width, height, !config_.keepShm);
  } else {
    shmOk = shm_.open(config_.shmName, width, height, !config_.keepShm);
  }
  // PR-168: Bump generation counter so the Electron reader detects the resize
  // and resets its _lastFrameReady, preventing SHM freeze.
  if (shmOk) {
    shm_.bumpGeneration();
  }
  return shmOk;
}

bool InspectorApp::validateAndLoadBundle(std::string_view bundlePath) {
  if (bundlePath.empty()) return false;

  // 1. Reset to baseline mesh on reload or failure
  initDefaultMesh();

  std::error_code ec;
  std::filesystem::path bundleRoot = std::filesystem::weakly_canonical(bundlePath, ec);
  if (ec) return false;
  if (!std::filesystem::exists(bundleRoot, ec) || ec) return false;
  if (!std::filesystem::is_directory(bundleRoot, ec) || ec) return false;

  std::filesystem::path manifestPath = bundleRoot / "bundle.json";
  auto textRes = aether::fs::readAllText(manifestPath.string());
  if (textRes.isError()) {
    std::cerr << "[inspector] Bundle manifest not found: " << manifestPath.string() << "\n";
    return false;
  }

  auto docRes = aether::json::JsonDocument::parse(textRes.value());
  if (docRes.isError()) {
    std::cerr << "[inspector] Malformed bundle manifest: " << manifestPath.string() << "\n";
    return false;
  }

  config_.bundlePath = bundleRoot.string();
  const auto& j = docRes.value().root();
  if (!j.isObject()) return false;

  auto tryLoadFile = [&](std::string_view rawRelPath) {
    if (rawRelPath.empty()) return;
    std::filesystem::path candidatePath(rawRelPath);
    if (candidatePath.is_absolute()) {
      std::cerr << "[inspector] Absolute path rejected in bundle manifest: " << rawRelPath << "\n";
      return;
    }

    std::filesystem::path resolved =
        std::filesystem::weakly_canonical(bundleRoot / candidatePath, ec);
    if (ec) return;

    // Path traversal check: must resolve inside bundleRoot
    auto rel = std::filesystem::relative(resolved, bundleRoot, ec);
    if (ec || rel.empty() || rel.string().starts_with("..") || rel.is_absolute()) {
      std::cerr << "[inspector] Path traversal rejected: " << rawRelPath << "\n";
      return;
    }

    const std::string ext = resolved.extension().string();
    const std::string resolvedStr = resolved.string();
    if (ext == ".glb" || ext == ".obj") {
      // Derive entity name from path segments.
      std::string entityName = resolved.stem().string();
      const std::string pathLower = resolvedStr;
      if (pathLower.find("source") != std::string::npos) {
        entityName = "source";
      } else if (pathLower.find("reconstruct") != std::string::npos) {
        entityName = "reconstructed";
      } else if (pathLower.find("anim") != std::string::npos) {
        entityName = "animation";
      }

      MeshEntity entity;
      entity.name = entityName;
      entity.filePath = resolvedStr;
      bool loaded = false;
      if (ext == ".glb") {
        loaded = loadGlbMesh(resolvedStr, entity.mesh);
      } else {
        loaded = loadObjMesh(resolvedStr, entity.mesh);
      }
      if (loaded) {
        std::cerr << "[inspector] Loaded " << ext.substr(1) << " mesh entity '" << entityName
                  << "': " << resolvedStr << "\n";
        entities_.push_back(std::move(entity));
        // Set primary mesh from first loaded entity (backward compat).
        if (entities_.size() == 1) {
          mesh_ = entities_[0].mesh;
        }
      }
    } else if (ext == ".exr") {
      if (loadExrAov(resolvedStr)) {
        std::cerr << "[inspector] Loaded EXR AOV: " << resolvedStr << "\n";
      }
    } else if (ext.empty()) {
      // Could be a directory (e.g. fgpp/ sequence directory): scan for .exr files
      std::error_code dirEc;
      if (std::filesystem::is_directory(resolved, dirEc) && !dirEc) {
        for (const auto& entry : std::filesystem::directory_iterator(resolved, dirEc)) {
          if (dirEc) break;
          std::error_code entryEc;
          if (entry.is_regular_file(entryEc) && !entryEc && entry.path().extension() == ".exr") {
            // Load the first EXR in the sequence as the representative frame
            if (loadExrAov(entry.path().string())) {
              std::cerr << "[inspector] Loaded EXR AOV from dir: " << entry.path().string() << "\n";
              break;  // Load only the first frame for preview
            }
          }
        }
      }
    }
  };

  if (j.hasKey("sources") && j["sources"].isObject()) {
    j["sources"].forEachMember([&](std::string_view, aether::json::JsonValue val) {
      if (val.isString()) {
        tryLoadFile(val.getStringOr(""));
      } else if (val.isObject() && val.hasKey("path") && val["path"].isString()) {
        tryLoadFile(val["path"].getStringOr(""));
      } else if (val.isArray()) {
        val.forEachElement([&](size_t, aether::json::JsonValue elem) {
          if (elem.isString()) {
            tryLoadFile(elem.getStringOr(""));
          } else if (elem.isObject() && elem.hasKey("path") && elem["path"].isString()) {
            tryLoadFile(elem["path"].getStringOr(""));
          }
        });
      }
    });
  }

  std::cerr << "[inspector] Loaded bundle: " << config_.bundlePath
            << " (verts=" << (mesh_.vertices.size() / 3) << ", faces=" << (mesh_.faces.size() / 3)
            << ")\n";
  return true;
}

bool InspectorApp::init() {
  if (!config_.bundlePath.empty()) {
    if (!validateAndLoadBundle(config_.bundlePath)) {
      return false;
    }
  }

  // Open SHM: file-backed or POSIX shm_open depending on config.
  bool shmOk = false;
  if (config_.useShmFile && !config_.shmFilePath.empty()) {
    shmOk = shm_.openFile(config_.shmFilePath, config_.width, config_.height, !config_.keepShm);
    if (!shmOk) {
      std::cerr << "[inspector] Failed to open file-backed SHM: " << config_.shmFilePath << "\n";
      return false;
    }
    std::cerr << "[inspector] File-backed SHM opened: " << config_.shmFilePath << " ("
              << config_.width << "x" << config_.height << ", " << shm_.totalSize() << " bytes)\n";
  } else {
    shmOk = shm_.open(config_.shmName, config_.width, config_.height, !config_.keepShm);
    if (!shmOk) {
      std::cerr << "[inspector] Failed to open SHM region: " << config_.shmName << "\n";
      return false;
    }
    std::cerr << "[inspector] SHM opened: " << config_.shmName << " (" << config_.width << "x"
              << config_.height << ", " << shm_.totalSize() << " bytes)\n";
  }
  std::cerr << "[inspector] RHI backend: " << config_.rhiBackend
            << " (diagnostic SHM rasterizer)\n";
  std::cerr << "[inspector] Headless: " << (config_.headless ? "true" : "false") << "\n";

  // Prevent double thread spawn on repeated init()
  if (stdin_thread_.joinable()) {
    if (stdin_state_) {
      stdin_state_->stop.store(true, std::memory_order_release);
    }
    stdin_thread_.join();
    stdin_state_ = std::make_shared<StdinQueueState>();
  }

  auto state = stdin_state_;
  stdin_thread_ = std::thread([state]() {
    std::string lineBuf;
    constexpr size_t kMaxLineSize = 64 * 1024;  // 64 KiB max line length
    constexpr size_t kChunkSize = 4096;
    char chunk[kChunkSize];

    while (!state->stop.load(std::memory_order_acquire)) {
      auto result = aether::pal::pollStdinBytes(chunk, kChunkSize);

      if (result.pipeClosed) {
        if (!lineBuf.empty()) {
          if (lineBuf.back() == '\r') {
            lineBuf.pop_back();
          }
          if (!lineBuf.empty()) {
            std::lock_guard<std::mutex> lock(state->mtx);
            state->lines.push_back(std::move(lineBuf));
            lineBuf.clear();
          }
        }
        break;
      }

      if (result.bytesRead == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        continue;
      }

      if (lineBuf.size() + result.bytesRead > kMaxLineSize) {
        // Discard oversized line to protect against OOM
        lineBuf.clear();
        continue;
      }

      lineBuf.append(chunk, result.bytesRead);
      size_t pos = 0;
      while (true) {
        const auto nl = lineBuf.find('\n', pos);
        if (nl == std::string::npos) break;
        std::string oneLine = lineBuf.substr(pos, nl - pos);
        pos = nl + 1;
        if (!oneLine.empty() && oneLine.back() == '\r') {
          oneLine.pop_back();
        }
        if (oneLine.empty()) continue;
        std::lock_guard<std::mutex> lock(state->mtx);
        state->lines.push_back(std::move(oneLine));
      }
      if (pos > 0) {
        lineBuf.erase(0, pos);
      }
    }
    state->eof.store(true, std::memory_order_release);
  });

  return true;
}

void InspectorApp::run() {
  running_.store(true, std::memory_order_release);

  using Clock = std::chrono::high_resolution_clock;
  auto lastTime = Clock::now();
  uint64_t fpsFrameCounter = 0;
  uint64_t totalFrames = 0;
  float accumulatedTime = 0.0f;
  float measuredFps = 60.0f;

  std::cerr << "[inspector] Entering frame loop\n";

  while (running_.load(std::memory_order_acquire)) {
    const auto now = Clock::now();
    const float deltaTime = std::chrono::duration<float>(now - lastTime).count();
    lastTime = now;

    accumulatedTime += deltaTime;
    fpsFrameCounter++;
    if (accumulatedTime >= 0.5f) {
      measuredFps = static_cast<float>(fpsFrameCounter) / accumulatedTime;
      fpsFrameCounter = 0;
      accumulatedTime = 0.0f;
    }

    pollStdinCommands();

    if (!running_.load(std::memory_order_acquire)) {
      break;
    }

    renderFrame(deltaTime);
    shm_.publishFrame(measuredFps, deltaTime, static_cast<uint8_t>(debug_view_));

    // Emit structured JSON-RPC frame notification on stdout (pure JSON only)
    aether::json::JsonWriter frameWriter;
    frameWriter.beginObject();
    frameWriter.write("type", "frame_ready");
    frameWriter.endObject();
    std::cout << frameWriter.toString(false) << "\n";
    std::cout.flush();

    totalFrames++;
    if (config_.maxFrames > 0 && totalFrames >= config_.maxFrames) {
      std::cerr << "[inspector] Reached maxFrames (" << config_.maxFrames << "), exiting\n";
      requestQuit();
      break;
    }

    if (stdin_state_->eof.load(std::memory_order_acquire) && config_.maxFrames == 0) {
      bool empty = true;
      {
        std::lock_guard<std::mutex> lock(stdin_state_->mtx);
        empty = stdin_state_->lines.empty();
      }
      if (empty) {
        requestQuit();
        break;
      }
    }

    const auto frameEnd = Clock::now();
    const float elapsed = std::chrono::duration<float>(frameEnd - now).count();
    const float sleepTime = (1.0f / 60.0f) - elapsed;
    if (sleepTime > 0.001f) {
      std::this_thread::sleep_for(std::chrono::duration<float>(sleepTime));
    }
  }

  std::cerr << "[inspector] Frame loop exited\n";
}

void InspectorApp::renderFrame(float /*deltaTime*/) {
  uint8_t* buf = shm_.frontBuffer();
  if (!buf) return;

  const uint32_t w = config_.width;
  const uint32_t h = config_.height;
  const size_t pixelCount = static_cast<size_t>(w) * h;

  // Clear background: dark aesthetic viewport palette (RGBA = 16, 20, 28, 255)
  for (size_t i = 0; i < pixelCount; ++i) {
    buf[i * 4 + 0] = 16;
    buf[i * 4 + 1] = 20;
    buf[i * 4 + 2] = 28;
    buf[i * 4 + 3] = 255;
  }

  // ── Tab-specific rendering logic ───────────────────────────────
  // Tab "animation" (Tab 1): renders the current mesh with animation playback.
  // Tab "video" (Tab 2): renders FGPP AOV channel viewer overlay.
  // Tab "comparison" (Tab 3): renders left/right comparison split.
  // Tab "source" (default): standard 3D viewport rendering.

  // Tab 2 — AOV Channel Viewer: blit FGPP AOV data directly to framebuffer
  if (active_tab_ == "video" && fgpp_aov_.hasData) {
    const uint32_t aovW = fgpp_aov_.width;
    const uint32_t aovH = fgpp_aov_.height;
    if (aovW > 0 && aovH > 0) {
      const uint32_t blitW = std::min(w, aovW);
      const uint32_t blitH = std::min(h, aovH);
      for (uint32_t y = 0; y < blitH; ++y) {
        for (uint32_t x = 0; x < blitW; ++x) {
          const size_t srcIdx = static_cast<size_t>(y) * aovW + x;
          const size_t dstIdx = static_cast<size_t>(y) * w + x;
          uint8_t cr = 0, cg = 0, cb = 0;
          switch (debug_view_) {
            case DebugViewMode::kDepth: {
              if (srcIdx < fgpp_aov_.depth.size()) {
                const float d = std::clamp(fgpp_aov_.depth[srcIdx] / 20.0f, 0.0f, 1.0f);
                cr = cg = cb = static_cast<uint8_t>((1.0f - d) * 255.0f);
              }
              break;
            }
            case DebugViewMode::kNormal: {
              if (srcIdx * 3 + 2 < fgpp_aov_.normal.size()) {
                cr = static_cast<uint8_t>(std::clamp(
                    (fgpp_aov_.normal[srcIdx * 3 + 0] * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
                cg = static_cast<uint8_t>(std::clamp(
                    (fgpp_aov_.normal[srcIdx * 3 + 1] * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
                cb = static_cast<uint8_t>(std::clamp(
                    (fgpp_aov_.normal[srcIdx * 3 + 2] * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
              }
              break;
            }
            case DebugViewMode::kAlbedo: {
              if (srcIdx * 3 + 2 < fgpp_aov_.baseColor.size()) {
                cr = static_cast<uint8_t>(
                    std::clamp(fgpp_aov_.baseColor[srcIdx * 3 + 0] * 255.0f, 0.0f, 255.0f));
                cg = static_cast<uint8_t>(
                    std::clamp(fgpp_aov_.baseColor[srcIdx * 3 + 1] * 255.0f, 0.0f, 255.0f));
                cb = static_cast<uint8_t>(
                    std::clamp(fgpp_aov_.baseColor[srcIdx * 3 + 2] * 255.0f, 0.0f, 255.0f));
              }
              break;
            }
            case DebugViewMode::kMotion: {
              if (srcIdx * 2 + 1 < fgpp_aov_.motion.size()) {
                cr = static_cast<uint8_t>(std::clamp(
                    (fgpp_aov_.motion[srcIdx * 2 + 0] * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
                cg = static_cast<uint8_t>(std::clamp(
                    (fgpp_aov_.motion[srcIdx * 2 + 1] * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
                cb = 128;
              }
              break;
            }
            case DebugViewMode::kRoughnessMetallic: {
              if (srcIdx * 2 + 1 < fgpp_aov_.roughnessMetallic.size()) {
                cr = static_cast<uint8_t>(
                    std::clamp(fgpp_aov_.roughnessMetallic[srcIdx * 2 + 0] * 255.0f, 0.0f, 255.0f));
                cg = static_cast<uint8_t>(
                    std::clamp(fgpp_aov_.roughnessMetallic[srcIdx * 2 + 1] * 255.0f, 0.0f, 255.0f));
                cb = 0;
              }
              break;
            }
            case DebugViewMode::kCryptomatte: {
              if (srcIdx < fgpp_aov_.cryptomatte.size()) {
                const uint32_t id = fgpp_aov_.cryptomatte[srcIdx];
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
              // Default: radiance (DirectRadiance) tone-mapped to sRGB
              if (srcIdx * 3 + 2 < fgpp_aov_.radiance.size()) {
                // Simple Reinhard tone mapping for HDR radiance
                auto tonemap = [](float v) -> uint8_t {
                  const float mapped = v / (1.0f + v);
                  return static_cast<uint8_t>(std::clamp(mapped * 255.0f, 0.0f, 255.0f));
                };
                cr = tonemap(fgpp_aov_.radiance[srcIdx * 3 + 0]);
                cg = tonemap(fgpp_aov_.radiance[srcIdx * 3 + 1]);
                cb = tonemap(fgpp_aov_.radiance[srcIdx * 3 + 2]);
              }
              break;
            }
          }
          buf[dstIdx * 4 + 0] = cr;
          buf[dstIdx * 4 + 1] = cg;
          buf[dstIdx * 4 + 2] = cb;
          buf[dstIdx * 4 + 3] = 255;
        }
      }
    }
    return;  // AOV tab bypasses 3D mesh rasterisation
  }

  // Tab 3 — Comparison: render source mesh on left half, reconstructed on right half
  if (active_tab_ == "comparison" && entities_.size() >= 2) {
    // Comparison mode is handled below by the per-entity rendering with split viewport.
    // Left half: source entity, Right half: last entity (reconstructed).
    // This is handled by the multi-entity loop below using the split flag.
  }

  if (!entity_visible_) return;

  // Reuse persistent Z-buffer to eliminate heap reallocation per frame at 60 Hz
  if (z_buffer_.size() != pixelCount) {
    z_buffer_.resize(pixelCount);
  }
  std::fill(z_buffer_.begin(), z_buffer_.end(), std::numeric_limits<float>::max());

  // View matrix transformation parameters
  const float cy = std::cos(orbit_yaw_);
  const float sy = std::sin(orbit_yaw_);
  const float cp = std::cos(orbit_pitch_);
  const float sp = std::sin(orbit_pitch_);

  const float fovScale = static_cast<float>(std::min(w, h)) * 0.9f;
  const float cx = static_cast<float>(w) * 0.5f;
  const float cy_screen = static_cast<float>(h) * 0.5f;

  // Transform 3D points to screen space
  auto projectPoint = [&](float x, float y, float z, float& outSx, float& outSy,
                          float& outCamZ) -> bool {
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) return false;

    // Rotate Y (yaw)
    const float x1 = cy * x + sy * z;
    const float y1 = y;
    const float z1 = -sy * x + cy * z;
    // Rotate X (pitch)
    const float x2 = x1;
    const float y2 = cp * y1 - sp * z1;
    const float z2 = sp * y1 + cp * z1;
    // Pan & orbit distance
    const float xc = x2 + pan_x_;
    const float yc = y2 + pan_y_;
    const float zc = z2 + orbit_distance_;

    outCamZ = zc;
    if (zc <= 0.2f || !std::isfinite(zc)) return false;

    outSx = cx + (xc / zc) * fovScale;
    outSy = cy_screen - (yc / zc) * fovScale;
    return std::isfinite(outSx) &&
           std::isfinite(outSy);  // Let the rasterizer AABB clipping handle culling
  };

  // Bresenham's 2D line drawer with viewport clipping guard.
  // Reject line segments that extend far outside the viewport to prevent
  // infinite-loop degenerate cases when endpoints are at extreme coordinates.
  auto drawLine = [&](int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b) {
    // Viewport clipping guard: reject lines entirely outside a generous margin.
    // This prevents Bresenham from iterating millions of off-screen pixels.
    constexpr int kClipMargin = 4096;
    const int clipMinX = -kClipMargin;
    const int clipMinY = -kClipMargin;
    const int clipMaxX = static_cast<int>(w) + kClipMargin;
    const int clipMaxY = static_cast<int>(h) + kClipMargin;
    if ((x0 < clipMinX && x1 < clipMinX) || (x0 > clipMaxX && x1 > clipMaxX) ||
        (y0 < clipMinY && y1 < clipMinY) || (y0 > clipMaxY && y1 > clipMaxY)) {
      return;
    }
    // Clamp endpoints to prevent integer overflow in Bresenham step count.
    x0 = std::clamp(x0, clipMinX, clipMaxX);
    y0 = std::clamp(y0, clipMinY, clipMaxY);
    x1 = std::clamp(x1, clipMinX, clipMaxX);
    y1 = std::clamp(y1, clipMinY, clipMaxY);

    const int dx = std::abs(x1 - x0);
    const int dy = -std::abs(y1 - y0);
    const int sx = x0 < x1 ? 1 : -1;
    const int syy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    // Maximum iteration budget to prevent infinite loops from degenerate inputs.
    int maxIter = dx - dy + 2;
    if (maxIter < 0) maxIter = 2;  // size_t underflow guard

    while (maxIter-- > 0) {
      if (x0 >= 0 && x0 < static_cast<int>(w) && y0 >= 0 && y0 < static_cast<int>(h)) {
        const size_t off = (static_cast<size_t>(y0) * w + static_cast<size_t>(x0)) * 4u;
        buf[off + 0] = r;
        buf[off + 1] = g;
        buf[off + 2] = b;
        buf[off + 3] = 255;
      }
      if (x0 == x1 && y0 == y1) break;
      const int e2 = 2 * err;
      if (e2 >= dy) {
        err += dy;
        x0 += sx;
      }
      if (e2 <= dx) {
        err += dx;
        y0 += syy;
      }
    }
  };

  // Draw ground grid
  const float gridY = -1.0f;
  for (int g = -2; g <= 2; ++g) {
    float gx = static_cast<float>(g);
    float p0x, p0y, p0z, p1x, p1y, p1z;
    if (projectPoint(gx, gridY, -2.0f, p0x, p0y, p0z) &&
        projectPoint(gx, gridY, 2.0f, p1x, p1y, p1z)) {
      drawLine(static_cast<int>(p0x), static_cast<int>(p0y), static_cast<int>(p1x),
               static_cast<int>(p1y), 32, 40, 56);
    }
    if (projectPoint(-2.0f, gridY, gx, p0x, p0y, p0z) &&
        projectPoint(2.0f, gridY, gx, p1x, p1y, p1z)) {
      drawLine(static_cast<int>(p0x), static_cast<int>(p0y), static_cast<int>(p1x),
               static_cast<int>(p1y), 32, 40, 56);
    }
  }

  // Directional light vector (world space)
  const float lx = 0.577f, ly = 0.577f, lz = 0.577f;

  // ── Multi-entity rendering with independent visibility ─────────
  // If entities are loaded, iterate each entity with its own visibility toggle.
  // Fall back to m_mesh if no entities exist (backward compat).
  // In comparison mode (Tab 3), render source on left half, reconstructed on right.
  const bool comparisonMode = (active_tab_ == "comparison" && entities_.size() >= 2);

  struct RenderTarget {
    const InspectorMesh* mesh;
    uint32_t clipMinX;
    uint32_t clipMaxX;
  };

  std::vector<RenderTarget> targets;
  if (comparisonMode) {
    // Left half: first entity (source), Right half: last entity (reconstructed)
    const auto* srcEntity = findEntity("source");
    const MeshEntity* reconEntity = nullptr;
    for (auto it = entities_.rbegin(); it != entities_.rend(); ++it) {
      if (it->name != "source") {
        reconEntity = &(*it);
        break;
      }
    }
    if (srcEntity && srcEntity->visible) {
      targets.push_back({&srcEntity->mesh, 0, w / 2});
    }
    if (reconEntity && reconEntity->visible) {
      targets.push_back({&reconEntity->mesh, w / 2, w});
    }
  } else if (!entities_.empty()) {
    for (const auto& entity : entities_) {
      if (entity.visible) {
        targets.push_back({&entity.mesh, 0, w});
      }
    }
  } else {
    targets.push_back({&mesh_, 0, w});
  }

  for (const auto& target : targets) {
    const InspectorMesh& renderMesh = *target.mesh;
    const uint32_t entityClipMinX = target.clipMinX;
    const uint32_t entityClipMaxX = target.clipMaxX;

    // Render mesh triangles
    const size_t vertexCount = renderMesh.vertices.size();
    const size_t numFaces = renderMesh.faces.size() / 3;
    for (size_t f = 0; f < numFaces; ++f) {
      // size_t overflow guard: ensure face index access is in bounds
      if (f * 3 + 2 >= renderMesh.faces.size()) break;

      const uint32_t i0 = renderMesh.faces[f * 3 + 0];
      const uint32_t i1 = renderMesh.faces[f * 3 + 1];
      const uint32_t i2 = renderMesh.faces[f * 3 + 2];

      // Bounds check face indices against vertex array (size_t overflow safe)
      if (static_cast<size_t>(i0) * 3 + 2 >= vertexCount ||
          static_cast<size_t>(i1) * 3 + 2 >= vertexCount ||
          static_cast<size_t>(i2) * 3 + 2 >= vertexCount) {
        continue;
      }

      float sx0, sy0, sz0;
      float sx1, sy1, sz1;
      float sx2, sy2, sz2;

      const bool p0_ok =
          projectPoint(renderMesh.vertices[i0 * 3 + 0], renderMesh.vertices[i0 * 3 + 1],
                       renderMesh.vertices[i0 * 3 + 2], sx0, sy0, sz0);
      const bool p1_ok =
          projectPoint(renderMesh.vertices[i1 * 3 + 0], renderMesh.vertices[i1 * 3 + 1],
                       renderMesh.vertices[i1 * 3 + 2], sx1, sy1, sz1);
      const bool p2_ok =
          projectPoint(renderMesh.vertices[i2 * 3 + 0], renderMesh.vertices[i2 * 3 + 1],
                       renderMesh.vertices[i2 * 3 + 2], sx2, sy2, sz2);

      if (!p0_ok || !p1_ok || !p2_ok) continue;

      // Normal
      float nx = 0.0f, ny = 1.0f, nz = 0.0f;
      if (f * 3 + 2 < renderMesh.faceNormals.size()) {
        nx = renderMesh.faceNormals[f * 3 + 0];
        ny = renderMesh.faceNormals[f * 3 + 1];
        nz = renderMesh.faceNormals[f * 3 + 2];
      }

      uint8_t cr = 200, cg = 210, cb = 225;

      switch (debug_view_) {
        case DebugViewMode::kLit: {
          const float ndotl = std::max(0.0f, nx * lx + ny * ly + nz * lz);
          const float intensity = 0.25f + 0.75f * ndotl;
          cr = static_cast<uint8_t>(std::clamp(intensity * 210.0f, 0.0f, 255.0f));
          cg = static_cast<uint8_t>(std::clamp(intensity * 225.0f, 0.0f, 255.0f));
          cb = static_cast<uint8_t>(std::clamp(intensity * 245.0f, 0.0f, 255.0f));
          break;
        }
        case DebugViewMode::kNormal: {
          cr = static_cast<uint8_t>(std::clamp((nx * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
          cg = static_cast<uint8_t>(std::clamp((ny * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
          cb = static_cast<uint8_t>(std::clamp((nz * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
          break;
        }
        case DebugViewMode::kDepth: {
          // Real FGPP depth if available, else perspective-derived depth
          if (fgpp_aov_.hasData && !fgpp_aov_.depth.empty() && fgpp_aov_.width > 0 &&
              fgpp_aov_.height > 0) {
            const float centX = (sx0 + sx1 + sx2) / 3.0f;
            const float centY = (sy0 + sy1 + sy2) / 3.0f;
            const uint32_t aovX = static_cast<uint32_t>(
                std::clamp(centX * static_cast<float>(fgpp_aov_.width) / static_cast<float>(w),
                           0.0f, static_cast<float>(fgpp_aov_.width - 1)));
            const uint32_t aovY = static_cast<uint32_t>(
                std::clamp(centY * static_cast<float>(fgpp_aov_.height) / static_cast<float>(h),
                           0.0f, static_cast<float>(fgpp_aov_.height - 1)));
            const size_t aovIdx = static_cast<size_t>(aovY) * fgpp_aov_.width + aovX;
            if (aovIdx < fgpp_aov_.depth.size()) {
              const float d = std::clamp(fgpp_aov_.depth[aovIdx] / 20.0f, 0.0f, 1.0f);
              const uint8_t depthByte = static_cast<uint8_t>((1.0f - d) * 255.0f);
              cr = cg = cb = depthByte;
            }
          } else {
            const float avgZ = (sz0 + sz1 + sz2) / 3.0f;
            const float normZ = std::clamp((avgZ - 1.5f) / 4.0f, 0.0f, 1.0f);
            const uint8_t depthByte = static_cast<uint8_t>((1.0f - normZ) * 255.0f);
            cr = depthByte;
            cg = depthByte;
            cb = depthByte;
          }
          break;
        }
        case DebugViewMode::kCryptomatte: {
          // Real FGPP Cryptomatte.ID if available, else face-index hash
          if (fgpp_aov_.hasData && !fgpp_aov_.cryptomatte.empty() && fgpp_aov_.width > 0 &&
              fgpp_aov_.height > 0) {
            const float centX = (sx0 + sx1 + sx2) / 3.0f;
            const float centY = (sy0 + sy1 + sy2) / 3.0f;
            const uint32_t aovX = static_cast<uint32_t>(
                std::clamp(centX * static_cast<float>(fgpp_aov_.width) / static_cast<float>(w),
                           0.0f, static_cast<float>(fgpp_aov_.width - 1)));
            const uint32_t aovY = static_cast<uint32_t>(
                std::clamp(centY * static_cast<float>(fgpp_aov_.height) / static_cast<float>(h),
                           0.0f, static_cast<float>(fgpp_aov_.height - 1)));
            const size_t aovIdx = static_cast<size_t>(aovY) * fgpp_aov_.width + aovX;
            if (aovIdx < fgpp_aov_.cryptomatte.size()) {
              const uint32_t entityId = fgpp_aov_.cryptomatte[aovIdx];
              cr = static_cast<uint8_t>((entityId * 73u) & 0xFFu);
              cg = static_cast<uint8_t>((entityId * 151u) & 0xFFu);
              cb = static_cast<uint8_t>((entityId * 223u) & 0xFFu);
            }
          } else {
            const uint32_t entityId = static_cast<uint32_t>((f * 37u) % 256u);
            cr = static_cast<uint8_t>((entityId * 73u) & 0xFFu);
            cg = static_cast<uint8_t>((entityId * 151u) & 0xFFu);
            cb = static_cast<uint8_t>((entityId * 223u) & 0xFFu);
          }
          break;
        }
        case DebugViewMode::kUv: {
          cr = static_cast<uint8_t>((f * 20u) % 255u);
          cg = static_cast<uint8_t>((255u - (f * 20u) % 255u));
          cb = 128u;
          break;
        }
        case DebugViewMode::kAlbedo: {
          // Real FGPP baseColor if available, else warm neutral placeholder
          if (fgpp_aov_.hasData && !fgpp_aov_.baseColor.empty() && fgpp_aov_.width > 0 &&
              fgpp_aov_.height > 0) {
            // Sample FGPP baseColor at projected screen-space centroid
            const float centX = (sx0 + sx1 + sx2) / 3.0f;
            const float centY = (sy0 + sy1 + sy2) / 3.0f;
            const uint32_t aovX = static_cast<uint32_t>(
                std::clamp(centX * static_cast<float>(fgpp_aov_.width) / static_cast<float>(w),
                           0.0f, static_cast<float>(fgpp_aov_.width - 1)));
            const uint32_t aovY = static_cast<uint32_t>(
                std::clamp(centY * static_cast<float>(fgpp_aov_.height) / static_cast<float>(h),
                           0.0f, static_cast<float>(fgpp_aov_.height - 1)));
            const size_t aovIdx = static_cast<size_t>(aovY) * fgpp_aov_.width + aovX;
            if (aovIdx * 3 + 2 < fgpp_aov_.baseColor.size()) {
              cr = static_cast<uint8_t>(
                  std::clamp(fgpp_aov_.baseColor[aovIdx * 3 + 0] * 255.0f, 0.0f, 255.0f));
              cg = static_cast<uint8_t>(
                  std::clamp(fgpp_aov_.baseColor[aovIdx * 3 + 1] * 255.0f, 0.0f, 255.0f));
              cb = static_cast<uint8_t>(
                  std::clamp(fgpp_aov_.baseColor[aovIdx * 3 + 2] * 255.0f, 0.0f, 255.0f));
            }
          } else {
            const uint32_t fmod = static_cast<uint32_t>(f % 7u);
            cr = static_cast<uint8_t>(200u + fmod * 5u);
            cg = static_cast<uint8_t>(180u + fmod * 7u);
            cb = static_cast<uint8_t>(150u + fmod * 9u);
          }
          break;
        }
        case DebugViewMode::kMotion: {
          // Real FGPP motion vector if available, else derived from normals
          if (fgpp_aov_.hasData && !fgpp_aov_.motion.empty() && fgpp_aov_.width > 0 &&
              fgpp_aov_.height > 0) {
            const float centX = (sx0 + sx1 + sx2) / 3.0f;
            const float centY = (sy0 + sy1 + sy2) / 3.0f;
            const uint32_t aovX = static_cast<uint32_t>(
                std::clamp(centX * static_cast<float>(fgpp_aov_.width) / static_cast<float>(w),
                           0.0f, static_cast<float>(fgpp_aov_.width - 1)));
            const uint32_t aovY = static_cast<uint32_t>(
                std::clamp(centY * static_cast<float>(fgpp_aov_.height) / static_cast<float>(h),
                           0.0f, static_cast<float>(fgpp_aov_.height - 1)));
            const size_t aovIdx = static_cast<size_t>(aovY) * fgpp_aov_.width + aovX;
            if (aovIdx * 2 + 1 < fgpp_aov_.motion.size()) {
              cr = static_cast<uint8_t>(std::clamp(
                  (fgpp_aov_.motion[aovIdx * 2 + 0] * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
              cg = static_cast<uint8_t>(std::clamp(
                  (fgpp_aov_.motion[aovIdx * 2 + 1] * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
              cb = 128u;
            }
          } else {
            const float vx = std::clamp((nx * 0.7f - ny * 0.3f), -1.0f, 1.0f);
            const float vy = std::clamp((ny * 0.7f + nz * 0.3f), -1.0f, 1.0f);
            cr = static_cast<uint8_t>(std::clamp((vx * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            cg = static_cast<uint8_t>(std::clamp((vy * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            cb = 128u;
          }
          break;
        }
        case DebugViewMode::kRoughnessMetallic: {
          if (fgpp_aov_.hasData && !fgpp_aov_.roughnessMetallic.empty() && fgpp_aov_.width > 0 &&
              fgpp_aov_.height > 0) {
            const float centX = (sx0 + sx1 + sx2) / 3.0f;
            const float centY = (sy0 + sy1 + sy2) / 3.0f;
            const uint32_t aovX = static_cast<uint32_t>(
                std::clamp(centX * static_cast<float>(fgpp_aov_.width) / static_cast<float>(w),
                           0.0f, static_cast<float>(fgpp_aov_.width - 1)));
            const uint32_t aovY = static_cast<uint32_t>(
                std::clamp(centY * static_cast<float>(fgpp_aov_.height) / static_cast<float>(h),
                           0.0f, static_cast<float>(fgpp_aov_.height - 1)));
            const size_t aovIdx = static_cast<size_t>(aovY) * fgpp_aov_.width + aovX;
            if (aovIdx * 2 + 1 < fgpp_aov_.roughnessMetallic.size()) {
              cr = static_cast<uint8_t>(
                  std::clamp(fgpp_aov_.roughnessMetallic[aovIdx * 2 + 0] * 255.0f, 0.0f, 255.0f));
              cg = static_cast<uint8_t>(
                  std::clamp(fgpp_aov_.roughnessMetallic[aovIdx * 2 + 1] * 255.0f, 0.0f, 255.0f));
              cb = 0u;
            }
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

      if (debug_view_ == DebugViewMode::kWireframe) {
        drawLine(static_cast<int>(sx0), static_cast<int>(sy0), static_cast<int>(sx1),
                 static_cast<int>(sy1), 70, 200, 235);
        drawLine(static_cast<int>(sx1), static_cast<int>(sy1), static_cast<int>(sx2),
                 static_cast<int>(sy2), 70, 200, 235);
        drawLine(static_cast<int>(sx2), static_cast<int>(sy2), static_cast<int>(sx0),
                 static_cast<int>(sy0), 70, 200, 235);
      } else {
        // Screen edge bounds clamping (entity-aware clip region for comparison mode)
        const int minX = std::max(static_cast<int>(entityClipMinX),
                                  static_cast<int>(std::floor(std::min({sx0, sx1, sx2}))));
        const int maxX = std::min(static_cast<int>(entityClipMaxX) - 1,
                                  static_cast<int>(std::ceil(std::max({sx0, sx1, sx2}))));
        const int minY = std::max(0, static_cast<int>(std::floor(std::min({sy0, sy1, sy2}))));
        const int maxY = std::min(static_cast<int>(h) - 1,
                                  static_cast<int>(std::ceil(std::max({sy0, sy1, sy2}))));
        if (minX > maxX || minY > maxY) continue;

        auto edgeFunc = [](float ax, float ay, float bx, float by, float px, float py) -> float {
          return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
        };
        const float area = edgeFunc(sx0, sy0, sx1, sy1, sx2, sy2);
        if (std::abs(area) > 1e-4f) {
          const float invArea = 1.0f / area;
          for (int y = minY; y <= maxY; ++y) {
            for (int x = minX; x <= maxX; ++x) {
              const float px = static_cast<float>(x) + 0.5f;
              const float py = static_cast<float>(y) + 0.5f;
              const float w0 = edgeFunc(sx1, sy1, sx2, sy2, px, py);
              const float w1 = edgeFunc(sx2, sy2, sx0, sy0, px, py);
              const float w2 = edgeFunc(sx0, sy0, sx1, sy1, px, py);

              if ((w0 >= 0 && w1 >= 0 && w2 >= 0) || (w0 <= 0 && w1 <= 0 && w2 <= 0)) {
                const float bary0 = w0 * invArea;
                const float bary1 = w1 * invArea;
                const float bary2 = w2 * invArea;
                // Perspective-correct depth interpolation using 1/z
                const float invZ0 = 1.0f / sz0;
                const float invZ1 = 1.0f / sz1;
                const float invZ2 = 1.0f / sz2;
                const float interpInvZ = bary0 * invZ0 + bary1 * invZ1 + bary2 * invZ2;
                const float fragZ = (interpInvZ > 1e-7f) ? (1.0f / interpInvZ) : sz0;

                const size_t pixIdx = static_cast<size_t>(y) * w + static_cast<size_t>(x);
                if (fragZ < z_buffer_[pixIdx]) {
                  z_buffer_[pixIdx] = fragZ;
                  const size_t off = pixIdx * 4u;
                  buf[off + 0] = cr;
                  buf[off + 1] = cg;
                  buf[off + 2] = cb;
                  buf[off + 3] = 255;
                }
              }
            }
          }
        }
      }
    }
  }  // end for (target : targets) — multi-entity rendering
}

bool InspectorApp::exportScreenshotPpm(std::string_view outputPath) const {
  if (outputPath.empty()) return false;
  const uint8_t* pixels = shm_.publishedBuffer();
  if (!pixels) return false;

  std::ofstream ofs(std::string(outputPath), std::ios::out | std::ios::binary);
  if (!ofs.is_open()) return false;

  const uint32_t w = config_.width;
  const uint32_t h = config_.height;
  ofs << "P6\n" << w << " " << h << "\n255\n";

  std::vector<uint8_t> rgbRow(static_cast<size_t>(w) * 3u);
  for (uint32_t y = 0; y < h; ++y) {
    for (uint32_t x = 0; x < w; ++x) {
      const size_t srcOff = (static_cast<size_t>(y) * w + x) * 4u;
      const size_t dstOff = static_cast<size_t>(x) * 3u;
      rgbRow[dstOff + 0] = pixels[srcOff + 0];
      rgbRow[dstOff + 1] = pixels[srcOff + 1];
      rgbRow[dstOff + 2] = pixels[srcOff + 2];
    }
    ofs.write(reinterpret_cast<const char*>(rgbRow.data()),
              static_cast<std::streamsize>(rgbRow.size()));
  }
  return ofs.good();
}

void InspectorApp::handleCommand(std::string_view jsonStr) {
  while (!jsonStr.empty() &&
         (jsonStr.back() == '\r' || jsonStr.back() == '\n' || jsonStr.back() == ' ')) {
    jsonStr.remove_suffix(1);
  }
  while (!jsonStr.empty() && (jsonStr.front() == ' ' || jsonStr.front() == '\t')) {
    jsonStr.remove_prefix(1);
  }
  if (jsonStr.empty()) return;

  auto docRes = aether::json::JsonDocument::parse(jsonStr);
  if (docRes.isError()) {
    aether::json::JsonWriter errResp;
    errResp.beginObject();
    errResp.write("type", "ack");
    errResp.write("command", "unknown");
    errResp.write("ok", false);
    errResp.endObject();
    std::cout << errResp.toString(false) << "\n";
    std::cout.flush();
    return;
  }

  const auto& j = docRes.value().root();
  const std::string type = std::string(jsonStringOr(j, "type", ""));
  bool ok = true;

  if (type == "quit") {
    requestQuit();
  } else if (type == "camera") {
    const std::string action = std::string(jsonStringOr(j, "action", ""));
    const double dx = jsonNumberOr(j, "dx", 0.0);
    const double dy = jsonNumberOr(j, "dy", 0.0);

    if (action == "orbit") {
      orbit_yaw_ += static_cast<float>(dx) * 0.01f;
      orbit_pitch_ += static_cast<float>(dy) * 0.01f;
      orbit_pitch_ = std::clamp(orbit_pitch_, -1.5f, 1.5f);
    } else if (action == "pan") {
      pan_x_ += static_cast<float>(dx) * 0.005f;
      pan_y_ += static_cast<float>(dy) * 0.005f;
    } else if (action == "zoom") {
      orbit_distance_ *= (1.0f - static_cast<float>(dy) * 0.002f);
      orbit_distance_ = std::clamp(orbit_distance_, 0.5f, 50.0f);
    } else {
      ok = false;
    }
  } else if (type == "set_debug_view" || type == "switch_view") {
    std::string_view modeView = jsonStringOr(j, "mode", "");
    if (modeView.empty()) modeView = jsonStringOr(j, "view", "");
    const std::string mode(modeView);
    if (mode == "lit" || mode == "rgb") {
      debug_view_ = DebugViewMode::kLit;
    } else if (mode == "wireframe") {
      debug_view_ = DebugViewMode::kWireframe;
    } else if (mode == "normal" || mode == "normals") {
      debug_view_ = DebugViewMode::kNormal;
    } else if (mode == "uv") {
      debug_view_ = DebugViewMode::kUv;
    } else if (mode == "depth") {
      debug_view_ = DebugViewMode::kDepth;
    } else if (mode == "cryptomatte") {
      debug_view_ = DebugViewMode::kCryptomatte;
    } else if (mode == "albedo") {
      debug_view_ = DebugViewMode::kAlbedo;
    } else if (mode == "motion") {
      debug_view_ = DebugViewMode::kMotion;
    } else if (mode == "roughness_metallic") {
      debug_view_ = DebugViewMode::kRoughnessMetallic;
    } else {
      ok = false;
    }
  } else if (type == "load_bundle" || type == "open_bundle") {
    std::string_view pathView = jsonStringOr(j, "path", "");
    if (pathView.empty()) pathView = jsonStringOr(j, "bundle_dir", "");
    const std::string path(pathView);
    ok = validateAndLoadBundle(path);
  } else if (type == "set_entity_visible") {
    const std::string name = std::string(jsonStringOr(j, "name", ""));
    const bool visible = jsonBoolOr(j, "visible", true);
    ok = setEntityVisible(name, visible);
    if (entities_.empty()) {
      entity_visible_ = visible;
    } else {
      bool anyVisible = false;
      for (const auto& ent : entities_) {
        if (ent.visible) {
          anyVisible = true;
          break;
        }
      }
      entity_visible_ = anyVisible;
    }
    std::cerr << "[inspector] Entity '" << name << "' visible=" << (visible ? "true" : "false")
              << "\n";
  } else if (type == "select_tab") {
    const std::string tab = std::string(jsonStringOr(j, "tab", ""));
    setActiveTab(tab);
    std::cerr << "[inspector] Active tab: " << active_tab_ << "\n";
  } else if (type == "seek_frame") {
    const int64_t frame = j["frame"].getIntOr(-1);
    if (frame >= 0 && frame <= 1000000) {
      current_frame_ = static_cast<uint32_t>(frame);
      ok = true;
    } else {
      ok = false;
    }
  } else if (type == "resize") {
    const int64_t rw = j["width"].getIntOr(0);
    const int64_t rh = j["height"].getIntOr(0);
    if (rw > 0 && rh > 0 && rw <= 8192 && rh <= 8192) {
      ok = resizeViewport(static_cast<uint32_t>(rw), static_cast<uint32_t>(rh));
    } else {
      ok = false;
    }
  } else if (type == "export_screenshot") {
    const std::string path = std::string(jsonStringOr(j, "path", ""));
    ok = exportScreenshotPpm(path);
  } else {
    std::cerr << "[inspector] Unknown command type: " << type << "\n";
    ok = false;
  }

  aether::json::JsonWriter ackResp;
  ackResp.beginObject();
  ackResp.write("type", "ack");
  ackResp.write("command", type.empty() ? "unknown" : type);
  ackResp.write("ok", ok);
  // Include extra fields for specific commands.
  if (type == "export_screenshot") {
    ackResp.write("path", std::string(jsonStringOr(j, "path", "")));
  } else if (type == "resize") {
    ackResp.write("width", static_cast<int64_t>(config_.width));
    ackResp.write("height", static_cast<int64_t>(config_.height));
  } else if (type == "select_tab") {
    ackResp.write("tab", active_tab_);
  } else if (type == "set_entity_visible") {
    ackResp.write("name", std::string(jsonStringOr(j, "name", "")));
    ackResp.write("visible", jsonBoolOr(j, "visible", true));
  } else if (type == "seek_frame") {
    ackResp.write("frame", static_cast<int64_t>(current_frame_));
  }
  ackResp.endObject();
  std::cout << ackResp.toString(false) << "\n";
  std::cout.flush();
}

bool InspectorApp::pollStdinCommands() {
  std::vector<std::string> pending;
  {
    std::lock_guard<std::mutex> lock(stdin_state_->mtx);
    if (!stdin_state_->lines.empty()) {
      pending.swap(stdin_state_->lines);
    }
  }

  // Handle line continuation: join lines ending with backslash.
  std::vector<std::string> joined;
  std::string partial;
  for (const auto& line : pending) {
    if (!line.empty() && line.back() == '\\') {
      partial += line.substr(0, line.size() - 1);
    } else {
      partial += line;
      joined.push_back(std::move(partial));
      partial.clear();
    }
  }
  if (!partial.empty()) {
    joined.push_back(std::move(partial));
  }

  // Limit camera event queue: if more than 32 camera commands queued, keep only the last 32.
  constexpr size_t kMaxCameraQueueSize = 32u;
  size_t cameraCount = 0;
  for (const auto& line : joined) {
    if (line.find("\"camera\"") != std::string::npos) {
      ++cameraCount;
    }
  }
  bool skipOldCamera = cameraCount > kMaxCameraQueueSize;
  size_t cameraSkipped = 0;
  const size_t cameraToSkip = skipOldCamera ? (cameraCount - kMaxCameraQueueSize) : 0;

  for (const auto& line : joined) {
    if (skipOldCamera && line.find("\"camera\"") != std::string::npos &&
        cameraSkipped < cameraToSkip) {
      ++cameraSkipped;
      continue;
    }
    handleCommand(line);
  }
  return !joined.empty();
}

}  // namespace synapse::inspector
