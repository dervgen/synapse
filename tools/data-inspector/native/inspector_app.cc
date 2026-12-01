/// @file inspector_app.cc
/// @brief Implementation of Data Inspector native application controller and JSON-RPC loop.

#include "inspector_app.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <aether/fs/file_utils.h>
#include <aether/json.h>
#include <aether/pal/console.h>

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

[[nodiscard]] bool parseDebugViewMode(std::string_view mode, DebugViewMode& outView) noexcept {
  if (mode == "lit" || mode == "rgb") {
    outView = DebugViewMode::kLit;
  } else if (mode == "wireframe") {
    outView = DebugViewMode::kWireframe;
  } else if (mode == "normal" || mode == "normals") {
    outView = DebugViewMode::kNormal;
  } else if (mode == "uv") {
    outView = DebugViewMode::kUv;
  } else if (mode == "depth") {
    outView = DebugViewMode::kDepth;
  } else if (mode == "cryptomatte") {
    outView = DebugViewMode::kCryptomatte;
  } else if (mode == "albedo") {
    outView = DebugViewMode::kAlbedo;
  } else if (mode == "motion") {
    outView = DebugViewMode::kMotion;
  } else if (mode == "roughness_metallic") {
    outView = DebugViewMode::kRoughnessMetallic;
  } else {
    return false;
  }
  return true;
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
  buildDefaultCubeMesh(mesh_);
  has_custom_mesh_ = false;
  entities_.clear();
  fgpp_aov_ = FgppAovData{};
}

bool InspectorApp::loadObjMesh(std::string_view objPath, InspectorMesh& outMesh) {
  if (!loadObjMeshFromFile(objPath, outMesh)) return false;
  has_custom_mesh_ = true;
  return true;
}

bool InspectorApp::loadGlbMesh(std::string_view glbPath, InspectorMesh& outMesh) {
  if (!loadGlbMeshFromFile(glbPath, outMesh)) return false;
  has_custom_mesh_ = true;
  return true;
}

bool InspectorApp::loadExrAov(const std::string& path) {
  if (!loadExrAovFromFile(path, fgpp_aov_, exr_aov_data_, exr_aov_width_, exr_aov_height_)) {
    return false;
  }
  has_exr_aov_ = !exr_aov_data_.empty();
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
  static constexpr std::array<std::string_view, 4> kValidTabs = {"source", "animation", "video",
                                                                 "comparison"};
  for (const auto& t : kValidTabs) {
    if (t == tab) {
      active_tab_ = std::string(tab);
      return;
    }
  }
}

bool InspectorApp::resizeViewport(uint32_t width, uint32_t height) {
  if (width == 0u || height == 0u || width > 8192u || height > 8192u) return false;
  if (width == config_.width && height == config_.height) return true;
  config_.width = width;
  config_.height = height;
  z_buffer_.resize(static_cast<size_t>(width) * height);

  shm_.close();
  const bool shmOk =
      (config_.useShmFile && !config_.shmFilePath.empty())
          ? shm_.openFile(config_.shmFilePath, width, height, !config_.keepShm)
          : shm_.open(config_.shmName, width, height, !config_.keepShm);
  if (shmOk) {
    shm_.bumpGeneration();
  }
  return shmOk;
}

bool InspectorApp::validateAndLoadBundle(std::string_view bundlePath) {
  if (bundlePath.empty()) return false;

  initDefaultMesh();

  std::error_code ec;
  const std::filesystem::path bundleRoot = std::filesystem::weakly_canonical(bundlePath, ec);
  if (ec || !std::filesystem::exists(bundleRoot, ec) || ec ||
      !std::filesystem::is_directory(bundleRoot, ec) || ec) {
    return false;
  }

  const std::filesystem::path manifestPath = bundleRoot / "bundle.json";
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
    const std::filesystem::path candidatePath(rawRelPath);
    if (candidatePath.is_absolute()) {
      std::cerr << "[inspector] Absolute path rejected in bundle manifest: " << rawRelPath << "\n";
      return;
    }

    const std::filesystem::path resolved =
        std::filesystem::weakly_canonical(bundleRoot / candidatePath, ec);
    if (ec) return;

    const auto rel = std::filesystem::relative(resolved, bundleRoot, ec);
    if (ec || rel.empty() || rel.string().starts_with("..") || rel.is_absolute()) {
      std::cerr << "[inspector] Path traversal rejected: " << rawRelPath << "\n";
      return;
    }

    const std::string ext = resolved.extension().string();
    const std::string resolvedStr = resolved.string();
    if (ext == ".glb" || ext == ".obj") {
      std::string entityName = resolved.stem().string();
      if (resolvedStr.find("source") != std::string::npos) {
        entityName = "source";
      } else if (resolvedStr.find("reconstruct") != std::string::npos) {
        entityName = "reconstructed";
      } else if (resolvedStr.find("anim") != std::string::npos) {
        entityName = "animation";
      }

      MeshEntity entity;
      entity.name = entityName;
      entity.filePath = resolvedStr;
      const bool loaded =
          (ext == ".glb") ? loadGlbMesh(resolvedStr, entity.mesh) : loadObjMesh(resolvedStr, entity.mesh);
      if (loaded) {
        std::cerr << "[inspector] Loaded " << ext.substr(1) << " mesh entity '" << entityName
                  << "': " << resolvedStr << "\n";
        entities_.push_back(std::move(entity));
        if (entities_.size() == 1u) {
          mesh_ = entities_[0].mesh;
        }
      }
    } else if (ext == ".exr") {
      if (loadExrAov(resolvedStr)) {
        std::cerr << "[inspector] Loaded EXR AOV: " << resolvedStr << "\n";
      }
    } else if (ext.empty()) {
      std::error_code dirEc;
      if (std::filesystem::is_directory(resolved, dirEc) && !dirEc) {
        for (const auto& entry : std::filesystem::directory_iterator(resolved, dirEc)) {
          if (dirEc) break;
          std::error_code entryEc;
          if (entry.is_regular_file(entryEc) && !entryEc && entry.path().extension() == ".exr") {
            if (loadExrAov(entry.path().string())) {
              std::cerr << "[inspector] Loaded EXR AOV from dir: " << entry.path().string()
                        << "\n";
              break;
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
            << " (verts=" << (mesh_.vertices.size() / 3u) << ", faces=" << (mesh_.faces.size() / 3u)
            << ")\n";
  return true;
}

bool InspectorApp::init() {
  if (!config_.bundlePath.empty()) {
    if (!validateAndLoadBundle(config_.bundlePath)) {
      return false;
    }
  }

  const bool useFile = config_.useShmFile && !config_.shmFilePath.empty();
  const bool shmOk =
      useFile ? shm_.openFile(config_.shmFilePath, config_.width, config_.height, !config_.keepShm)
              : shm_.open(config_.shmName, config_.width, config_.height, !config_.keepShm);
  if (!shmOk) {
    std::cerr << "[inspector] Failed to open " << (useFile ? "file-backed SHM: " : "SHM region: ")
              << (useFile ? config_.shmFilePath : config_.shmName) << "\n";
    return false;
  }

  std::cerr << "[inspector] " << (useFile ? "File-backed SHM opened: " : "SHM opened: ")
            << (useFile ? config_.shmFilePath : config_.shmName) << " (" << config_.width << "x"
            << config_.height << ", " << shm_.totalSize() << " bytes)\n";
  std::cerr << "[inspector] RHI backend: " << config_.rhiBackend
            << " (diagnostic SHM rasterizer)\n";
  std::cerr << "[inspector] Headless: " << (config_.headless ? "true" : "false") << "\n";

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
    constexpr size_t kMaxLineSize = 64u * 1024u;
    constexpr size_t kChunkSize = 4096u;
    char chunk[kChunkSize];

    while (!state->stop.load(std::memory_order_acquire)) {
      auto result = aether::pal::pollStdinBytes(chunk, kChunkSize);
      if (result.pipeClosed) {
        if (!lineBuf.empty()) {
          if (lineBuf.back() == '\r') lineBuf.pop_back();
          if (!lineBuf.empty()) {
            std::lock_guard<std::mutex> lock(state->mtx);
            state->lines.push_back(std::move(lineBuf));
            lineBuf.clear();
          }
        }
        break;
      }

      if (result.bytesRead == 0u) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        continue;
      }

      if (lineBuf.size() + result.bytesRead > kMaxLineSize) {
        lineBuf.clear();
        continue;
      }

      lineBuf.append(chunk, result.bytesRead);
      size_t pos = 0;
      while (true) {
        const auto nl = lineBuf.find('\n', pos);
        if (nl == std::string::npos) break;
        std::string oneLine = lineBuf.substr(pos, nl - pos);
        pos = nl + 1u;
        if (!oneLine.empty() && oneLine.back() == '\r') oneLine.pop_back();
        if (oneLine.empty()) continue;
        std::lock_guard<std::mutex> lock(state->mtx);
        state->lines.push_back(std::move(oneLine));
      }
      if (pos > 0u) lineBuf.erase(0u, pos);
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
    if (!running_.load(std::memory_order_acquire)) break;

    renderFrame(deltaTime);
    shm_.publishFrame(measuredFps, deltaTime, static_cast<uint8_t>(debug_view_));

    aether::json::JsonWriter frameWriter;
    frameWriter.beginObject();
    frameWriter.write("type", "frame_ready");
    frameWriter.endObject();
    std::cout << frameWriter.toString(false) << "\n";
    std::cout.flush();

    totalFrames++;
    if (config_.maxFrames > 0u && totalFrames >= config_.maxFrames) {
      std::cerr << "[inspector] Reached maxFrames (" << config_.maxFrames << "), exiting\n";
      requestQuit();
      break;
    }

    if (stdin_state_->eof.load(std::memory_order_acquire) && config_.maxFrames == 0u) {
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
  rasterizeSceneFrame(buf, config_.width, config_.height, debug_view_, active_tab_, entity_visible_,
                      camera_, entities_, mesh_, fgpp_aov_, z_buffer_);
}

bool InspectorApp::exportScreenshotPpm(std::string_view outputPath) const {
  return exportScreenshotPpmFile(outputPath, shm_.publishedBuffer(), config_.width, config_.height);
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
      camera_.orbitYaw += static_cast<float>(dx) * 0.01f;
      camera_.orbitPitch = std::clamp(camera_.orbitPitch + static_cast<float>(dy) * 0.01f, -1.5f, 1.5f);
    } else if (action == "pan") {
      camera_.panX += static_cast<float>(dx) * 0.005f;
      camera_.panY += static_cast<float>(dy) * 0.005f;
    } else if (action == "zoom") {
      camera_.orbitDistance =
          std::clamp(camera_.orbitDistance * (1.0f - static_cast<float>(dy) * 0.002f), 0.5f, 50.0f);
    } else {
      ok = false;
    }
  } else if (type == "set_debug_view" || type == "switch_view") {
    std::string_view modeView = jsonStringOr(j, "mode", "");
    if (modeView.empty()) modeView = jsonStringOr(j, "view", "");
    ok = parseDebugViewMode(modeView, debug_view_);
  } else if (type == "load_bundle" || type == "open_bundle") {
    std::string_view pathView = jsonStringOr(j, "path", "");
    if (pathView.empty()) pathView = jsonStringOr(j, "bundle_dir", "");
    ok = validateAndLoadBundle(pathView);
  } else if (type == "set_entity_visible") {
    const std::string name = std::string(jsonStringOr(j, "name", ""));
    const bool visible = jsonBoolOr(j, "visible", true);
    ok = setEntityVisible(name, visible);
    if (entities_.empty()) {
      entity_visible_ = visible;
    } else {
      entity_visible_ =
          std::any_of(entities_.begin(), entities_.end(),
                      [](const MeshEntity& ent) { return ent.visible; });
    }
    std::cerr << "[inspector] Entity '" << name << "' visible=" << (visible ? "true" : "false")
              << "\n";
  } else if (type == "select_tab") {
    setActiveTab(jsonStringOr(j, "tab", ""));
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
    ok = exportScreenshotPpm(jsonStringOr(j, "path", ""));
  } else {
    std::cerr << "[inspector] Unknown command type: " << type << "\n";
    ok = false;
  }

  aether::json::JsonWriter ackResp;
  ackResp.beginObject();
  ackResp.write("type", "ack");
  ackResp.write("command", type.empty() ? "unknown" : type);
  ackResp.write("ok", ok);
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

  std::vector<std::string> joined;
  std::string partial;
  for (const auto& line : pending) {
    if (!line.empty() && line.back() == '\\') {
      partial += line.substr(0u, line.size() - 1u);
    } else {
      partial += line;
      joined.push_back(std::move(partial));
      partial.clear();
    }
  }
  if (!partial.empty()) {
    joined.push_back(std::move(partial));
  }

  constexpr size_t kMaxCameraQueueSize = 32u;
  size_t cameraCount = 0;
  for (const auto& line : joined) {
    if (line.find("\"camera\"") != std::string::npos) ++cameraCount;
  }
  const size_t cameraToSkip =
      (cameraCount > kMaxCameraQueueSize) ? (cameraCount - kMaxCameraQueueSize) : 0u;
  size_t cameraSkipped = 0;

  for (const auto& line : joined) {
    if (cameraSkipped < cameraToSkip && line.find("\"camera\"") != std::string::npos) {
      ++cameraSkipped;
      continue;
    }
    handleCommand(line);
  }
  return !joined.empty();
}

}  // namespace synapse::inspector
