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

std::string_view json_string_or(const aether::json::JsonValue& val, std::string_view key,
                                std::string_view fallback = "") noexcept {
  if (!val.is_object() || !val.has_key(key)) return fallback;
  const auto child = val[key];
  if (!child.is_string()) return fallback;
  return child.get_string_or(fallback);
}

double json_number_or(const aether::json::JsonValue& val, std::string_view key,
                      double fallback = 0.0) noexcept {
  if (!val.is_object() || !val.has_key(key)) return fallback;
  const auto child = val[key];
  if (!child.is_number()) return fallback;
  return child.get_real_or(fallback);
}

bool json_bool_or(const aether::json::JsonValue& val, std::string_view key,
                  bool fallback = false) noexcept {
  if (!val.is_object() || !val.has_key(key)) return fallback;
  const auto child = val[key];
  if (!child.is_bool()) return fallback;
  return child.get_bool_or(fallback);
}

[[nodiscard]] bool parse_debug_view_mode(std::string_view mode, DebugViewMode& out_view) noexcept {
  if (mode == "lit" || mode == "rgb") {
    out_view = DebugViewMode::kLit;
  } else if (mode == "wireframe") {
    out_view = DebugViewMode::kWireframe;
  } else if (mode == "normal" || mode == "normals") {
    out_view = DebugViewMode::kNormal;
  } else if (mode == "uv") {
    out_view = DebugViewMode::kUv;
  } else if (mode == "depth") {
    out_view = DebugViewMode::kDepth;
  } else if (mode == "cryptomatte") {
    out_view = DebugViewMode::kCryptomatte;
  } else if (mode == "albedo") {
    out_view = DebugViewMode::kAlbedo;
  } else if (mode == "motion") {
    out_view = DebugViewMode::kMotion;
  } else if (mode == "roughness_metallic") {
    out_view = DebugViewMode::kRoughnessMetallic;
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
  init_default_mesh();
}

InspectorApp::~InspectorApp() {
  request_quit();
  if (stdin_state_) {
    stdin_state_->stop.store(true, std::memory_order_release);
  }
  if (stdin_thread_.joinable()) {
    stdin_thread_.join();
  }
  shm_.close();
}

void InspectorApp::init_default_mesh() {
  build_default_cube_mesh(mesh_);
  has_custom_mesh_ = false;
  entities_.clear();
  fgpp_aov_ = FgppAovData{};
}

bool InspectorApp::load_obj_mesh(std::string_view obj_path, InspectorMesh& out_mesh) {
  if (!load_obj_mesh_from_file(obj_path, out_mesh)) return false;
  has_custom_mesh_ = true;
  return true;
}

bool InspectorApp::load_glb_mesh(std::string_view glb_path, InspectorMesh& out_mesh) {
  if (!load_glb_mesh_from_file(glb_path, out_mesh)) return false;
  has_custom_mesh_ = true;
  return true;
}

bool InspectorApp::load_exr_aov(const std::string& path) {
  if (!load_exr_aov_from_file(path, fgpp_aov_, exr_aov_data_, exr_aov_width_, exr_aov_height_)) {
    return false;
  }
  has_exr_aov_ = !exr_aov_data_.empty();
  return true;
}

const MeshEntity* InspectorApp::find_entity(std::string_view name) const noexcept {
  for (const auto& e : entities_) {
    if (e.name == name) return &e;
  }
  return nullptr;
}

MeshEntity* InspectorApp::find_entity(std::string_view name) noexcept {
  for (auto& e : entities_) {
    if (e.name == name) return &e;
  }
  return nullptr;
}

bool InspectorApp::set_entity_visible(std::string_view name, bool visible) noexcept {
  auto* e = find_entity(name);
  if (!e) return false;
  e->visible = visible;
  return true;
}

bool InspectorApp::is_entity_visible(std::string_view name) const noexcept {
  const auto* e = find_entity(name);
  return e ? e->visible : false;
}

void InspectorApp::set_active_tab(std::string_view tab) noexcept {
  static constexpr std::array<std::string_view, 4> kValidTabs = {"source", "animation", "video",
                                                                 "comparison"};
  for (const auto& t : kValidTabs) {
    if (t == tab) {
      active_tab_ = std::string(tab);
      return;
    }
  }
}

bool InspectorApp::resize_viewport(uint32_t width, uint32_t height) {
  if (width == 0u || height == 0u || width > 8192u || height > 8192u) return false;
  if (width == config_.width && height == config_.height) return true;
  config_.width = width;
  config_.height = height;
  z_buffer_.resize(static_cast<size_t>(width) * height);

  shm_.close();
  const bool shm_ok = (config_.use_shm_file && !config_.shm_file_path.empty())
                          ? shm_.open_file(config_.shm_file_path, width, height, !config_.keep_shm)
                          : shm_.open(config_.shm_name, width, height, !config_.keep_shm);
  if (shm_ok) {
    shm_.bump_generation();
  }
  return shm_ok;
}

bool InspectorApp::validate_and_load_bundle(std::string_view bundle_path) {
  if (bundle_path.empty()) return false;

  init_default_mesh();

  std::error_code ec;
  const std::filesystem::path bundle_root = std::filesystem::weakly_canonical(bundle_path, ec);
  if (ec || !std::filesystem::exists(bundle_root, ec) || ec ||
      !std::filesystem::is_directory(bundle_root, ec) || ec) {
    return false;
  }

  const std::filesystem::path manifest_path = bundle_root / "bundle.json";
  auto text_res = aether::fs::read_all_text(manifest_path.string());
  if (text_res.is_error()) {
    std::cerr << "[inspector] Bundle manifest not found: " << manifest_path.string() << "\n";
    return false;
  }

  auto doc_res = aether::json::JsonDocument::parse(text_res.value());
  if (doc_res.is_error()) {
    std::cerr << "[inspector] Malformed bundle manifest: " << manifest_path.string() << "\n";
    return false;
  }

  config_.bundle_path = bundle_root.string();
  const auto& j = doc_res.value().root();
  if (!j.is_object()) return false;

  auto try_load_file = [&](std::string_view raw_rel_path) {
    if (raw_rel_path.empty()) return;
    const std::filesystem::path candidate_path(raw_rel_path);
    if (candidate_path.is_absolute()) {
      std::cerr << "[inspector] Absolute path rejected in bundle manifest: " << raw_rel_path
                << "\n";
      return;
    }

    const std::filesystem::path resolved =
        std::filesystem::weakly_canonical(bundle_root / candidate_path, ec);
    if (ec) return;

    const auto rel = std::filesystem::relative(resolved, bundle_root, ec);
    if (ec || rel.empty() || rel.string().starts_with("..") || rel.is_absolute()) {
      std::cerr << "[inspector] Path traversal rejected: " << raw_rel_path << "\n";
      return;
    }

    const std::string ext = resolved.extension().string();
    const std::string resolved_str = resolved.string();
    if (ext == ".glb" || ext == ".obj") {
      std::string entity_name = resolved.stem().string();
      if (resolved_str.find("source") != std::string::npos) {
        entity_name = "source";
      } else if (resolved_str.find("reconstruct") != std::string::npos) {
        entity_name = "reconstructed";
      } else if (resolved_str.find("anim") != std::string::npos) {
        entity_name = "animation";
      }

      MeshEntity entity;
      entity.name = entity_name;
      entity.file_path = resolved_str;
      const bool loaded = (ext == ".glb") ? load_glb_mesh(resolved_str, entity.mesh)
                                          : load_obj_mesh(resolved_str, entity.mesh);
      if (loaded) {
        std::cerr << "[inspector] Loaded " << ext.substr(1) << " mesh entity '" << entity_name
                  << "': " << resolved_str << "\n";
        entities_.push_back(std::move(entity));
        if (entities_.size() == 1u) {
          mesh_ = entities_[0].mesh;
        }
      }
    } else if (ext == ".exr") {
      if (load_exr_aov(resolved_str)) {
        std::cerr << "[inspector] Loaded EXR AOV: " << resolved_str << "\n";
      }
    } else if (ext.empty()) {
      std::error_code dir_ec;
      if (std::filesystem::is_directory(resolved, dir_ec) && !dir_ec) {
        for (const auto& entry : std::filesystem::directory_iterator(resolved, dir_ec)) {
          if (dir_ec) break;
          std::error_code entry_ec;
          if (entry.is_regular_file(entry_ec) && !entry_ec && entry.path().extension() == ".exr") {
            if (load_exr_aov(entry.path().string())) {
              std::cerr << "[inspector] Loaded EXR AOV from dir: " << entry.path().string() << "\n";
              break;
            }
          }
        }
      }
    }
  };

  if (j.has_key("sources") && j["sources"].is_object()) {
    j["sources"].for_each_member([&](std::string_view, aether::json::JsonValue val) {
      if (val.is_string()) {
        try_load_file(val.get_string_or(""));
      } else if (val.is_object() && val.has_key("path") && val["path"].is_string()) {
        try_load_file(val["path"].get_string_or(""));
      } else if (val.is_array()) {
        val.for_each_element([&](size_t, aether::json::JsonValue elem) {
          if (elem.is_string()) {
            try_load_file(elem.get_string_or(""));
          } else if (elem.is_object() && elem.has_key("path") && elem["path"].is_string()) {
            try_load_file(elem["path"].get_string_or(""));
          }
        });
      }
    });
  }

  std::cerr << "[inspector] Loaded bundle: " << config_.bundle_path
            << " (verts=" << (mesh_.vertices.size() / 3u) << ", faces=" << (mesh_.faces.size() / 3u)
            << ")\n";
  return true;
}

bool InspectorApp::init() {
  if (!config_.bundle_path.empty()) {
    if (!validate_and_load_bundle(config_.bundle_path)) {
      return false;
    }
  }

  const bool use_file = config_.use_shm_file && !config_.shm_file_path.empty();
  const bool shm_ok =
      use_file
          ? shm_.open_file(config_.shm_file_path, config_.width, config_.height, !config_.keep_shm)
          : shm_.open(config_.shm_name, config_.width, config_.height, !config_.keep_shm);
  if (!shm_ok) {
    std::cerr << "[inspector] Failed to open " << (use_file ? "file-backed SHM: " : "SHM region: ")
              << (use_file ? config_.shm_file_path : config_.shm_name) << "\n";
    return false;
  }

  std::cerr << "[inspector] " << (use_file ? "File-backed SHM opened: " : "SHM opened: ")
            << (use_file ? config_.shm_file_path : config_.shm_name) << " (" << config_.width << "x"
            << config_.height << ", " << shm_.total_size() << " bytes)\n";
  std::cerr << "[inspector] RHI backend: " << config_.rhi_backend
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
    std::string line_buf;
    constexpr size_t kMaxLineSize = 64u * 1024u;
    constexpr size_t kChunkSize = 4096u;
    char chunk[kChunkSize];

    while (!state->stop.load(std::memory_order_acquire)) {
      auto result = aether::pal::poll_stdin_bytes(chunk, kChunkSize);
      if (result.pipe_closed) {
        if (!line_buf.empty()) {
          if (line_buf.back() == '\r') line_buf.pop_back();
          if (!line_buf.empty()) {
            std::lock_guard<std::mutex> lock(state->mtx);
            state->lines.push_back(std::move(line_buf));
            line_buf.clear();
          }
        }
        break;
      }

      if (result.bytes_read == 0u) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        continue;
      }

      if (line_buf.size() + result.bytes_read > kMaxLineSize) {
        line_buf.clear();
        continue;
      }

      line_buf.append(chunk, result.bytes_read);
      size_t pos = 0;
      while (true) {
        const auto nl = line_buf.find('\n', pos);
        if (nl == std::string::npos) break;
        std::string one_line = line_buf.substr(pos, nl - pos);
        pos = nl + 1u;
        if (!one_line.empty() && one_line.back() == '\r') one_line.pop_back();
        if (one_line.empty()) continue;
        std::lock_guard<std::mutex> lock(state->mtx);
        state->lines.push_back(std::move(one_line));
      }
      if (pos > 0u) line_buf.erase(0u, pos);
    }
    state->eof.store(true, std::memory_order_release);
  });

  return true;
}

void InspectorApp::run() {
  running_.store(true, std::memory_order_release);

  using Clock = std::chrono::high_resolution_clock;
  auto last_time = Clock::now();
  uint64_t fps_frame_counter = 0;
  uint64_t total_frames = 0;
  float accumulated_time = 0.0f;
  float measured_fps = 60.0f;

  std::cerr << "[inspector] Entering frame loop\n";

  while (running_.load(std::memory_order_acquire)) {
    const auto now = Clock::now();
    const float delta_time = std::chrono::duration<float>(now - last_time).count();
    last_time = now;

    accumulated_time += delta_time;
    fps_frame_counter++;
    if (accumulated_time >= 0.5f) {
      measured_fps = static_cast<float>(fps_frame_counter) / accumulated_time;
      fps_frame_counter = 0;
      accumulated_time = 0.0f;
    }

    poll_stdin_commands();
    if (!running_.load(std::memory_order_acquire)) break;

    render_frame(delta_time);
    shm_.publish_frame(measured_fps, delta_time, static_cast<uint8_t>(debug_view_));

    aether::json::JsonWriter frame_writer;
    frame_writer.begin_object();
    frame_writer.write("type", "frame_ready");
    frame_writer.end_object();
    std::cout << frame_writer.to_string(false) << "\n";
    std::cout.flush();

    total_frames++;
    if (config_.max_frames > 0u && total_frames >= config_.max_frames) {
      std::cerr << "[inspector] Reached maxFrames (" << config_.max_frames << "), exiting\n";
      request_quit();
      break;
    }

    if (stdin_state_->eof.load(std::memory_order_acquire) && config_.max_frames == 0u) {
      bool empty = true;
      {
        std::lock_guard<std::mutex> lock(stdin_state_->mtx);
        empty = stdin_state_->lines.empty();
      }
      if (empty) {
        request_quit();
        break;
      }
    }

    const auto frame_end = Clock::now();
    const float elapsed = std::chrono::duration<float>(frame_end - now).count();
    const float sleep_time = (1.0f / 60.0f) - elapsed;
    if (sleep_time > 0.001f) {
      std::this_thread::sleep_for(std::chrono::duration<float>(sleep_time));
    }
  }

  std::cerr << "[inspector] Frame loop exited\n";
}

void InspectorApp::render_frame(float /*deltaTime*/) {
  uint8_t* buf = shm_.front_buffer();
  if (!buf) return;
  rasterize_scene_frame(buf, config_.width, config_.height, debug_view_, active_tab_,
                        entity_visible_, camera_, entities_, mesh_, fgpp_aov_, z_buffer_);
}

bool InspectorApp::export_screenshot_ppm(std::string_view output_path) const {
  return export_screenshot_ppm_file(output_path, shm_.published_buffer(), config_.width,
                                    config_.height);
}

void InspectorApp::handle_command(std::string_view json_str) {
  while (!json_str.empty() &&
         (json_str.back() == '\r' || json_str.back() == '\n' || json_str.back() == ' ')) {
    json_str.remove_suffix(1);
  }
  while (!json_str.empty() && (json_str.front() == ' ' || json_str.front() == '\t')) {
    json_str.remove_prefix(1);
  }
  if (json_str.empty()) return;

  auto doc_res = aether::json::JsonDocument::parse(json_str);
  if (doc_res.is_error()) {
    aether::json::JsonWriter err_resp;
    err_resp.begin_object();
    err_resp.write("type", "ack");
    err_resp.write("command", "unknown");
    err_resp.write("ok", false);
    err_resp.end_object();
    std::cout << err_resp.to_string(false) << "\n";
    std::cout.flush();
    return;
  }

  const auto& j = doc_res.value().root();
  const std::string type = std::string(json_string_or(j, "type", ""));
  bool ok = true;

  if (type == "quit") {
    request_quit();
  } else if (type == "camera") {
    const std::string action = std::string(json_string_or(j, "action", ""));
    const double dx = json_number_or(j, "dx", 0.0);
    const double dy = json_number_or(j, "dy", 0.0);

    if (action == "orbit") {
      camera_.orbit_yaw += static_cast<float>(dx) * 0.01f;
      camera_.orbit_pitch =
          std::clamp(camera_.orbit_pitch + static_cast<float>(dy) * 0.01f, -1.5f, 1.5f);
    } else if (action == "pan") {
      camera_.pan_x += static_cast<float>(dx) * 0.005f;
      camera_.pan_y += static_cast<float>(dy) * 0.005f;
    } else if (action == "zoom") {
      camera_.orbit_distance = std::clamp(
          camera_.orbit_distance * (1.0f - static_cast<float>(dy) * 0.002f), 0.5f, 50.0f);
    } else {
      ok = false;
    }
  } else if (type == "set_debug_view" || type == "switch_view") {
    std::string_view mode_view = json_string_or(j, "mode", "");
    if (mode_view.empty()) mode_view = json_string_or(j, "view", "");
    ok = parse_debug_view_mode(mode_view, debug_view_);
  } else if (type == "load_bundle" || type == "open_bundle") {
    std::string_view path_view = json_string_or(j, "path", "");
    if (path_view.empty()) path_view = json_string_or(j, "bundle_dir", "");
    ok = validate_and_load_bundle(path_view);
  } else if (type == "set_entity_visible") {
    const std::string name = std::string(json_string_or(j, "name", ""));
    const bool visible = json_bool_or(j, "visible", true);
    ok = set_entity_visible(name, visible);
    if (entities_.empty()) {
      entity_visible_ = visible;
    } else {
      entity_visible_ = std::any_of(entities_.begin(), entities_.end(),
                                    [](const MeshEntity& ent) { return ent.visible; });
    }
    std::cerr << "[inspector] Entity '" << name << "' visible=" << (visible ? "true" : "false")
              << "\n";
  } else if (type == "select_tab") {
    set_active_tab(json_string_or(j, "tab", ""));
    std::cerr << "[inspector] Active tab: " << active_tab_ << "\n";
  } else if (type == "seek_frame") {
    const int64_t frame = j["frame"].get_int_or(-1);
    if (frame >= 0 && frame <= 1000000) {
      current_frame_ = static_cast<uint32_t>(frame);
      ok = true;
    } else {
      ok = false;
    }
  } else if (type == "resize") {
    const int64_t rw = j["width"].get_int_or(0);
    const int64_t rh = j["height"].get_int_or(0);
    if (rw > 0 && rh > 0 && rw <= 8192 && rh <= 8192) {
      ok = resize_viewport(static_cast<uint32_t>(rw), static_cast<uint32_t>(rh));
    } else {
      ok = false;
    }
  } else if (type == "export_screenshot") {
    ok = export_screenshot_ppm(json_string_or(j, "path", ""));
  } else {
    std::cerr << "[inspector] Unknown command type: " << type << "\n";
    ok = false;
  }

  aether::json::JsonWriter ack_resp;
  ack_resp.begin_object();
  ack_resp.write("type", "ack");
  ack_resp.write("command", type.empty() ? "unknown" : type);
  ack_resp.write("ok", ok);
  if (type == "export_screenshot") {
    ack_resp.write("path", std::string(json_string_or(j, "path", "")));
  } else if (type == "resize") {
    ack_resp.write("width", static_cast<int64_t>(config_.width));
    ack_resp.write("height", static_cast<int64_t>(config_.height));
  } else if (type == "select_tab") {
    ack_resp.write("tab", active_tab_);
  } else if (type == "set_entity_visible") {
    ack_resp.write("name", std::string(json_string_or(j, "name", "")));
    ack_resp.write("visible", json_bool_or(j, "visible", true));
  } else if (type == "seek_frame") {
    ack_resp.write("frame", static_cast<int64_t>(current_frame_));
  }
  ack_resp.end_object();
  std::cout << ack_resp.to_string(false) << "\n";
  std::cout.flush();
}

bool InspectorApp::poll_stdin_commands() {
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
  size_t camera_count = 0;
  for (const auto& line : joined) {
    if (line.find("\"camera\"") != std::string::npos) ++camera_count;
  }
  const size_t camera_to_skip =
      (camera_count > kMaxCameraQueueSize) ? (camera_count - kMaxCameraQueueSize) : 0u;
  size_t camera_skipped = 0;

  for (const auto& line : joined) {
    if (camera_skipped < camera_to_skip && line.find("\"camera\"") != std::string::npos) {
      ++camera_skipped;
      continue;
    }
    handle_command(line);
  }
  return !joined.empty();
}

}  // namespace synapse::inspector
