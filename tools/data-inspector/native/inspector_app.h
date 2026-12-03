#pragma once
/// @file inspector_app.h
/// @brief Data Inspector native application — headless diagnostic controller & SHM.
///
/// Loads an InspectionBundle manifest, delegates mesh/EXR I/O and CPU
/// rasterization to focused helpers, publishes frames via triple-buffered
/// @aether//pal:shm / @aether//fs, and handles JSON-RPC commands over stdin.

#include "inspector_mesh_io.h"
#include "inspector_rasterizer.h"
#include "inspector_shm_server.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace synapse::inspector {

/// @brief Configuration for the inspector native process.
struct InspectorConfig {
  std::string bundle_path;           ///< Path to the InspectionBundle dir.
  std::string rhi_backend = "null";  ///< "vulkan", "metal", "d3d12", "null".
  std::string shm_name = std::string(kDefaultShmName);
  std::string shm_file_path;  ///< Path for file-backed SHM mapping.
  uint32_t width = 1280;
  uint32_t height = 720;
  uint32_t max_frames = 0;    ///< 0 = continuous loop; >0 = exit after N frames.
  bool headless = true;       ///< Run without a visible window.
  bool keep_shm = false;      ///< Keep SHM segment after exit (for CLI/test verification).
  bool use_shm_file = false;  ///< Use file-backed SHM instead of POSIX shm_open.
};

struct StdinQueueState;

/// @brief Main application class for the Data Inspector native process.
class InspectorApp {
 public:
  explicit InspectorApp(InspectorConfig config);
  ~InspectorApp();

  InspectorApp(const InspectorApp&) = delete;
  InspectorApp& operator=(const InspectorApp&) = delete;

  /// @brief Initialise SHM and validate initial bundle path if provided.
  [[nodiscard]] bool init();

  /// @brief Run the main frame loop. Blocks until quit or maxFrames reached.
  void run();

  /// @brief Signal the frame loop to exit after the current frame.
  void request_quit() noexcept { running_.store(false, std::memory_order_release); }

  /// @brief Process a single JSON command line from the Electron host.
  void handle_command(std::string_view json_cmd);

  /// @brief Direct access to SHM server (for testing).
  [[nodiscard]] InspectorShmServer& shm_server() noexcept { return shm_; }
  [[nodiscard]] const InspectorShmServer& shm_server() const noexcept { return shm_; }

  /// @brief Direct render a single frame into SHM (for testing).
  void render_frame(float delta_time);

  /// @brief Export current published buffer as a PPM image file.
  [[nodiscard]] bool export_screenshot_ppm(std::string_view output_path) const;

  /// @brief Diagnostic accessors for testing and inspection.
  [[nodiscard]] size_t vertex_count() const noexcept { return mesh_.vertices.size() / 3; }
  [[nodiscard]] size_t face_count() const noexcept { return mesh_.faces.size() / 3; }
  [[nodiscard]] DebugViewMode debug_view_mode() const noexcept { return debug_view_; }
  [[nodiscard]] bool has_custom_mesh() const noexcept { return has_custom_mesh_; }

  /// @brief Multi-entity mesh management accessors.
  [[nodiscard]] size_t entity_count() const noexcept { return entities_.size(); }
  [[nodiscard]] const std::vector<MeshEntity>& entities() const noexcept { return entities_; }
  [[nodiscard]] const MeshEntity* find_entity(std::string_view name) const noexcept;
  [[nodiscard]] MeshEntity* find_entity(std::string_view name) noexcept;
  bool set_entity_visible(std::string_view name, bool visible) noexcept;
  [[nodiscard]] bool is_entity_visible(std::string_view name) const noexcept;

  /// @brief Active navigation tab & current timeline frame index.
  [[nodiscard]] const std::string& active_tab() const noexcept { return active_tab_; }
  void set_active_tab(std::string_view tab) noexcept;
  [[nodiscard]] uint32_t current_frame() const noexcept { return current_frame_; }

  /// @brief Dynamically resize viewport and recreate SHM framebuffer.
  [[nodiscard]] bool resize_viewport(uint32_t width, uint32_t height);

  /// @brief FGPP 15-channel AOV container access.
  [[nodiscard]] const FgppAovData& fgpp_aov() const noexcept { return fgpp_aov_; }

 private:
  InspectorConfig config_;
  InspectorShmServer shm_;
  std::atomic<bool> running_{false};
  DebugViewMode debug_view_ = DebugViewMode::kLit;
  bool entity_visible_ = true;
  std::string active_tab_ = "source";
  uint32_t current_frame_ = 0;

  std::vector<MeshEntity> entities_;
  InspectorMesh mesh_;
  bool has_custom_mesh_ = false;
  std::vector<float> z_buffer_;
  CameraState camera_;

  FgppAovData fgpp_aov_;
  std::vector<float> exr_aov_data_;
  uint32_t exr_aov_width_ = 0;
  uint32_t exr_aov_height_ = 0;
  bool has_exr_aov_ = false;

  std::shared_ptr<StdinQueueState> stdin_state_;
  std::thread stdin_thread_;

  [[nodiscard]] bool validate_and_load_bundle(std::string_view bundle_path);
  void init_default_mesh();
  bool load_obj_mesh(std::string_view obj_path, InspectorMesh& out_mesh);
  bool load_glb_mesh(std::string_view glb_path, InspectorMesh& out_mesh);
  bool load_obj_mesh(std::string_view obj_path) { return load_obj_mesh(obj_path, mesh_); }
  bool load_glb_mesh(std::string_view glb_path) { return load_glb_mesh(glb_path, mesh_); }
  bool load_exr_aov(const std::string& path);
  bool poll_stdin_commands();
};

}  // namespace synapse::inspector
