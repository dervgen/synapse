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
  std::string bundlePath;           ///< Path to the InspectionBundle dir.
  std::string rhiBackend = "null";  ///< "vulkan", "metal", "d3d12", "null".
  std::string shmName = std::string(kDefaultShmName);
  std::string shmFilePath;  ///< Path for file-backed SHM mapping.
  uint32_t width = 1280;
  uint32_t height = 720;
  uint32_t maxFrames = 0;   ///< 0 = continuous loop; >0 = exit after N frames.
  bool headless = true;     ///< Run without a visible window.
  bool keepShm = false;     ///< Keep SHM segment after exit (for CLI/test verification).
  bool useShmFile = false;  ///< Use file-backed SHM instead of POSIX shm_open.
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
  void requestQuit() noexcept { running_.store(false, std::memory_order_release); }

  /// @brief Process a single JSON command line from the Electron host.
  void handleCommand(std::string_view jsonCmd);

  /// @brief Direct access to SHM server (for testing).
  [[nodiscard]] InspectorShmServer& shmServer() noexcept { return shm_; }
  [[nodiscard]] const InspectorShmServer& shmServer() const noexcept { return shm_; }

  /// @brief Direct render a single frame into SHM (for testing).
  void renderFrame(float deltaTime);

  /// @brief Export current published buffer as a PPM image file.
  [[nodiscard]] bool exportScreenshotPpm(std::string_view outputPath) const;

  /// @brief Diagnostic accessors for testing and inspection.
  [[nodiscard]] size_t vertexCount() const noexcept { return mesh_.vertices.size() / 3; }
  [[nodiscard]] size_t faceCount() const noexcept { return mesh_.faces.size() / 3; }
  [[nodiscard]] DebugViewMode debugViewMode() const noexcept { return debug_view_; }
  [[nodiscard]] bool hasCustomMesh() const noexcept { return has_custom_mesh_; }

  /// @brief Multi-entity mesh management accessors.
  [[nodiscard]] size_t entityCount() const noexcept { return entities_.size(); }
  [[nodiscard]] const std::vector<MeshEntity>& entities() const noexcept { return entities_; }
  [[nodiscard]] const MeshEntity* findEntity(std::string_view name) const noexcept;
  [[nodiscard]] MeshEntity* findEntity(std::string_view name) noexcept;
  bool setEntityVisible(std::string_view name, bool visible) noexcept;
  [[nodiscard]] bool isEntityVisible(std::string_view name) const noexcept;

  /// @brief Active navigation tab & current timeline frame index.
  [[nodiscard]] const std::string& activeTab() const noexcept { return active_tab_; }
  void setActiveTab(std::string_view tab) noexcept;
  [[nodiscard]] uint32_t currentFrame() const noexcept { return current_frame_; }

  /// @brief Dynamically resize viewport and recreate SHM framebuffer.
  [[nodiscard]] bool resizeViewport(uint32_t width, uint32_t height);

  /// @brief FGPP 15-channel AOV container access.
  [[nodiscard]] const FgppAovData& fgppAov() const noexcept { return fgpp_aov_; }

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

  [[nodiscard]] bool validateAndLoadBundle(std::string_view bundlePath);
  void initDefaultMesh();
  bool loadObjMesh(std::string_view objPath, InspectorMesh& outMesh);
  bool loadGlbMesh(std::string_view glbPath, InspectorMesh& outMesh);
  bool loadObjMesh(std::string_view objPath) { return loadObjMesh(objPath, mesh_); }
  bool loadGlbMesh(std::string_view glbPath) { return loadGlbMesh(glbPath, mesh_); }
  bool loadExrAov(const std::string& path);
  bool pollStdinCommands();
};

}  // namespace synapse::inspector
