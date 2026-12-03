/// @file main.cc
/// @brief Entry point for the Data Inspector native rendering subprocess.
///
/// Usage:
///   data-inspector-native [options]
///
/// Options:
///   --rhi=<backend>       RHI backend: vulkan|metal|d3d12|null (default: null)
///   --headless            Run without a visible window (default: true unless --windowed)
///   --windowed            Run in windowed mode
///   --width=<W>           Frame width  (default: 1280)
///   --height=<H>          Frame height (default: 720)
///   --frames=<N>          Exit after rendering N frames (default: 0 = continuous)
///   --shm-name=<name>     SHM region name (default: /inspector-frame)
///   --shm-file=<path>     File-backed SHM path (macOS/Windows; overrides shm_open)
///   --keep-shm            Do not unlink SHM region on exit (for CLI/test inspection)
///   --bundle=<path>       Path to the InspectionBundle directory

#include <charconv>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>

#include "inspector_app.h"

namespace {

[[nodiscard]] std::string get_arg(int argc, char** argv, std::string_view key,
                                  std::string_view fallback = "") {
  const std::string prefix = "--" + std::string(key) + "=";
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg.substr(0, prefix.size()) == prefix) {
      return std::string(arg.substr(prefix.size()));
    }
  }
  return std::string(fallback);
}

[[nodiscard]] bool has_flag(int argc, char** argv, std::string_view flag) {
  const std::string full = "--" + std::string(flag);
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == full) return true;
  }
  return false;
}

[[nodiscard]] bool parse_uint32(std::string_view text, uint32_t& out) noexcept {
  if (text.empty()) return false;
  uint32_t val = 0;
  const char* begin = text.data();
  const char* end = text.data() + text.size();
  auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ec != std::errc() || ptr != end) {
    return false;
  }
  out = val;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  using synapse::inspector::InspectorApp;
  using synapse::inspector::InspectorConfig;
  using synapse::inspector::kDefaultShmName;

  InspectorConfig config;
  config.rhi_backend = get_arg(argc, argv, "rhi", "null");
  config.headless = has_flag(argc, argv, "headless") || !has_flag(argc, argv, "windowed");
  config.keep_shm = has_flag(argc, argv, "keep-shm");
  config.shm_name = get_arg(argc, argv, "shm-name", std::string(kDefaultShmName));
  config.bundle_path = get_arg(argc, argv, "bundle", "");

  // Parse --shm-file=<path> for file-backed shared memory (macOS / Windows).
  const std::string shm_file_arg = get_arg(argc, argv, "shm-file", "");
  if (!shm_file_arg.empty()) {
    config.shm_file_path = shm_file_arg;
    config.use_shm_file = true;
  }

  const std::string w_str = get_arg(argc, argv, "width", "1280");
  const std::string h_str = get_arg(argc, argv, "height", "720");
  const std::string frames_str = get_arg(argc, argv, "frames", "0");

  if (!parse_uint32(w_str, config.width) || !parse_uint32(h_str, config.height)) {
    std::cerr << "[inspector] Invalid width/height: " << w_str << "x" << h_str << "\n";
    return 1;
  }

  if (!parse_uint32(frames_str, config.max_frames)) {
    std::cerr << "[inspector] Invalid frames count: " << frames_str << "\n";
    return 1;
  }

  if (config.width == 0 || config.height == 0 || config.width > synapse::inspector::kMaxDimension ||
      config.height > synapse::inspector::kMaxDimension) {
    std::cerr << "[inspector] Resolution out of range: " << config.width << "x" << config.height
              << "\n";
    return 1;
  }

  std::cerr << "[inspector] Data Inspector Native v0.1.0\n";

  InspectorApp app(std::move(config));

  if (!app.init()) {
    std::cerr << "[inspector] Initialisation failed\n";
    return 1;
  }

  app.run();

  std::cerr << "[inspector] Clean exit\n";
  return 0;
}
