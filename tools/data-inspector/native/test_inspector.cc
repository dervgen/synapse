/// @file test_inspector.cc
/// @brief Unit tests for Data Inspector native application and SHM frame server.

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include <aether/fs/file_utils.h>
#include <aether/fs/filesystem.h>
#include <gtest/gtest.h>

#include "inspector_app.h"
#include "inspector_shm_server.h"

namespace synapse::inspector {

namespace {

// Helper to construct a valid minimal binary GLB buffer containing 1 triangle (3 vertices, 3
// indices).
std::vector<uint8_t> create_minimal_glb() {
  // Triangle vertices: (0, 0, 0), (1, 0, 0), (0, 1, 0) -> 3 * 3 * 4 = 36 bytes
  const float verts[9] = {
      0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f,
  };
  // Indices: 0, 1, 2 (uint16) -> 3 * 2 = 6 bytes + 2 bytes padding = 8 bytes
  const uint16_t indices[3] = {0, 1, 2};

  std::vector<uint8_t> bin_data(44, 0);
  std::memcpy(bin_data.data(), verts, sizeof(verts));
  std::memcpy(bin_data.data() + 36, indices, sizeof(indices));

  std::string json_str = R"({
  "asset": {"version": "2.0"},
  "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
  "accessors": [
    {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
    {"bufferView": 1, "byteOffset": 0, "componentType": 5123, "count": 3, "type": "SCALAR"}
  ],
  "bufferViews": [
    {"buffer": 0, "byteOffset": 0, "byteLength": 36},
    {"buffer": 0, "byteOffset": 36, "byteLength": 6}
  ],
  "buffers": [{"byteLength": 44}]
})";

  // Pad JSON chunk to 4-byte boundary with spaces
  while (json_str.size() % 4 != 0) {
    json_str.push_back(' ');
  }

  const uint32_t json_len = static_cast<uint32_t>(json_str.size());
  const uint32_t bin_len = static_cast<uint32_t>(bin_data.size());
  const uint32_t total_len = 12u + (8u + json_len) + (8u + bin_len);

  std::vector<uint8_t> glb(total_len);
  uint8_t* ptr = glb.data();

  // Header: magic ("glTF"), version 2, totalLength
  const uint32_t magic = 0x46546C67u;
  const uint32_t version = 2u;
  std::memcpy(ptr, &magic, 4);
  std::memcpy(ptr + 4, &version, 4);
  std::memcpy(ptr + 8, &total_len, 4);
  ptr += 12;

  // Chunk 0: JSON (0x4E4F534A)
  const uint32_t json_type = 0x4E4F534Au;
  std::memcpy(ptr, &json_len, 4);
  std::memcpy(ptr + 4, &json_type, 4);
  std::memcpy(ptr + 8, json_str.data(), json_len);
  ptr += 8 + json_len;

  // Chunk 1: BIN (0x004E4942)
  const uint32_t bin_type = 0x004E4942u;
  std::memcpy(ptr, &bin_len, 4);
  std::memcpy(ptr + 4, &bin_type, 4);
  std::memcpy(ptr + 8, bin_data.data(), bin_len);

  return glb;
}

}  // namespace

// ---------------------------------------------------------------------------
// SHM Server Tests
// ---------------------------------------------------------------------------

TEST(InspectorShmServer, BasicOpenClosePublish) {
  InspectorShmServer server;
  const std::string shm_name = "/test-shm-server-basics";
  const uint32_t width = 320;
  const uint32_t height = 240;

  bool ok = server.open(shm_name, width, height, true);
  ASSERT_TRUE(ok) << "Failed to open SHM server";
  EXPECT_TRUE(server.is_open());
  EXPECT_GE(server.total_size(),
            sizeof(InspectorShmHeader) + static_cast<size_t>(width) * height * 4 * 3);

  uint8_t* front = server.front_buffer();
  ASSERT_NE(front, nullptr) << "Front buffer must not be null";

  // Fill front buffer with test pattern
  std::memset(front, 0xAB, static_cast<size_t>(width) * height * 4);

  // Publish frame
  uint64_t frame_num = server.publish_frame(60.0f, 0.0166f, 1);
  EXPECT_EQ(frame_num, 1u) << "First frame should have index 1";

  const uint8_t* pub = server.published_buffer();
  ASSERT_NE(pub, nullptr) << "Published buffer must not be null";
  EXPECT_EQ(pub[0], 0xAB) << "Published buffer byte 0 must match written pattern";
  EXPECT_EQ(pub[width * height * 4 - 1], 0xAB) << "Published buffer end byte must match pattern";

  server.close();
  EXPECT_FALSE(server.is_open());
}

TEST(InspectorShmServer, SeqlockTransitions) {
  InspectorShmServer server;
  const std::string shm_name = "/test-shm-seqlock";
  ASSERT_TRUE(server.open(shm_name, 160, 120, true));

  // Initial state: even (0) -> stable
  EXPECT_EQ(server.sequence_number(), 0u);
  EXPECT_EQ(server.sequence_number() & 1u, 0u);

  // frontBuffer() no longer calls beginFrame() — seqlock stays at 0 (stable)
  uint8_t* buf1 = server.front_buffer();
  ASSERT_NE(buf1, nullptr);
  EXPECT_EQ(server.sequence_number(), 0u);
  EXPECT_EQ(server.sequence_number() & 1u, 0u);  // still even (stable)

  // publishFrame() calls beginFrame() internally then transitions to next even.
  // Sequence: 0 -> 1 (odd/write) -> 2 (even/stable)
  uint64_t f1 = server.publish_frame(60.0f, 0.016f, 0);
  EXPECT_EQ(f1, 1u);
  EXPECT_EQ(server.sequence_number(), 2u);
  EXPECT_EQ(server.sequence_number() & 1u, 0u);  // even!

  // Frame 2: frontBuffer() stays stable
  uint8_t* buf2 = server.front_buffer();
  ASSERT_NE(buf2, nullptr);
  EXPECT_EQ(server.sequence_number(), 2u);
  EXPECT_EQ(server.sequence_number() & 1u, 0u);  // still even

  // Frame 2 publish: 2 -> 3 (odd) -> 4 (even)
  uint64_t f2 = server.publish_frame(59.9f, 0.016f, 1);
  EXPECT_EQ(f2, 2u);
  EXPECT_EQ(server.sequence_number(), 4u);
  EXPECT_EQ(server.sequence_number() & 1u, 0u);  // even!

  server.close();
}

TEST(InspectorShmServer, DimensionLimits) {
  InspectorShmServer server;
  // Overly large dimensions (> kMaxDimension = 8192) must be rejected
  EXPECT_FALSE(server.open("/test-shm-oob-dim", 10000, 100, true));
  EXPECT_FALSE(server.open("/test-shm-oob-dim", 100, 10000, true));
  EXPECT_FALSE(server.open("/test-shm-oob-dim", 0, 100, true));
  EXPECT_FALSE(server.open("/test-shm-oob-dim", 100, 0, true));
}

TEST(InspectorShmServer, FileBackedShmOpenPublish) {
  InspectorShmServer server;
  auto tmp_file = std::filesystem::temp_directory_path() / "test-insp-file-shm.bin";
  std::error_code ec;
  std::filesystem::remove(tmp_file, ec);

  const uint32_t width = 64;
  const uint32_t height = 64;
  bool ok = server.open_file(tmp_file.string(), width, height);
  ASSERT_TRUE(ok) << "openFile failed on: " << tmp_file.string();
  EXPECT_TRUE(server.is_open());

  uint8_t* front = server.front_buffer();
  ASSERT_NE(front, nullptr);
  std::memset(front, 0x5A, static_cast<size_t>(width) * height * 4);

  uint64_t frame_num = server.publish_frame(30.0f, 0.033f, 0);
  EXPECT_EQ(frame_num, 1u);

  const uint8_t* pub = server.published_buffer();
  ASSERT_NE(pub, nullptr);
  EXPECT_EQ(pub[0], 0x5A);

  server.close();
  EXPECT_FALSE(server.is_open());
  std::filesystem::remove(tmp_file, ec);
}

// ---------------------------------------------------------------------------
// Inspector App Lifecycle & AOV Tests
// ---------------------------------------------------------------------------

TEST(InspectorApp, LifecycleAndAovs) {
  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-app-aov";
  cfg.width = 320;
  cfg.height = 240;
  cfg.max_frames = 2;
  cfg.headless = true;
  cfg.keep_shm = false;

  InspectorApp app(cfg);
  bool init_ok = app.init();
  ASSERT_TRUE(init_ok) << "InspectorApp::init failed";

  // Test commands
  app.handle_command(R"({"type":"camera","action":"orbit","dx":15.0,"dy":10.0})");
  app.handle_command(R"({"type":"camera","action":"zoom","dy":-5.0})");
  app.handle_command(R"({"type":"camera","action":"pan","dx":2.0,"dy":1.0})");

  // Test all 8 AOV debug views including Albedo and Motion
  const char* views[] = {"lit",         "wireframe", "normal", "depth",
                         "cryptomatte", "uv",        "albedo", "motion"};
  for (const char* v : views) {
    std::string cmd = std::string(R"({"type":"set_debug_view","mode":")") + v + R"("})";
    app.handle_command(cmd);

    // Render frame for each view mode
    app.render_frame(0.016f);
    app.shm_server().publish_frame(60.0f, 0.016f);

    const uint8_t* pixels = app.shm_server().published_buffer();
    ASSERT_NE(pixels, nullptr) << "Pixels must be valid for view: " << v;

    // Assert rendered pixels contain non-background content (background is 16, 20, 28)
    bool has_non_zero = false;
    for (size_t i = 0; i < cfg.width * cfg.height * 4; ++i) {
      if (pixels[i] != 0 && pixels[i] != 16 && pixels[i] != 20 && pixels[i] != 28) {
        has_non_zero = true;
        break;
      }
    }
    EXPECT_TRUE(has_non_zero) << "Rendered AOV frame must contain valid non-zero content for view: "
                              << v;
  }

  // Test screenshot export
  const std::string tmp_ppm = ::testing::TempDir() + "/test_viewport_screenshot.ppm";
  bool export_ok = app.export_screenshot_ppm(tmp_ppm);
  EXPECT_TRUE(export_ok) << "exportScreenshotPpm failed";
  EXPECT_TRUE(aether::fs::exists(tmp_ppm)) << "PPM file does not exist";
  EXPECT_GT(aether::fs::get_file_size(tmp_ppm).value_or(0), 1000u) << "PPM file too small";
  (void)aether::fs::remove(tmp_ppm);

  // Run the loop for remaining frames
  app.run();
}

TEST(InspectorApp, SafeJsonHandling) {
  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-safe-json";
  cfg.width = 160;
  cfg.height = 120;
  cfg.headless = true;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init());

  // Malformed JSON strings must not crash or trigger abort
  app.handle_command("{bad json syntax");
  app.handle_command("");
  app.handle_command("   \r\n  ");

  // Invalid types under -fno-exceptions must return ok:false rather than aborting
  app.handle_command(R"({"type": 12345})");
  app.handle_command(R"({"type": "camera", "action": false, "dx": "bad", "dy": null})");
  app.handle_command(R"({"type": "set_debug_view", "mode": 9999})");
  app.handle_command(R"({"type": "set_entity_visible", "visible": "not_a_bool"})");
  app.handle_command(R"({"type": "nonexistent_command"})");

  app.render_frame(0.016f);
  EXPECT_NE(app.shm_server().front_buffer(), nullptr);
}

// ---------------------------------------------------------------------------
// Bundle Manifest Loading
// ---------------------------------------------------------------------------

TEST(InspectorApp, BundleManifestLoading) {
  const std::string bundle_dir = ::testing::TempDir() + "/test_native_bundle_obj";
  (void)aether::fs::remove_all(bundle_dir);
  (void)aether::fs::create_directories(bundle_dir);

  const std::string manifest_content = R"({
  "schema_version": "synapse.bundle.v1.0",
  "bundle_id": "test_native_001",
  "sources": {
    "source_model": {
      "path": "source/test_cube.obj",
      "media_type": "model/obj"
    }
  }
})";

  (void)aether::fs::write_all_text(bundle_dir + "/bundle.json", manifest_content);

  // Create OBJ model
  (void)aether::fs::create_directories(bundle_dir + "/source");
  (void)aether::fs::write_all_text(bundle_dir + "/source/test_cube.obj",
                                   "v -0.5 -0.5 0.0\n"
                                   "v  0.5 -0.5 0.0\n"
                                   "v  0.0  0.5 0.0\n"
                                   "f 1 2 3\n");

  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-bundle-load";
  cfg.bundle_path = bundle_dir;
  cfg.width = 160;
  cfg.height = 120;
  cfg.max_frames = 1;
  cfg.headless = true;

  InspectorApp app(cfg);
  bool ok = app.init();
  ASSERT_TRUE(ok) << "Failed to load bundle in app.init";
  EXPECT_TRUE(app.has_custom_mesh());
  EXPECT_EQ(app.vertex_count(), 3u);
  EXPECT_EQ(app.face_count(), 1u);

  app.render_frame(0.016f);
  app.shm_server().publish_frame(60.0f, 0.016f);
  const uint8_t* pixels = app.shm_server().published_buffer();
  EXPECT_NE(pixels, nullptr);

  // Clean up
  (void)aether::fs::remove_all(bundle_dir);
}

TEST(InspectorApp, GlbLoaderValidAndStub) {
  const std::string bundle_dir = ::testing::TempDir() + "/test_native_bundle_glb";
  (void)aether::fs::remove_all(bundle_dir);
  (void)aether::fs::create_directories(bundle_dir + "/source");

  // 1. Create valid GLB
  const auto glb_bytes = create_minimal_glb();
  std::ofstream ofs(bundle_dir + "/source/model.glb", std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(glb_bytes.data()),
            static_cast<std::streamsize>(glb_bytes.size()));
  ofs.close();

  const std::string manifest_content = R"({
  "schema_version": "inspection.v1.0",
  "bundle_id": "test_glb_001",
  "sources": {
    "source_model": "source/model.glb"
  }
})";
  (void)aether::fs::write_all_text(bundle_dir + "/bundle.json", manifest_content);

  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-glb-load";
  cfg.bundle_path = bundle_dir;
  cfg.width = 160;
  cfg.height = 120;
  cfg.headless = true;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init());
  EXPECT_TRUE(app.has_custom_mesh());
  EXPECT_EQ(app.vertex_count(), 3u);
  EXPECT_EQ(app.face_count(), 1u);

  // 2. Test 12-byte stub GLB (minimal fixture): falls back safely to default cube without crash
  std::ofstream stub_ofs(bundle_dir + "/source/stub.glb", std::ios::binary);
  const uint32_t stub_header[3] = {0x46546C67u, 2u, 12u};
  stub_ofs.write(reinterpret_cast<const char*>(stub_header), 12);
  stub_ofs.close();

  const std::string stub_manifest = R"({
  "schema_version": "inspection.v1.0",
  "bundle_id": "test_stub_001",
  "sources": {
    "source_model": "source/stub.glb"
  }
})";
  (void)aether::fs::write_all_text(bundle_dir + "/bundle.json", stub_manifest);

  // Reload bundle
  app.handle_command(R"({"type":"load_bundle","path":")" + bundle_dir + R"("})");
  EXPECT_FALSE(app.has_custom_mesh());
  EXPECT_EQ(app.vertex_count(), 8u);  // default cube

  (void)aether::fs::remove_all(bundle_dir);
}

TEST(InspectorApp, PathTraversalRejected) {
  const std::string bundle_dir = ::testing::TempDir() + "/test_traversal_bundle";
  (void)aether::fs::remove_all(bundle_dir);
  (void)aether::fs::create_directories(bundle_dir);

  const std::string manifest_content = R"({
  "sources": {
    "bad_parent": "../../etc/shadow.obj",
    "bad_abs": "/etc/passwd.obj"
  }
})";
  (void)aether::fs::write_all_text(bundle_dir + "/bundle.json", manifest_content);

  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-traversal";
  cfg.bundle_path = bundle_dir;
  cfg.width = 64;
  cfg.height = 64;
  cfg.headless = true;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init());
  // Path traversal rejected -> safely falls back to default cube
  EXPECT_FALSE(app.has_custom_mesh());
  EXPECT_EQ(app.vertex_count(), 8u);

  (void)aether::fs::remove_all(bundle_dir);
}

// ---------------------------------------------------------------------------
// OBJ Loader: Out-of-bounds, negative, quad/ngon indices
// ---------------------------------------------------------------------------

TEST(InspectorApp, ObjLoaderOutOfBoundsIndices) {
  const std::string bundle_dir = ::testing::TempDir() + "/test_oob_bundle";
  (void)aether::fs::remove_all(bundle_dir);
  (void)aether::fs::create_directories(bundle_dir + "/source");

  (void)aether::fs::write_all_text(bundle_dir + "/bundle.json",
                                   R"({"sources":{"model":{"path":"source/bad.obj"}}})");

  // OBJ with out-of-bounds positive index (9999) and negative relative index
  (void)aether::fs::write_all_text(bundle_dir + "/source/bad.obj",
                                   "v 0.0 0.0 0.0\n"
                                   "v 1.0 0.0 0.0\n"
                                   "v 0.5 1.0 0.0\n"
                                   "v 0.5 0.5 1.0\n"
                                   "f 1 2 9999\n"   // out-of-bounds: should be dropped
                                   "f -4 -3 -2\n"   // negative relative: valid (resolves to 0 1 2)
                                   "f 1 2 3 4\n");  // quad: should be fan-triangulated

  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-oob";
  cfg.bundle_path = bundle_dir;
  cfg.width = 64;
  cfg.height = 64;
  cfg.max_frames = 1;
  cfg.headless = true;

  InspectorApp app(cfg);
  bool ok = app.init();
  ASSERT_TRUE(ok) << "init must not crash on OBJ with OOB indices";

  // Render a frame — must not SIGSEGV
  app.render_frame(0.016f);
  app.shm_server().publish_frame(60.0f, 0.016f);
  const uint8_t* pixels = app.shm_server().published_buffer();
  EXPECT_NE(pixels, nullptr);

  (void)aether::fs::remove_all(bundle_dir);
}

// ---------------------------------------------------------------------------
// Clean Fast Destruction (no deadlock)
// ---------------------------------------------------------------------------

TEST(InspectorApp, CleanFastDestruction) {
  auto t0 = std::chrono::steady_clock::now();
  {
    InspectorConfig cfg;
    cfg.shm_name = "/test-insp-destruct";
    cfg.width = 64;
    cfg.height = 64;
    cfg.headless = true;

    InspectorApp app(cfg);
    bool ok = app.init();
    ASSERT_TRUE(ok);
    app.request_quit();
  }
  auto t1 = std::chrono::steady_clock::now();
  auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

  EXPECT_LT(elapsed_ms, 500) << "Destructor took too long (> 500ms), possible deadlock";
}

// ---------------------------------------------------------------------------
// GLB Loader: Integer Overflow & Malicious Input Tests (PR-136)
// ---------------------------------------------------------------------------

namespace {

/// Helper: build a GLB with crafted JSON accessor fields to test overflow guards.
/// The BIN chunk is a small valid buffer; the JSON declares oversized counts
/// that would cause heap OOB reads if not checked.
std::vector<uint8_t> create_malicious_glb(const std::string& accessor_json) {
  // Minimal BIN chunk: 48 bytes (enough for 4 floats of VEC3 + 6 uint16 indices)
  std::vector<uint8_t> bin_data(48, 0);
  // Write 1 valid triangle vertex at offset 0
  const float verts[3] = {0.0f, 0.0f, 0.0f};
  std::memcpy(bin_data.data(), verts, sizeof(verts));

  std::string json_str = accessor_json;
  // Pad JSON to 4-byte alignment
  while (json_str.size() % 4 != 0)
    json_str.push_back(' ');

  const uint32_t json_len = static_cast<uint32_t>(json_str.size());
  const uint32_t bin_len = static_cast<uint32_t>(bin_data.size());
  const uint32_t total_len = 12u + (8u + json_len) + (8u + bin_len);

  std::vector<uint8_t> glb(total_len);
  uint8_t* ptr = glb.data();

  const uint32_t magic = 0x46546C67u;
  const uint32_t version = 2u;
  std::memcpy(ptr, &magic, 4);
  std::memcpy(ptr + 4, &version, 4);
  std::memcpy(ptr + 8, &total_len, 4);
  ptr += 12;

  const uint32_t json_type = 0x4E4F534Au;
  std::memcpy(ptr, &json_len, 4);
  std::memcpy(ptr + 4, &json_type, 4);
  std::memcpy(ptr + 8, json_str.data(), json_len);
  ptr += 8 + json_len;

  const uint32_t bin_type = 0x004E4942u;
  std::memcpy(ptr, &bin_len, 4);
  std::memcpy(ptr + 4, &bin_type, 4);
  std::memcpy(ptr + 8, bin_data.data(), bin_len);

  return glb;
}

}  // namespace

TEST(InspectorApp, GlbOverflowIdxCount0x40000001) {
  // rawIdxCount = 0x40000001: multiplied by 4 (sizeof uint32) in uint32_t
  // yields 0x00000004 (wraps around), which would pass a naive size check.
  // The fix must reject this via kMaxMeshIndices (48M) upper bound.
  const std::string json = R"({
    "asset": {"version": "2.0"},
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
    "accessors": [
      {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 1, "type": "VEC3"},
      {"bufferView": 1, "byteOffset": 0, "componentType": 5125, "count": 1073741825, "type": "SCALAR"}
    ],
    "bufferViews": [
      {"buffer": 0, "byteOffset": 0, "byteLength": 12},
      {"buffer": 0, "byteOffset": 12, "byteLength": 4}
    ],
    "buffers": [{"byteLength": 48}]
  })";

  const std::string bundle_dir = ::testing::TempDir() + "/test_glb_overflow_idx";
  (void)aether::fs::remove_all(bundle_dir);
  (void)aether::fs::create_directories(bundle_dir + "/source");

  auto glb_bytes = create_malicious_glb(json);
  std::ofstream ofs(bundle_dir + "/source/evil.glb", std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(glb_bytes.data()),
            static_cast<std::streamsize>(glb_bytes.size()));
  ofs.close();

  (void)aether::fs::write_all_text(bundle_dir + "/bundle.json",
                                   R"({"sources":{"model":"source/evil.glb"}})");

  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-overflow-idx";
  cfg.bundle_path = bundle_dir;
  cfg.width = 64;
  cfg.height = 64;
  cfg.headless = true;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init()) << "init must not crash on overflow GLB";
  // Overflow GLB should be rejected -> falls back to default cube
  EXPECT_FALSE(app.has_custom_mesh());
  EXPECT_EQ(app.vertex_count(), 8u);  // default cube

  // Rendering must not SIGSEGV
  app.render_frame(0.016f);
  app.shm_server().publish_frame(60.0f, 0.016f);
  EXPECT_NE(app.shm_server().published_buffer(), nullptr);

  (void)aether::fs::remove_all(bundle_dir);
}

TEST(InspectorApp, GlbOverflowByteOffsetWraparound) {
  // 64-bit byteOffset wraparound: posViewOffset + posAccOffset overflows
  // when both are near SIZE_MAX/2. The fix must use overflow-safe addition.
  const std::string json = R"({
    "asset": {"version": "2.0"},
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
    "accessors": [
      {"bufferView": 0, "byteOffset": 9223372036854775807, "componentType": 5126, "count": 3, "type": "VEC3"}
    ],
    "bufferViews": [
      {"buffer": 0, "byteOffset": 9223372036854775807, "byteLength": 36}
    ],
    "buffers": [{"byteLength": 48}]
  })";

  const std::string bundle_dir = ::testing::TempDir() + "/test_glb_offset_wrap";
  (void)aether::fs::remove_all(bundle_dir);
  (void)aether::fs::create_directories(bundle_dir + "/source");

  auto glb_bytes = create_malicious_glb(json);
  std::ofstream ofs(bundle_dir + "/source/evil.glb", std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(glb_bytes.data()),
            static_cast<std::streamsize>(glb_bytes.size()));
  ofs.close();

  (void)aether::fs::write_all_text(bundle_dir + "/bundle.json",
                                   R"({"sources":{"model":"source/evil.glb"}})");

  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-offset-wrap";
  cfg.bundle_path = bundle_dir;
  cfg.width = 64;
  cfg.height = 64;
  cfg.headless = true;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init()) << "init must not crash on byteOffset wraparound GLB";
  EXPECT_FALSE(app.has_custom_mesh());
  EXPECT_EQ(app.vertex_count(), 8u);

  app.render_frame(0.016f);
  EXPECT_NE(app.shm_server().front_buffer(), nullptr);

  (void)aether::fs::remove_all(bundle_dir);
}

TEST(InspectorApp, GlbNegativeByteStride) {
  // Negative byteStride: must be rejected (the fix checks rawByteStride < 0).
  const std::string json = R"({
    "asset": {"version": "2.0"},
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
    "accessors": [
      {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3"}
    ],
    "bufferViews": [
      {"buffer": 0, "byteOffset": 0, "byteLength": 36, "byteStride": -12}
    ],
    "buffers": [{"byteLength": 48}]
  })";

  const std::string bundle_dir = ::testing::TempDir() + "/test_glb_neg_stride";
  (void)aether::fs::remove_all(bundle_dir);
  (void)aether::fs::create_directories(bundle_dir + "/source");

  auto glb_bytes = create_malicious_glb(json);
  std::ofstream ofs(bundle_dir + "/source/evil.glb", std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(glb_bytes.data()),
            static_cast<std::streamsize>(glb_bytes.size()));
  ofs.close();

  (void)aether::fs::write_all_text(bundle_dir + "/bundle.json",
                                   R"({"sources":{"model":"source/evil.glb"}})");

  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-neg-stride";
  cfg.bundle_path = bundle_dir;
  cfg.width = 64;
  cfg.height = 64;
  cfg.headless = true;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init()) << "init must not crash on negative byteStride GLB";
  EXPECT_FALSE(app.has_custom_mesh());
  EXPECT_EQ(app.vertex_count(), 8u);

  app.render_frame(0.016f);
  EXPECT_NE(app.shm_server().front_buffer(), nullptr);

  (void)aether::fs::remove_all(bundle_dir);
}

// ---------------------------------------------------------------------------
// PR-146: Multi-Entity, Tabs, Resize, Export ACK Tests
// ---------------------------------------------------------------------------

TEST(InspectorApp, MultiEntitySlots) {
  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-multi-entity";
  cfg.width = 64;
  cfg.height = 64;
  cfg.headless = true;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init());

  // Default: no custom entities.
  EXPECT_EQ(app.entity_count(), 0u);
  EXPECT_EQ(app.find_entity("source"), nullptr);
  EXPECT_FALSE(app.is_entity_visible("source"));

  // After loading a bundle with a source mesh, an entity should exist.
  const std::string bundle_dir = ::testing::TempDir() + "/test_multi_entity";
  (void)aether::fs::remove_all(bundle_dir);
  (void)aether::fs::create_directories(bundle_dir + "/source");

  auto glb_data = create_minimal_glb();
  std::ofstream ofs(bundle_dir + "/source/model.glb", std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(glb_data.data()),
            static_cast<std::streamsize>(glb_data.size()));
  ofs.close();

  (void)aether::fs::write_all_text(bundle_dir + "/bundle.json",
                                   R"({"sources":{"source_model":"source/model.glb"}})");

  app.handle_command(R"({"type":"load_bundle","path":")" + bundle_dir + R"("})");
  EXPECT_GE(app.entity_count(), 1u);
  EXPECT_NE(app.find_entity("source"), nullptr);
  EXPECT_TRUE(app.is_entity_visible("source"));

  // Toggle visibility.
  EXPECT_TRUE(app.set_entity_visible("source", false));
  EXPECT_FALSE(app.is_entity_visible("source"));
  EXPECT_TRUE(app.set_entity_visible("source", true));
  EXPECT_TRUE(app.is_entity_visible("source"));

  // Non-existent entity.
  EXPECT_FALSE(app.set_entity_visible("nonexistent", false));

  (void)aether::fs::remove_all(bundle_dir);
}

TEST(InspectorApp, ActiveTabSwitching) {
  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-tabs";
  cfg.width = 64;
  cfg.height = 64;
  cfg.headless = true;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init());

  EXPECT_EQ(app.active_tab(), "source");

  app.set_active_tab("animation");
  EXPECT_EQ(app.active_tab(), "animation");

  app.set_active_tab("video");
  EXPECT_EQ(app.active_tab(), "video");

  app.set_active_tab("comparison");
  EXPECT_EQ(app.active_tab(), "comparison");

  // Invalid tab: stays at current.
  app.set_active_tab("invalid_tab");
  EXPECT_EQ(app.active_tab(), "comparison");

  app.set_active_tab("source");
  EXPECT_EQ(app.active_tab(), "source");
}

TEST(InspectorApp, ResizeViewport) {
  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-resize";
  cfg.width = 64;
  cfg.height = 64;
  cfg.headless = true;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init());

  // Same size: should succeed without reopening.
  EXPECT_TRUE(app.resize_viewport(64, 64));

  // Valid resize.
  EXPECT_TRUE(app.resize_viewport(128, 96));

  // After resize, rendering should not crash.
  app.render_frame(0.016f);
  EXPECT_NE(app.shm_server().front_buffer(), nullptr);

  // Invalid resize: zero or too large.
  EXPECT_FALSE(app.resize_viewport(0, 100));
  EXPECT_FALSE(app.resize_viewport(100, 0));
  EXPECT_FALSE(app.resize_viewport(9000, 100));
}

TEST(InspectorApp, HandleCommandSelectTab) {
  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-cmd-tab";
  cfg.width = 64;
  cfg.height = 64;
  cfg.headless = true;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init());

  app.handle_command(R"({"type":"select_tab","tab":"video"})");
  EXPECT_EQ(app.active_tab(), "video");

  app.handle_command(R"({"type":"select_tab","tab":"comparison"})");
  EXPECT_EQ(app.active_tab(), "comparison");
}

TEST(InspectorApp, HandleCommandResize) {
  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-cmd-resize";
  cfg.width = 64;
  cfg.height = 64;
  cfg.headless = true;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init());

  app.handle_command(R"({"type":"resize","width":256,"height":128})");
  // After resize, renderFrame should work without crash.
  app.render_frame(0.016f);
  EXPECT_NE(app.shm_server().front_buffer(), nullptr);
}

TEST(InspectorApp, ExportScreenshotPpmAck) {
  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-screenshot-ack";
  cfg.width = 32;
  cfg.height = 32;
  cfg.headless = true;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init());
  app.render_frame(0.016f);
  app.shm_server().publish_frame(60.0f, 0.016f);

  const std::string out_path = ::testing::TempDir() + "/test_screenshot.ppm";
  EXPECT_TRUE(app.export_screenshot_ppm(out_path));

  // Verify the file exists and has PPM header.
  std::ifstream ifs(out_path, std::ios::binary);
  ASSERT_TRUE(ifs.is_open());
  std::string header;
  std::getline(ifs, header);
  EXPECT_EQ(header, "P6");
  ifs.close();
  std::filesystem::remove(out_path);
}

// ---------------------------------------------------------------------------
// PR-149: Fuzz and Malformed Binary / ASan / UBSan Gate
// ---------------------------------------------------------------------------

TEST(InspectorApp, GlbFuzzTruncatedByteStreams) {
  const std::vector<uint8_t> valid_glb = create_minimal_glb();
  ASSERT_GT(valid_glb.size(), 20u);

  const std::string bundle_dir = ::testing::TempDir() + "/test_fuzz_trunc_glb";
  (void)aether::fs::remove_all(bundle_dir);
  (void)aether::fs::create_directories(bundle_dir + "/source");

  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-fuzz-trunc";
  cfg.headless = true;
  cfg.width = 64;
  cfg.height = 64;
  InspectorApp app(cfg);
  ASSERT_TRUE(app.init());

  for (size_t len = 0; len < valid_glb.size(); len += (len < 32 ? 1 : 11)) {
    const std::string model_path = bundle_dir + "/source/model.glb";
    std::ofstream out(model_path, std::ios::binary);
    if (len > 0) {
      out.write(reinterpret_cast<const char*>(valid_glb.data()), static_cast<std::streamsize>(len));
    }
    out.close();

    (void)aether::fs::write_all_text(bundle_dir + "/bundle.json",
                                     R"({"sources":{"model":"source/model.glb"}})");

    app.handle_command(R"({"type":"load_bundle","path":")" + bundle_dir + R"("})");
    EXPECT_FALSE(app.has_custom_mesh());
    EXPECT_EQ(app.vertex_count(), 8u);
  }
  (void)aether::fs::remove_all(bundle_dir);
}

TEST(InspectorApp, GlbFuzzIntegerOverflowAccessors) {
  const std::string bundle_dir = ::testing::TempDir() + "/test_fuzz_overflow_glb";
  (void)aether::fs::remove_all(bundle_dir);
  (void)aether::fs::create_directories(bundle_dir + "/source");

  const std::string evil_json = R"({
    "asset": {"version": "2.0"},
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
    "accessors": [
      {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 4294967295, "type": "VEC3"},
      {"bufferView": 1, "byteOffset": 0, "componentType": 5123, "count": 4294967295, "type": "SCALAR"}
    ],
    "bufferViews": [
      {"buffer": 0, "byteOffset": 0, "byteLength": 36},
      {"buffer": 0, "byteOffset": 36, "byteLength": 6}
    ],
    "buffers": [{"byteLength": 44}]
  })";

  auto evil_glb = create_malicious_glb(evil_json);
  const std::string model_path = bundle_dir + "/source/evil.glb";
  std::ofstream out(model_path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(evil_glb.data()),
            static_cast<std::streamsize>(evil_glb.size()));
  out.close();

  (void)aether::fs::write_all_text(bundle_dir + "/bundle.json",
                                   R"({"sources":{"model":"source/evil.glb"}})");

  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-fuzz-overflow";
  cfg.bundle_path = bundle_dir;
  cfg.headless = true;
  cfg.width = 64;
  cfg.height = 64;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init());
  EXPECT_FALSE(app.has_custom_mesh());
  EXPECT_EQ(app.vertex_count(), 8u);
  (void)aether::fs::remove_all(bundle_dir);
}

TEST(InspectorApp, DegeneratePolygonMeshes) {
  const std::string bundle_dir = ::testing::TempDir() + "/test_fuzz_degen_glb";
  (void)aether::fs::remove_all(bundle_dir);
  (void)aether::fs::create_directories(bundle_dir + "/source");

  const float verts[9] = {
      std::numeric_limits<float>::quiet_NaN(),
      0.0f,
      0.0f,
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      0.0f,
      0.0f,
      0.0f,
      0.0f,
  };
  const uint16_t indices[3] = {0, 0, 0};

  std::vector<uint8_t> bin_data(44, 0);
  std::memcpy(bin_data.data(), verts, sizeof(verts));
  std::memcpy(bin_data.data() + 36, indices, sizeof(indices));

  std::string json_str = R"({
  "asset": {"version": "2.0"},
  "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
  "accessors": [
    {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
    {"bufferView": 1, "byteOffset": 0, "componentType": 5123, "count": 3, "type": "SCALAR"}
  ],
  "bufferViews": [
    {"buffer": 0, "byteOffset": 0, "byteLength": 36},
    {"buffer": 0, "byteOffset": 36, "byteLength": 6}
  ],
  "buffers": [{"byteLength": 44}]
})";

  while (json_str.size() % 4 != 0)
    json_str.push_back(' ');
  const uint32_t json_len = static_cast<uint32_t>(json_str.size());
  const uint32_t bin_len = static_cast<uint32_t>(bin_data.size());
  const uint32_t total_len = 12u + (8u + json_len) + (8u + bin_len);

  std::vector<uint8_t> glb(total_len);
  uint8_t* ptr = glb.data();
  const uint32_t magic = 0x46546C67u;
  const uint32_t version = 2u;
  std::memcpy(ptr, &magic, 4);
  std::memcpy(ptr + 4, &version, 4);
  std::memcpy(ptr + 8, &total_len, 4);
  ptr += 12;

  const uint32_t json_type = 0x4E4F534Au;
  std::memcpy(ptr, &json_len, 4);
  std::memcpy(ptr + 4, &json_type, 4);
  std::memcpy(ptr + 8, json_str.data(), json_len);
  ptr += 8 + json_len;

  const uint32_t bin_type = 0x004E4942u;
  std::memcpy(ptr, &bin_len, 4);
  std::memcpy(ptr + 4, &bin_type, 4);
  std::memcpy(ptr + 8, bin_data.data(), bin_len);

  const std::string model_path = bundle_dir + "/source/degen.glb";
  std::ofstream out(model_path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(glb.data()), static_cast<std::streamsize>(glb.size()));
  out.close();

  (void)aether::fs::write_all_text(bundle_dir + "/bundle.json",
                                   R"({"sources":{"model":"source/degen.glb"}})");

  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-fuzz-degen";
  cfg.bundle_path = bundle_dir;
  cfg.headless = true;
  cfg.width = 64;
  cfg.height = 64;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init());
  app.render_frame(0.016f);
  (void)aether::fs::remove_all(bundle_dir);
}

TEST(InspectorApp, ConsecutiveResizesStrictlyIncrementGeneration) {
  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-3-resizes";
  cfg.width = 32;
  cfg.height = 32;
  cfg.headless = true;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init());
  EXPECT_EQ(app.shm_server().generation(), 0u);

  ASSERT_TRUE(app.resize_viewport(64, 48));
  EXPECT_EQ(app.shm_server().generation(), 1u);

  ASSERT_TRUE(app.resize_viewport(96, 64));
  EXPECT_EQ(app.shm_server().generation(), 2u);

  ASSERT_TRUE(app.resize_viewport(128, 72));
  EXPECT_EQ(app.shm_server().generation(), 3u);

  app.render_frame(0.016f);
  EXPECT_NE(app.shm_server().front_buffer(), nullptr);
}

TEST(InspectorApp, SeekFrameAndRoughnessMetallicMode) {
  InspectorConfig cfg;
  cfg.shm_name = "/test-insp-seek-rm";
  cfg.width = 32;
  cfg.height = 32;
  cfg.headless = true;

  InspectorApp app(cfg);
  ASSERT_TRUE(app.init());

  app.handle_command(R"({"type":"seek_frame","frame":42})");
  EXPECT_EQ(app.current_frame(), 42u);

  app.handle_command(R"({"type":"set_debug_view","mode":"roughness_metallic"})");
  EXPECT_EQ(app.debug_view_mode(), DebugViewMode::kRoughnessMetallic);
  app.render_frame(0.016f);
}

}  // namespace synapse::inspector
