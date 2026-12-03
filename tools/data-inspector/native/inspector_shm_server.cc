/// @file inspector_shm_server.cc
/// @brief Shared-memory frame server backed by @aether//pal:shm and @aether//fs with strict
/// Seqlock.

#include "inspector_shm_server.h"

#include <atomic>
#include <cstring>
#include <new>
#include <string>
#include <utility>

#include <aether/fs/file_stream.h>
#include <aether/fs/file_utils.h>

namespace synapse::inspector {

namespace {

[[nodiscard]] size_t compute_total_size(uint32_t w, uint32_t h) noexcept {
  const size_t frame_bytes = static_cast<size_t>(w) * h * 4u;  // RGBA8
  return sizeof(InspectorShmHeader) + frame_bytes * kShmBufferCount;
}

}  // namespace

InspectorShmServer::~InspectorShmServer() {
  close();
}

InspectorShmHeader* InspectorShmServer::header_mut() noexcept {
  if (mmap_file_.is_open()) {
    return mmap_file_.as<InspectorShmHeader>();
  }
  if (shm_.is_valid()) {
    return shm_.as<InspectorShmHeader>(0);
  }
  return nullptr;
}

const InspectorShmHeader* InspectorShmServer::header() const noexcept {
  if (mmap_file_.is_open()) {
    return mmap_file_.as<InspectorShmHeader>();
  }
  if (shm_.is_valid()) {
    return shm_.as<InspectorShmHeader>(0);
  }
  return nullptr;
}

uint8_t* InspectorShmServer::byte_at(size_t offset) noexcept {
  if (mmap_file_.is_open()) {
    if (offset >= mmap_file_.size()) return nullptr;
    return mmap_file_.data() + offset;
  }
  if (shm_.is_valid()) {
    return shm_.as<uint8_t>(offset);
  }
  return nullptr;
}

const uint8_t* InspectorShmServer::byte_at(size_t offset) const noexcept {
  if (mmap_file_.is_open()) {
    if (offset >= mmap_file_.size()) return nullptr;
    return mmap_file_.data() + offset;
  }
  if (shm_.is_valid()) {
    return shm_.as<uint8_t>(offset);
  }
  return nullptr;
}

void InspectorShmServer::initialize_header(uint32_t width, uint32_t height,
                                           size_t required_size) noexcept {
  void* base = byte_at(0);
  std::memset(base, 0, required_size);
  auto* hdr = new (base) InspectorShmHeader();
  hdr->magic = kInspectorShmMagic;
  hdr->version = kInspectorShmVersion;
  hdr->width = width;
  hdr->height = height;
  hdr->write_idx.store(0u, std::memory_order_relaxed);
  hdr->buffer_count = kShmBufferCount;
  hdr->frame_ready.store(0u, std::memory_order_release);
  hdr->fps.store(0.0f, std::memory_order_relaxed);
  hdr->delta_time.store(0.0f, std::memory_order_relaxed);
  hdr->debug_view.store(0u, std::memory_order_relaxed);
  hdr->generation.store(generation_, std::memory_order_release);
}

bool InspectorShmServer::open(std::string_view name, uint32_t width, uint32_t height,
                              bool unlink_on_close) {
  close();

  if (width == 0 || height == 0 || width > kMaxDimension || height > kMaxDimension ||
      name.empty()) {
    return false;
  }

  const size_t required_size = compute_total_size(width, height);
  auto shm_result = aether::pal::SharedMemory::create(
      name, required_size, aether::pal::ShmCreate::kCreateNew, aether::pal::ShmAccess::kReadWrite);
  if (!shm_result.is_ok()) {
    return false;
  }

  shm_ = std::move(shm_result.value());
  width_ = width;
  height_ = height;
  staging_idx_ = 0;
  unlink_on_close_ = unlink_on_close;

  if (!shm_.data() || shm_.size() < required_size) {
    close();
    return false;
  }

  initialize_header(width, height, required_size);
  return true;
}

void InspectorShmServer::close() noexcept {
  if (!is_open()) return;

  const std::string shm_name = shm_.is_valid() ? std::string(shm_.name()) : std::string();
  const std::string file_path_to_remove = shm_file_path_;
  const bool should_unlink = unlink_on_close_;

  mmap_file_.close();
  shm_.close();

  if (should_unlink) {
    if (!shm_name.empty()) {
      (void)aether::pal::SharedMemory::unlink(shm_name);
    }
    if (!file_path_to_remove.empty()) {
      (void)aether::fs::remove(file_path_to_remove);
    }
  }
  shm_file_path_.clear();
  width_ = 0;
  height_ = 0;
  staging_idx_ = 0;
}

bool InspectorShmServer::open_file(std::string_view file_path, uint32_t width, uint32_t height,
                                   bool unlink_on_close) {
  close();

  if (width == 0 || height == 0 || width > kMaxDimension || height > kMaxDimension ||
      file_path.empty()) {
    return false;
  }

  const size_t required_size = compute_total_size(width, height);
  const std::string path_str(file_path);

  {
    auto stream_res =
        aether::fs::NativeFileStream::open(path_str, aether::fs::FileMode::kReadWrite);
    if (stream_res.is_error()) {
      return false;
    }
    auto& stream = stream_res.value();
    auto cur_size_res = stream.size();
    if (cur_size_res.is_error()) {
      stream.close();
      return false;
    }
    if (cur_size_res.value() < static_cast<aether::u64>(required_size)) {
      const uint8_t zero = 0u;
      if (stream.seek(static_cast<aether::i64>(required_size - 1u), aether::fs::SeekOrigin::kBegin)
              .is_error() ||
          stream.write(aether::ByteSpan(&zero, 1u)).is_error() || stream.flush().is_error()) {
        stream.close();
        return false;
      }
    }
    stream.close();
  }

  auto map_result = aether::fs::MemoryMappedFile::open(path_str, aether::fs::MapAccess::kReadWrite,
                                                       0u, static_cast<aether::u64>(required_size));
  if (map_result.is_error()) {
    return false;
  }

  mmap_file_ = std::move(map_result.value());
  width_ = width;
  height_ = height;
  staging_idx_ = 0;
  unlink_on_close_ = unlink_on_close;
  shm_file_path_ = path_str;

  if (!mmap_file_.is_open() || !mmap_file_.data() || mmap_file_.size() < required_size) {
    close();
    return false;
  }

  initialize_header(width, height, required_size);
  return true;
}

void InspectorShmServer::begin_frame() noexcept {
  auto* hdr = header_mut();
  if (!hdr) return;
  uint64_t seq = hdr->frame_ready.load(std::memory_order_acquire);
  if ((seq & 1u) == 0u) {
    // Current seq is even (stable) -> transition to odd (write in progress)
    hdr->frame_ready.store(seq + 1u, std::memory_order_release);
  }
}

uint8_t* InspectorShmServer::front_buffer() noexcept {
  if (!is_open()) return nullptr;
  // Defer the Seqlock odd transition to publishFrame() so rasterization stays lock-free.
  const size_t frame_bytes = static_cast<size_t>(width_) * height_ * 4u;
  return byte_at(sizeof(InspectorShmHeader) + frame_bytes * staging_idx_);
}

const uint8_t* InspectorShmServer::published_buffer() const noexcept {
  const auto* hdr = header();
  if (!hdr) return nullptr;
  const uint32_t pub_idx = hdr->write_idx.load(std::memory_order_acquire) % kShmBufferCount;
  const size_t frame_bytes = static_cast<size_t>(width_) * height_ * 4u;
  return byte_at(sizeof(InspectorShmHeader) + frame_bytes * pub_idx);
}

uint64_t InspectorShmServer::publish_frame(float fps, float delta_time,
                                           uint8_t debug_view) noexcept {
  auto* hdr = header_mut();
  if (!hdr) return 0;

  begin_frame();

  hdr->fps.store(fps, std::memory_order_relaxed);
  hdr->delta_time.store(delta_time, std::memory_order_relaxed);
  hdr->debug_view.store(debug_view, std::memory_order_relaxed);
  hdr->write_idx.store(staging_idx_, std::memory_order_relaxed);

  // Full release fence ensures writeIdx is visible before frameReady updates on ARM64/RISC-V.
  std::atomic_thread_fence(std::memory_order_release);

  uint64_t seq = hdr->frame_ready.load(std::memory_order_relaxed);
  uint64_t next_even = (seq | 1u) + 1u;
  hdr->frame_ready.store(next_even, std::memory_order_release);

  staging_idx_ = (staging_idx_ + 1u) % kShmBufferCount;
  return next_even / 2u;
}

uint64_t InspectorShmServer::sequence_number() const noexcept {
  const auto* hdr = header();
  if (!hdr) return 0;
  return hdr->frame_ready.load(std::memory_order_acquire);
}

void InspectorShmServer::bump_generation() noexcept {
  ++generation_;
  auto* hdr = header_mut();
  if (!hdr) return;
  hdr->generation.store(generation_, std::memory_order_release);
}

}  // namespace synapse::inspector
