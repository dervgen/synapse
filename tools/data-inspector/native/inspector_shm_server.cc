/// @file inspector_shm_server.cc
/// @brief Shared-memory frame server backed by @aether//pal:shm and @aether//fs with strict Seqlock.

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

[[nodiscard]] size_t computeTotalSize(uint32_t w, uint32_t h) noexcept {
  const size_t frameBytes = static_cast<size_t>(w) * h * 4u;  // RGBA8
  return sizeof(InspectorShmHeader) + frameBytes * kShmBufferCount;
}

}  // namespace

InspectorShmServer::~InspectorShmServer() {
  close();
}

InspectorShmHeader* InspectorShmServer::headerMut() noexcept {
  if (mmap_file_.isOpen()) {
    return mmap_file_.as<InspectorShmHeader>();
  }
  if (shm_.isValid()) {
    return shm_.as<InspectorShmHeader>(0);
  }
  return nullptr;
}

const InspectorShmHeader* InspectorShmServer::header() const noexcept {
  if (mmap_file_.isOpen()) {
    return mmap_file_.as<InspectorShmHeader>();
  }
  if (shm_.isValid()) {
    return shm_.as<InspectorShmHeader>(0);
  }
  return nullptr;
}

uint8_t* InspectorShmServer::byteAt(size_t offset) noexcept {
  if (mmap_file_.isOpen()) {
    if (offset >= mmap_file_.size()) return nullptr;
    return mmap_file_.data() + offset;
  }
  if (shm_.isValid()) {
    return shm_.as<uint8_t>(offset);
  }
  return nullptr;
}

const uint8_t* InspectorShmServer::byteAt(size_t offset) const noexcept {
  if (mmap_file_.isOpen()) {
    if (offset >= mmap_file_.size()) return nullptr;
    return mmap_file_.data() + offset;
  }
  if (shm_.isValid()) {
    return shm_.as<uint8_t>(offset);
  }
  return nullptr;
}

void InspectorShmServer::initializeHeader(uint32_t width, uint32_t height,
                                          size_t requiredSize) noexcept {
  void* base = byteAt(0);
  std::memset(base, 0, requiredSize);
  auto* hdr = new (base) InspectorShmHeader();
  hdr->magic = kInspectorShmMagic;
  hdr->version = kInspectorShmVersion;
  hdr->width = width;
  hdr->height = height;
  hdr->writeIdx.store(0u, std::memory_order_relaxed);
  hdr->bufferCount = kShmBufferCount;
  hdr->frameReady.store(0u, std::memory_order_release);
  hdr->fps.store(0.0f, std::memory_order_relaxed);
  hdr->deltaTime.store(0.0f, std::memory_order_relaxed);
  hdr->debugView.store(0u, std::memory_order_relaxed);
  hdr->generation.store(generation_, std::memory_order_release);
}

bool InspectorShmServer::open(std::string_view name, uint32_t width, uint32_t height,
                              bool unlinkOnClose) {
  close();

  if (width == 0 || height == 0 || width > kMaxDimension || height > kMaxDimension ||
      name.empty()) {
    return false;
  }

  const size_t requiredSize = computeTotalSize(width, height);
  auto shmResult = aether::pal::SharedMemory::create(
      name, requiredSize, aether::pal::ShmCreate::CreateNew, aether::pal::ShmAccess::ReadWrite);
  if (!shmResult.isOk()) {
    return false;
  }

  shm_ = std::move(shmResult.value());
  width_ = width;
  height_ = height;
  staging_idx_ = 0;
  unlink_on_close_ = unlinkOnClose;

  if (!shm_.data() || shm_.size() < requiredSize) {
    close();
    return false;
  }

  initializeHeader(width, height, requiredSize);
  return true;
}

void InspectorShmServer::close() noexcept {
  if (!isOpen()) return;

  const std::string shmName = shm_.isValid() ? std::string(shm_.name()) : std::string();
  const std::string filePathToRemove = shm_file_path_;
  const bool shouldUnlink = unlink_on_close_;

  mmap_file_.close();
  shm_.close();

  if (shouldUnlink) {
    if (!shmName.empty()) {
      (void)aether::pal::SharedMemory::unlink(shmName);
    }
    if (!filePathToRemove.empty()) {
      (void)aether::fs::remove(filePathToRemove);
    }
  }
  shm_file_path_.clear();
  width_ = 0;
  height_ = 0;
  staging_idx_ = 0;
}

bool InspectorShmServer::openFile(std::string_view filePath, uint32_t width, uint32_t height,
                                  bool unlinkOnClose) {
  close();

  if (width == 0 || height == 0 || width > kMaxDimension || height > kMaxDimension ||
      filePath.empty()) {
    return false;
  }

  const size_t requiredSize = computeTotalSize(width, height);
  const std::string pathStr(filePath);

  {
    auto streamRes = aether::fs::NativeFileStream::open(pathStr, aether::fs::FileMode::ReadWrite);
    if (streamRes.isError()) {
      return false;
    }
    auto& stream = streamRes.value();
    auto curSizeRes = stream.size();
    if (curSizeRes.isError()) {
      stream.close();
      return false;
    }
    if (curSizeRes.value() < static_cast<aether::u64>(requiredSize)) {
      const uint8_t zero = 0u;
      if (stream
              .seek(static_cast<aether::i64>(requiredSize - 1u), aether::fs::SeekOrigin::Begin)
              .isError() ||
          stream.write(aether::ByteSpan(&zero, 1u)).isError() || stream.flush().isError()) {
        stream.close();
        return false;
      }
    }
    stream.close();
  }

  auto mapResult = aether::fs::MemoryMappedFile::open(
      pathStr, aether::fs::MapAccess::ReadWrite, 0u, static_cast<aether::u64>(requiredSize));
  if (mapResult.isError()) {
    return false;
  }

  mmap_file_ = std::move(mapResult.value());
  width_ = width;
  height_ = height;
  staging_idx_ = 0;
  unlink_on_close_ = unlinkOnClose;
  shm_file_path_ = pathStr;

  if (!mmap_file_.isOpen() || !mmap_file_.data() || mmap_file_.size() < requiredSize) {
    close();
    return false;
  }

  initializeHeader(width, height, requiredSize);
  return true;
}

void InspectorShmServer::beginFrame() noexcept {
  auto* hdr = headerMut();
  if (!hdr) return;
  uint64_t seq = hdr->frameReady.load(std::memory_order_acquire);
  if ((seq & 1u) == 0u) {
    // Current seq is even (stable) -> transition to odd (write in progress)
    hdr->frameReady.store(seq + 1u, std::memory_order_release);
  }
}

uint8_t* InspectorShmServer::frontBuffer() noexcept {
  if (!isOpen()) return nullptr;
  // Defer the Seqlock odd transition to publishFrame() so rasterization stays lock-free.
  const size_t frameBytes = static_cast<size_t>(width_) * height_ * 4u;
  return byteAt(sizeof(InspectorShmHeader) + frameBytes * staging_idx_);
}

const uint8_t* InspectorShmServer::publishedBuffer() const noexcept {
  const auto* hdr = header();
  if (!hdr) return nullptr;
  const uint32_t pubIdx = hdr->writeIdx.load(std::memory_order_acquire) % kShmBufferCount;
  const size_t frameBytes = static_cast<size_t>(width_) * height_ * 4u;
  return byteAt(sizeof(InspectorShmHeader) + frameBytes * pubIdx);
}

uint64_t InspectorShmServer::publishFrame(float fps, float deltaTime, uint8_t debugView) noexcept {
  auto* hdr = headerMut();
  if (!hdr) return 0;

  beginFrame();

  hdr->fps.store(fps, std::memory_order_relaxed);
  hdr->deltaTime.store(deltaTime, std::memory_order_relaxed);
  hdr->debugView.store(debugView, std::memory_order_relaxed);
  hdr->writeIdx.store(staging_idx_, std::memory_order_relaxed);

  // Full release fence ensures writeIdx is visible before frameReady updates on ARM64/RISC-V.
  std::atomic_thread_fence(std::memory_order_release);

  uint64_t seq = hdr->frameReady.load(std::memory_order_relaxed);
  uint64_t nextEven = (seq | 1u) + 1u;
  hdr->frameReady.store(nextEven, std::memory_order_release);

  staging_idx_ = (staging_idx_ + 1u) % kShmBufferCount;
  return nextEven / 2u;
}

uint64_t InspectorShmServer::sequenceNumber() const noexcept {
  const auto* hdr = header();
  if (!hdr) return 0;
  return hdr->frameReady.load(std::memory_order_acquire);
}

void InspectorShmServer::bumpGeneration() noexcept {
  ++generation_;
  auto* hdr = headerMut();
  if (!hdr) return;
  hdr->generation.store(generation_, std::memory_order_release);
}

}  // namespace synapse::inspector
