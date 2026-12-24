#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "common/FixedPoint.hpp"
#include "common/MatrixView.hpp"
#include "common/PlatformConfig.hpp"
#include "common/Span.hpp"
#include "common/Types.hpp"

// ============================================================================
// AlignedBuffer<T>
// ============================================================================
// RAII heap buffer aligned and zero-padded to CACHE_LINE_BYTES (32 bytes),
// which satisfies both 16-byte DMA alignment and 32-byte D-cache line
// isolation so cache clean/invalidate never aliases neighboring allocations.
// Move-only so ownership transfers cleanly without accidental copies.
template <typename T>
class AlignedBuffer
{
public:
    AlignedBuffer() : rawPtr(nullptr), alignedPtr(nullptr), count(0), allocBytes(0) {}

    explicit AlignedBuffer(size_t length) : rawPtr(nullptr), alignedPtr(nullptr), count(0), allocBytes(0)
    {
        this->resize(length);
    }

    ~AlignedBuffer() { this->release(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : rawPtr(other.rawPtr), alignedPtr(other.alignedPtr), count(other.count), allocBytes(other.allocBytes)
    {
        other.rawPtr = nullptr;
        other.alignedPtr = nullptr;
        other.count = 0;
        other.allocBytes = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept
    {
        if (this != &other)
        {
            this->release();
            this->rawPtr = other.rawPtr;
            this->alignedPtr = other.alignedPtr;
            this->count = other.count;
            this->allocBytes = other.allocBytes;
            other.rawPtr = nullptr;
            other.alignedPtr = nullptr;
            other.count = 0;
            other.allocBytes = 0;
        }
        return *this;
    }

    // Allocates count elements, aligned and zero-padded to CACHE_LINE_BYTES bytes.
    // Returns false on allocation failure (leaving the buffer empty).
    bool resize(size_t length)
    {
        this->release();
        if (length == 0) return true;

        const size_t dataBytes = length * sizeof(T);
        const size_t paddedBytes = alignUp(dataBytes, CACHE_LINE_BYTES);
        // Reserve extra CACHE_LINE_BYTES bytes so we can manually align the
        // returned pointer even on bare-metal newlib without posix_memalign.
        const size_t totalBytes = paddedBytes + CACHE_LINE_BYTES;

        uint8_t* raw = static_cast<uint8_t*>(malloc(totalBytes));
        if (raw == nullptr) return false;

        const uintptr_t rawAddr = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t alignedAddr = alignUp(rawAddr, CACHE_LINE_BYTES);
        uint8_t* aligned = reinterpret_cast<uint8_t*>(alignedAddr);

        // Zero the entire padded region so trailing DMA bytes are deterministic.
        memset(aligned, 0, paddedBytes);

        this->rawPtr = raw;
        this->alignedPtr = reinterpret_cast<T*>(aligned);
        this->count = length;
        this->allocBytes = paddedBytes;
        return true;
    }

    size_t size() const { return this->count; }
    size_t byteSize() const { return this->allocBytes; }
    bool empty() const { return this->count == 0; }

    T* data() { return this->alignedPtr; }
    const T* data() const { return this->alignedPtr; }

    T& operator[](size_t index) { return this->alignedPtr[index]; }
    const T& operator[](size_t index) const { return this->alignedPtr[index]; }

    Span<T> asSpan() { return Span<T>(this->alignedPtr, this->count); }
    Span<const T> asSpan() const { return Span<const T>(this->alignedPtr, this->count); }

    MatrixView<T> asMatrix(size_t rows, size_t cols) { return MatrixView<T>(this->alignedPtr, rows, cols); }
    MatrixView<const T> asMatrix(size_t rows, size_t cols) const
    {
        return MatrixView<const T>(this->alignedPtr, rows, cols);
    }

private:
    void release()
    {
        if (this->rawPtr != nullptr)
        {
            free(this->rawPtr);
            this->rawPtr = nullptr;
            this->alignedPtr = nullptr;
            this->count = 0;
            this->allocBytes = 0;
        }
    }

    uint8_t* rawPtr;
    T* alignedPtr;
    size_t count;
    size_t allocBytes;
};
