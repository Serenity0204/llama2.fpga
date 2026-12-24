#pragma once

#include <stddef.h>

#include "common/Span.hpp"

// ============================================================================
// MatrixView<T>
// ============================================================================
// Lightweight non-owning 2D row-major view with an explicit row stride
// measured in elements.
template <typename T>
class MatrixView
{
public:
    constexpr MatrixView() : ptr(nullptr), numRows(0), numCols(0), rowStride(0) {}

    constexpr MatrixView(T* dataPtr, size_t rows, size_t cols)
        : ptr(dataPtr), numRows(rows), numCols(cols), rowStride(cols)
    {
    }

    constexpr MatrixView(T* dataPtr, size_t rows, size_t cols, size_t stride)
        : ptr(dataPtr), numRows(rows), numCols(cols), rowStride(stride)
    {
    }

    // Implicit conversion from MatrixView<U> to MatrixView<const U>.
    template <typename U, typename = typename Detail::EnableIf<Detail::IsSame<T, const U>::value>::Type>
    constexpr MatrixView(const MatrixView<U>& other)
        : ptr(other.data()), numRows(other.rows()), numCols(other.cols()), rowStride(other.stride())
    {
    }

    constexpr Span<T> row(size_t r) const
    {
        return Span<T>(this->ptr + r * this->rowStride, this->numCols);
    }

    constexpr Span<T> operator[](size_t r) const { return this->row(r); }

    constexpr T& at(size_t r, size_t c) const { return this->ptr[r * this->rowStride + c]; }
    constexpr T& operator()(size_t r, size_t c) const { return this->at(r, c); }

    constexpr MatrixView<T> subRows(size_t startRow, size_t count) const
    {
        return MatrixView<T>(this->ptr + startRow * this->rowStride, count, this->numCols, this->rowStride);
    }

    constexpr size_t rows() const { return this->numRows; }
    constexpr size_t cols() const { return this->numCols; }
    constexpr size_t stride() const { return this->rowStride; }
    constexpr T* data() const { return this->ptr; }
    constexpr bool empty() const { return this->numRows == 0 || this->numCols == 0; }

private:
    T* ptr;
    size_t numRows;
    size_t numCols;
    size_t rowStride;
};
