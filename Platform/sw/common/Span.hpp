#pragma once

#include <stddef.h>

// ============================================================================
// Freestanding Type Traits (avoids libstdc++ dependency)
// ============================================================================
namespace Detail
{
    template <bool Cond, typename T = void>
    struct EnableIf
    {
    };

    template <typename T>
    struct EnableIf<true, T>
    {
        using Type = T;
    };

    template <typename A, typename B>
    struct IsSame
    {
        static constexpr bool value = false;
    };

    template <typename A>
    struct IsSame<A, A>
    {
        static constexpr bool value = true;
    };
} // namespace Detail

// ============================================================================
// Span<T>
// ============================================================================
// Lightweight non-owning contiguous view over an array of T.
// Provides zero-overhead indexing and slicing without raw pointer arithmetic.
template <typename T>
class Span
{
public:
    constexpr Span() : ptr(nullptr), count(0) {}
    constexpr Span(T* dataPtr, size_t length) : ptr(dataPtr), count(length) {}

    template <size_t N>
    constexpr Span(T (&arr)[N]) : ptr(arr), count(N)
    {
    }

    // Implicit conversion from Span<U> to Span<const U>.
    template <typename U, typename = typename Detail::EnableIf<Detail::IsSame<T, const U>::value>::Type>
    constexpr Span(const Span<U>& other) : ptr(other.data()), count(other.size())
    {
    }

    constexpr T& operator[](size_t index) const { return this->ptr[index]; }
    constexpr T* data() const { return this->ptr; }
    constexpr size_t size() const { return this->count; }
    constexpr bool empty() const { return this->count == 0; }

    constexpr T* begin() const { return this->ptr; }
    constexpr T* end() const { return this->ptr + this->count; }

    constexpr Span<T> subspan(size_t offset, size_t length) const
    {
        return Span<T>(this->ptr + offset, length);
    }

    constexpr Span<T> subspan(size_t offset) const
    {
        return Span<T>(this->ptr + offset, this->count - offset);
    }

private:
    T* ptr;
    size_t count;
};
