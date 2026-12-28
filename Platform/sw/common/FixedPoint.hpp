#pragma once

#include <stddef.h>
#include <stdint.h>

// ============================================================================
// Fixed-Point Requantization
// ============================================================================
// out = floor((x * m + 2^(s - 1)) / 2^s)
struct Requant
{
    int32_t m;
    int32_t s;
};

inline int32_t requantize(int32_t x, Requant rq)
{
    return static_cast<int32_t>((static_cast<int64_t>(x) * rq.m + (int64_t{1} << (rq.s - 1))) >> rq.s);
}

// ============================================================================
// Symmetric Saturation Helpers
// ============================================================================
inline int8_t sat8(int32_t x)
{
    if (x > 127) return 127;
    if (x < -127) return -127;
    return static_cast<int8_t>(x);
}

inline int16_t sat16(int32_t x)
{
    if (x > 32767) return 32767;
    if (x < -32767) return -32767;
    return static_cast<int16_t>(x);
}

inline int32_t sat32(int64_t x)
{
    if (x > INT32_MAX) return INT32_MAX;
    if (x < INT32_MIN) return INT32_MIN;
    return static_cast<int32_t>(x);
}

// ============================================================================
// Integer Square Root (exact floor(sqrt(x)))
// ============================================================================
inline uint32_t isqrt64(uint64_t x)
{
    uint64_t root = 0;
    uint64_t bit = uint64_t{1} << 62;
    while (bit > x) bit >>= 2;
    while (bit != 0)
    {
        if (x >= root + bit)
        {
            x -= root + bit;
            root = (root >> 1) + bit;
        }
        else
        {
            root >>= 1;
        }
        bit >>= 2;
    }
    return static_cast<uint32_t>(root);
}

// ============================================================================
// Alignment Utility
// ============================================================================
constexpr size_t alignUp(size_t value, size_t alignment)
{
    return (value + alignment - 1u) & ~(alignment - 1u);
}
