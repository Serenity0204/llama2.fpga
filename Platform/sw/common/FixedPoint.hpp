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
    if (x == 0u)
    {
        return 0u;
    }
    uint64_t root = 0;
    uint64_t bit = uint64_t{1} << ((63 - __builtin_clzll(x)) & ~1);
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
// Fast Bit-Exact Division & Reciprocal Helpers (avoid RV32IM __udivdi3)
// ============================================================================
inline uint64_t divSmallOddU64(uint64_t q, uint32_t d, uint32_t magic, uint32_t shift)
{
    auto div32 = [magic, shift](uint32_t v) -> uint32_t {
        return static_cast<uint32_t>((static_cast<uint64_t>(v) * magic) >> shift);
    };
    const uint32_t q3 = static_cast<uint32_t>(q >> 32);
    const uint32_t qh = div32(q3);
    const uint32_t r3 = q3 - qh * d;

    const uint32_t w1 = (r3 << 16) | static_cast<uint32_t>((q >> 16) & 0xFFFFu);
    const uint32_t q1 = div32(w1);
    const uint32_t r1 = w1 - q1 * d;

    const uint32_t w0 = (r1 << 16) | static_cast<uint32_t>(q & 0xFFFFu);
    const uint32_t q0 = div32(w0);

    return (static_cast<uint64_t>(qh) << 32) | (static_cast<uint64_t>(q1) << 16) | q0;
}

inline uint64_t fastDivPow2OrRecipU64(uint64_t num, uint32_t den)
{
    if ((den & (den - 1u)) == 0u)
    {
        return num >> __builtin_ctz(den);
    }
    const uint32_t tz = static_cast<uint32_t>(__builtin_ctz(den));
    const uint64_t q = num >> tz;
    const uint32_t odd = den >> tz;
    if (odd == 3u)
    {
        return divSmallOddU64(q, 3u, 0xAAAAAAABu, 33u);
    }
    if (odd == 9u)
    {
        return divSmallOddU64(q, 9u, 0x38E38E39u, 33u);
    }
    return num / den;
}

namespace detail
{

struct RecipLut128
{
    uint16_t entries[128];
    constexpr RecipLut128() : entries{}
    {
        for (uint32_t i = 0; i < 128u; ++i)
        {
            entries[i] = static_cast<uint16_t>((uint32_t{1} << 23) / (256u + 2u * i + 1u));
        }
    }
};

constexpr RecipLut128 kRecipLut128{};

template <int N>
inline uint64_t fastRecipPow2(uint32_t d)
{
    static_assert(N == 46 || N == 47, "fastRecipPow2 supports N=46 or N=47");
    if (d <= 1u)
    {
        return uint64_t{1} << N;
    }

    const int lz = __builtin_clz(d);
    const uint32_t m = d << lz;
    const uint32_t idx = (m >> 24) & 0x7Fu;

    uint32_t x = static_cast<uint32_t>(kRecipLut128.entries[idx]) << 16;

    // Two Newton-Raphson iterations in Q30: x ≈ 2^30 / (m / 2^32)
    uint64_t mx = (static_cast<uint64_t>(m) * x) >> 30;
    x = static_cast<uint32_t>((static_cast<uint64_t>(x) * ((uint64_t{2} << 32) - mx)) >> 32);

    mx = (static_cast<uint64_t>(m) * x) >> 30;
    x = static_cast<uint32_t>((static_cast<uint64_t>(x) * ((uint64_t{2} << 32) - mx)) >> 32);

    const int shift = (62 - N) - lz;
    uint64_t q = (shift >= 0) ? (static_cast<uint64_t>(x) >> shift)
                              : (static_cast<uint64_t>(x) << (-shift));

    // One residual refinement step + exact ±1 correction
    const uint64_t num = uint64_t{1} << N;
    const int64_t r = static_cast<int64_t>(num) - static_cast<int64_t>(q * d);
    const int64_t dq = (r * static_cast<int64_t>(x)) >> (62 - lz);
    q = static_cast<uint64_t>(static_cast<int64_t>(q) + dq);

    uint64_t prod = q * d;
    while (prod > num)
    {
        --q;
        prod -= d;
    }
    while (num - prod >= d)
    {
        ++q;
        prod += d;
    }
    return q;
}

} // namespace detail

inline uint64_t fastRecip46(uint32_t d)
{
    return detail::fastRecipPow2<46>(d);
}

inline uint64_t fastRecip47(uint32_t d)
{
    return detail::fastRecipPow2<47>(d);
}

// ============================================================================
// Alignment Utility
// ============================================================================
constexpr size_t alignUp(size_t value, size_t alignment)
{
    return (value + alignment - 1u) & ~(alignment - 1u);
}
