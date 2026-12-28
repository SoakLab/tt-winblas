// SPDX-License-Identifier: Apache-2.0
#include "bytes.h"

#include <immintrin.h>
#include <intrin.h>

#include <algorithm>
#include <cstring>

#include "host.h"

namespace winblas::bytes {
namespace {

constexpr size_t GROUP = 4;  // numbers of a line that lie side by side for a kernel

// 48 by 8 numbers with VPDPBUSD, which adds four products of 8-bit numbers to a 32-bit number, exactly
void add_avx512(size_t groups, const uint8_t* a, const uint8_t* b, int32_t* c, size_t step) {
#define WB_COLUMN(j) __m512i x##j = _mm512_setzero_si512(), y##j = x##j, z##j = x##j;
#define WB_ADD(j)                                                  \
    {                                                              \
        int four;                                                  \
        std::memcpy(&four, b + GROUP * (j), GROUP);                \
        const __m512i right = _mm512_set1_epi32(four);             \
        x##j = _mm512_dpbusd_epi32(x##j, right, a0);               \
        y##j = _mm512_dpbusd_epi32(y##j, right, a1);               \
        z##j = _mm512_dpbusd_epi32(z##j, right, a2);               \
    }
#define WB_STORE(j)                                                                                        \
    {                                                                                                      \
        int32_t* to = c + (j) * step;                                                                      \
        _mm512_storeu_si512(to, _mm512_add_epi32(_mm512_loadu_si512(to), x##j));                           \
        _mm512_storeu_si512(to + 16, _mm512_add_epi32(_mm512_loadu_si512(to + 16), y##j));                 \
        _mm512_storeu_si512(to + 32, _mm512_add_epi32(_mm512_loadu_si512(to + 32), z##j));                 \
    }
#define WB_EACH(what) what(0) what(1) what(2) what(3) what(4) what(5) what(6) what(7)
    WB_EACH(WB_COLUMN)
    for (size_t g = 0; g < groups; ++g, a += 48 * GROUP, b += COLUMNS * GROUP) {
        const __m512i a0 = _mm512_loadu_si512(a), a1 = _mm512_loadu_si512(a + 64), a2 = _mm512_loadu_si512(a + 128);
        WB_EACH(WB_ADD)
    }
    WB_EACH(WB_STORE)
#undef WB_COLUMN
#undef WB_ADD
#undef WB_STORE
}

// 8 by 8 numbers. VPMADDUBSW would cut off sums of more than 16 bits, so the products are those of 16-bit numbers.
void add_avx2(size_t groups, const uint8_t* a, const uint8_t* b, int32_t* c, size_t step) {
#define WB_COLUMN(j) __m256i x##j = _mm256_setzero_si256();
#define WB_ADD(j)                                                                                              \
    {                                                                                                          \
        int four;                                                                                              \
        std::memcpy(&four, b + GROUP * (j), GROUP);                                                            \
        const __m256i right = _mm256_set1_epi32(four);                                                         \
        x##j = _mm256_add_epi32(x##j, _mm256_madd_epi16(even, _mm256_and_si256(right, low)));                  \
        x##j = _mm256_add_epi32(x##j, _mm256_madd_epi16(odd, _mm256_srli_epi16(right, 8)));                    \
    }
#define WB_STORE(j)                                                                                            \
    {                                                                                                          \
        __m256i* to = reinterpret_cast<__m256i*>(c + (j) * step);                                              \
        _mm256_storeu_si256(to, _mm256_add_epi32(_mm256_loadu_si256(to), x##j));                               \
    }
    const __m256i low = _mm256_set1_epi16(0xFF);
    WB_EACH(WB_COLUMN)
    for (size_t g = 0; g < groups; ++g, a += 8 * GROUP, b += COLUMNS * GROUP) {
        const __m256i left = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
        const __m256i even = _mm256_srai_epi16(_mm256_slli_epi16(left, 8), 8), odd = _mm256_srai_epi16(left, 8);
        WB_EACH(WB_ADD)
    }
    WB_EACH(WB_STORE)
#undef WB_COLUMN
#undef WB_ADD
#undef WB_STORE
#undef WB_EACH
}

bool has_vnni() {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) {
        return false;
    }
    __cpuid(r, 1);
    if (!(r[2] & 1 << 27) || (_xgetbv(0) & 0xE6) != 0xE6) {  // Windows keeps the 512-bit registers
        return false;
    }
    __cpuidex(r, 7, 0);
    return (r[1] & 1 << 16) && (r[2] & 1 << 11);  // AVX512F and AVX512_VNNI
}

constexpr Kernel AVX512 = {48, add_avx512}, AVX2 = {8, add_avx2};
#ifdef TT_WINBLAS_TEST
bool only_avx2 = false;
#endif

// The sums of `count` lines from `first` on that lie across
void sums_across(const Lines& x, size_t first, size_t count, double* to) {
    constexpr size_t WIDE = 512, MOST = size_t{1} << 24;  // so many numbers up to 255 have a sum below 2^32
    for (size_t begin = 0; begin < x.length; begin += MOST) {
        uint32_t sum[WIDE] = {};
        for (size_t k = begin; k < std::min(x.length, begin + MOST); ++k) {
            const uint8_t* from = x.at(first, k);
            for (size_t i = 0; i < count; ++i) {
                sum[i] += static_cast<uint8_t>(from[i] ^ x.flip);
            }
        }
        for (size_t i = 0; i < count; ++i) {
            to[i] += sum[i];
        }
    }
}

// The groups of 8 lines that lie along, 8 of each, turned: a line of `to`, of which the next one is `step` bytes further, has a
// group of each of them
void turn(const Lines& x, size_t line, size_t place, uint8_t* to, size_t step) {
    const __m256i flips = _mm256_set1_epi8(static_cast<char>(x.flip));
    __m256i v[8], w[8];
    for (size_t i = 0; i < 8; ++i) {
        v[i] = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.at(line + i, place))), flips);
    }
    for (size_t i = 0; i < 8; i += 2) {
        w[i] = _mm256_unpacklo_epi32(v[i], v[i + 1]);
        w[i + 1] = _mm256_unpackhi_epi32(v[i], v[i + 1]);
    }
    for (size_t i = 0; i < 8; i += 4) {
        v[i] = _mm256_unpacklo_epi64(w[i], w[i + 2]);
        v[i + 1] = _mm256_unpackhi_epi64(w[i], w[i + 2]);
        v[i + 2] = _mm256_unpacklo_epi64(w[i + 1], w[i + 3]);
        v[i + 3] = _mm256_unpackhi_epi64(w[i + 1], w[i + 3]);
    }
    for (size_t i = 0; i < 4; ++i) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(to + i * step), _mm256_permute2x128_si256(v[i], v[i + 4], 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(to + (i + 4) * step), _mm256_permute2x128_si256(v[i], v[i + 4], 0x31));
    }
}

double sum_along(const Lines& x, size_t line) {
    const uint8_t* from = x.at(line, 0);
    const __m256i flip = _mm256_set1_epi8(static_cast<char>(x.flip)), zero = _mm256_setzero_si256();
    __m256i sum = zero;
    size_t i = 0;
    for (; i + 32 <= x.length; i += 32) {
        const __m256i v = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(from + i)), flip);
        sum = _mm256_add_epi64(sum, _mm256_sad_epu8(v, zero));
    }
    uint64_t parts[4];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(parts), sum);
    uint64_t all = parts[0] + parts[1] + parts[2] + parts[3];
    for (; i < x.length; ++i) {
        all += static_cast<uint8_t>(from[i] ^ x.flip);
    }
    return static_cast<double>(all);
}

}  // namespace

const Kernel& kernel() {
    static const Kernel& best = has_vnni() ? AVX512 : AVX2;
#ifdef TT_WINBLAS_TEST
    if (only_avx2) {
        return AVX2;
    }
#endif
    return best;
}
#ifdef TT_WINBLAS_TEST
}  // namespace winblas::bytes
extern "C" __declspec(dllexport) void tt_winblas_test_avx2(int only) { winblas::bytes::only_avx2 = only; }
namespace winblas::bytes {
#endif

std::vector<double> sums(const Lines& x) {
    std::vector<double> out(x.count);
    const size_t wide = x.across ? 512 : 16;
    const auto part = [&](size_t i) {
        const size_t first = i * wide, count = std::min(wide, x.count - first);
        if (x.across) {
            sums_across(x, first, count, &out[first]);
            return;
        }
        for (size_t line = first; line < first + count; ++line) {
            out[line] = sum_along(x, line);
        }
    };
    const size_t n = (x.count + wide - 1) / wide;
    if (x.count * x.length < 1 << 18) {
        for (size_t i = 0; i < n; ++i) {
            part(i);
        }
    } else {
        host::Work(n, part).wait();
    }
    return out;
}

void pack(const Lines& x, size_t first, size_t count, size_t from, size_t length, size_t wide, uint8_t* to) {
    const size_t groups = (length + GROUP - 1) / GROUP, whole = length / GROUP;
    const uint32_t flip = 0x01010101u * x.flip;
    const __m128i flips = _mm_set1_epi8(static_cast<char>(x.flip));
    for (size_t p = 0; p < count; p += wide, to += groups * wide * GROUP) {
        const size_t lines = std::min(wide, count - p), line = first + p;
        if (lines < wide || whole < groups) {
            std::memset(to, 0, groups * wide * GROUP);
        }
        const auto one = [&](size_t q, size_t k) { to[(k / GROUP * wide + q) * GROUP + k % GROUP] = *x.at(line + q, from + k) ^ x.flip; };
        if (!x.across) {
            const size_t eights = lines / 8 * 8, groups_of_8 = whole / 8 * 8;
            for (size_t q = 0; q < eights; q += 8) {
                for (size_t g = 0; g < groups_of_8; g += 8) {
                    turn(x, line + q, from + g * GROUP, to + (g * wide + q) * GROUP, wide * GROUP);
                }
            }
            for (size_t q = 0; q < lines; ++q) {
                const uint8_t* source = x.at(line + q, from);
                for (size_t g = q < eights ? groups_of_8 : 0; g < whole; ++g) {
                    uint32_t four;
                    std::memcpy(&four, source + g * GROUP, GROUP);
                    four ^= flip;
                    std::memcpy(to + (g * wide + q) * GROUP, &four, GROUP);
                }
            }
        } else {
            for (size_t g = 0; g < whole; ++g) {
                const uint8_t* source = x.at(line, from + g * GROUP);
                uint8_t* target = to + g * wide * GROUP;
                size_t q = 0;
                for (; q + 8 <= lines; q += 8) {
                    const auto load = [&](size_t i) { return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(source + i * x.step + q)); };
                    const __m128i a = _mm_unpacklo_epi8(load(0), load(1)), b = _mm_unpacklo_epi8(load(2), load(3));
                    __m128i* out = reinterpret_cast<__m128i*>(target + q * GROUP);
                    _mm_storeu_si128(out, _mm_xor_si128(_mm_unpacklo_epi16(a, b), flips));
                    _mm_storeu_si128(out + 1, _mm_xor_si128(_mm_unpackhi_epi16(a, b), flips));
                }
                for (; q < lines; ++q) {
                    for (size_t i = 0; i < GROUP; ++i) {
                        one(q, g * GROUP + i);
                    }
                }
            }
        }
        for (size_t k = whole * GROUP; k < length; ++k) {
            for (size_t q = 0; q < lines; ++q) {
                one(q, k);
            }
        }
    }
}

void block(const Lines& x, size_t line, size_t place, uint8_t* to) {
    const __m128i flips = _mm_set1_epi8(static_cast<char>(x.flip));
    __m128i v[16], w[16];
    const uint8_t* from = x.at(line, place);
    for (size_t i = 0; i < 16; ++i) {
        v[i] = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(from + i * x.step)), flips);
    }
    if (x.across) {  // four rounds, each of which brings lines together that are 8 apart
        for (int round = 0; round < 4; ++round) {
            for (size_t i = 0; i < 8; ++i) {
                w[2 * i] = _mm_unpacklo_epi8(v[i], v[i + 8]);
                w[2 * i + 1] = _mm_unpackhi_epi8(v[i], v[i + 8]);
            }
            std::copy_n(w, 16, v);
        }
    }
    for (size_t i = 0; i < 16; ++i) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(to) + i, v[i]);
    }
}

}  // namespace winblas::bytes
