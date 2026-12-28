// SPDX-License-Identifier: Apache-2.0
#include "bytes.h"

#include <immintrin.h>
#include <intrin.h>

#include <algorithm>
#include <cstring>
#include <type_traits>

#include "host.h"

namespace winblas::bytes {
namespace {

// 48 by 8 numbers with VPDPBUSD, which adds four products of 8-bit numbers to a 32-bit number, exactly, or VPDPWSSD, which adds
// two of 16-bit numbers
template <typename N>
__forceinline __m512i add_groups(__m512i sum, __m512i right, __m512i left) {
    if constexpr (sizeof(N) == 1) {
        return _mm512_dpbusd_epi32(sum, right, left);
    } else {
        return _mm512_dpwssd_epi32(sum, right, left);
    }
}
template <typename N>
void add_avx512(size_t groups, const uint8_t* a, const uint8_t* b, int32_t* c, size_t step) {
#define WB_COLUMN(j) __m512i x##j = _mm512_setzero_si512(), y##j = x##j, z##j = x##j;
#define WB_ADD(j)                                                  \
    {                                                              \
        int four;                                                  \
        std::memcpy(&four, b + GROUP * (j), GROUP);                \
        const __m512i right = _mm512_set1_epi32(four);             \
        x##j = add_groups<N>(x##j, right, a0);                     \
        y##j = add_groups<N>(y##j, right, a1);                     \
        z##j = add_groups<N>(z##j, right, a2);                     \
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
}

void add_words_avx2(size_t groups, const uint8_t* a, const uint8_t* b, int32_t* c, size_t step) {
#undef WB_ADD
#define WB_ADD(j)                                                                                              \
    {                                                                                                          \
        int two;                                                                                               \
        std::memcpy(&two, b + GROUP * (j), GROUP);                                                             \
        x##j = _mm256_add_epi32(x##j, _mm256_madd_epi16(left, _mm256_set1_epi32(two)));                        \
    }
    WB_EACH(WB_COLUMN)
    for (size_t g = 0; g < groups; ++g, a += 8 * GROUP, b += COLUMNS * GROUP) {
        const __m256i left = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
        WB_EACH(WB_ADD)
    }
    WB_EACH(WB_STORE)
#undef WB_COLUMN
#undef WB_ADD
#undef WB_STORE
#undef WB_EACH
}

// 24 by 8 numbers. They are multiplied as FP64, which is exact up to 2^53 and was faster than VPMULDQ with a Zen 4.
#define WB_EACH(DO) DO(0) DO(1) DO(2) DO(3) DO(4) DO(5) DO(6) DO(7)
void add_longs_avx512(size_t length, const int32_t* a, const int32_t* b, int64_t* c, size_t step) {
#define WB_COLUMN(j) __m512d x##j = _mm512_setzero_pd(), y##j = x##j, z##j = x##j;
#define WB_ADD(j)                                                                                                   \
    {                                                                                                               \
        const __m512d right = _mm512_cvtepi32_pd(_mm256_set1_epi32(b[j]));                                          \
        x##j = _mm512_fmadd_pd(a0, right, x##j), y##j = _mm512_fmadd_pd(a1, right, y##j), z##j = _mm512_fmadd_pd(a2, right, z##j); \
    }
#define WB_STORE(j) store(c + (j) * step, x##j), store(c + (j) * step + 8, y##j), store(c + (j) * step + 16, z##j);
    const auto left = [&](size_t i) {
        return _mm512_cvtepi32_pd(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)));
    };
    const auto store = [](int64_t* to, __m512d x) {
        _mm512_storeu_si512(to, _mm512_add_epi64(_mm512_loadu_si512(to), _mm512_cvtpd_epi64(x)));
    };
    WB_EACH(WB_COLUMN)
    for (size_t k = 0; k < length; ++k, a += 24, b += COLUMNS) {
        const __m512d a0 = left(0), a1 = left(8), a2 = left(16);
        WB_EACH(WB_ADD)
    }
    WB_EACH(WB_STORE)
#undef WB_COLUMN
#undef WB_ADD
#undef WB_STORE
}
// 4 by 8
void add_longs_avx2(size_t length, const int32_t* a, const int32_t* b, int64_t* c, size_t step) {
#define WB_COLUMN(j) __m256i x##j = _mm256_setzero_si256();
#define WB_ADD(j) x##j = _mm256_add_epi64(x##j, _mm256_mul_epi32(left, _mm256_set1_epi32(b[j])));
#define WB_STORE(j)                                                                 \
    {                                                                               \
        __m256i* to = reinterpret_cast<__m256i*>(c + (j) * step);                   \
        _mm256_storeu_si256(to, _mm256_add_epi64(_mm256_loadu_si256(to), x##j));    \
    }
    WB_EACH(WB_COLUMN)
    for (size_t k = 0; k < length; ++k, a += 4, b += COLUMNS) {
        const __m256i left = _mm256_cvtepi32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a)));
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
    return (r[1] & 1 << 16) && (r[1] & 1 << 17) && (r[2] & 1 << 11);  // AVX512F, AVX512DQ and AVX512_VNNI
}

constexpr Kernel AVX512 = {48, add_avx512<uint8_t>, add_avx512<int16_t>, 24, 0x1p53, add_longs_avx512};
constexpr Kernel AVX2 = {8, add_avx2, add_words_avx2, 4, 0x1p62, add_longs_avx2};
#ifdef TT_WINBLAS_TEST
bool only_avx2 = false;
#endif

// The sums of `count` lines from `first` on that lie across
template <typename N>
void sums_across(const Lines<N>& x, size_t first, size_t count, double* to) {
    using Sum = std::conditional_t<sizeof(N) == 1, uint32_t, int32_t>;
    // So many numbers up to 255 have a sum below 2^32, and so many with 16 bits one of 32 bits.
    constexpr size_t WIDE = 512, MOST = size_t{1} << (sizeof(N) == 1 ? 24 : 16);
    for (size_t begin = 0; begin < x.length; begin += MOST) {
        Sum sum[WIDE] = {};
        for (size_t k = begin; k < std::min(x.length, begin + MOST); ++k) {
            const N* from = x.at(first, k);
            for (size_t i = 0; i < count; ++i) {
                sum[i] += static_cast<N>(from[i] ^ x.flip);
            }
        }
        for (size_t i = 0; i < count; ++i) {
            to[i] += sum[i];
        }
    }
}

// The groups of 8 lines that lie along, 8 of each, turned: a line of `to`, of which the next one is `step` bytes further, has a
// group of each of them
template <typename N>
void turn(const Lines<N>& x, size_t line, size_t place, uint8_t* to, size_t step) {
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

double sum_along(const Lines<uint8_t>& x, size_t line) {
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

double sum_along(const Lines<int16_t>& x, size_t line) {
    const int16_t* from = x.at(line, 0);
    const __m256i ones = _mm256_set1_epi16(1);
    int64_t all = 0;
    size_t i = 0;
    while (i + 16 <= x.length) {
        __m256i sum = _mm256_setzero_si256();
        for (const size_t end = std::min(x.length, i + (size_t{16} << 15)); i + 16 <= end; i += 16) {  // so many fit into 32 bits
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(from + i)), ones));
        }
        int32_t parts[8];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(parts), sum);
        for (int32_t part : parts) {
            all += part;
        }
    }
    for (; i < x.length; ++i) {
        all += from[i];
    }
    return static_cast<double>(all);
}

template <typename N>
std::vector<double> sums_of(const Lines<N>& x) {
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

// Turns 16 lines of 16 bytes: four rounds, each of which brings lines together that are 8 apart
void turn(__m128i (&v)[16]) {
    __m128i w[16];
    for (int round = 0; round < 4; ++round) {
        for (size_t i = 0; i < 8; ++i) {
            w[2 * i] = _mm_unpacklo_epi8(v[i], v[i + 8]);
            w[2 * i + 1] = _mm_unpackhi_epi8(v[i], v[i + 8]);
        }
        std::copy_n(w, 16, v);
    }
}

// The 16 by 16 bytes that load(i) gives for line i, or if `across` for place i of all lines
template <typename Load>
__forceinline void block_of(bool across, uint8_t* to, Load&& load) {
    __m128i v[16];
    for (size_t i = 0; i < 16; ++i) {
        v[i] = load(i);
    }
    if (across) {
        turn(v);
    }
    for (size_t i = 0; i < 16; ++i) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(to) + i, v[i]);
    }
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

std::vector<double> sums(const Lines<uint8_t>& x) { return sums_of(x); }
std::vector<double> sums(const Lines<int16_t>& x) { return sums_of(x); }

template <typename N>
void pack(const Lines<N>& x, size_t first, size_t count, size_t from, size_t length, size_t wide, uint8_t* to) {
    constexpr size_t OF = GROUP / sizeof(N);  // numbers in a group
    const size_t groups = (length + OF - 1) / OF, whole = length / OF;
    const uint32_t flip = 0x01010101u * static_cast<uint8_t>(x.flip);
    const __m128i flips = _mm_set1_epi32(static_cast<int>(flip));
    for (size_t p = 0; p < count; p += wide, to += groups * wide * GROUP) {
        const size_t lines = std::min(wide, count - p), line = first + p;
        if (lines < wide || whole < groups) {
            std::memset(to, 0, groups * wide * GROUP);
        }
        const auto one = [&](size_t q, size_t k) {
            const N value = static_cast<N>(*x.at(line + q, from + k) ^ x.flip);
            std::memcpy(to + (k / OF * wide + q) * GROUP + k % OF * sizeof(N), &value, sizeof(N));
        };
        if (!x.across) {
            const size_t eights = lines / 8 * 8, groups_of_8 = whole / 8 * 8;
            for (size_t q = 0; q < eights; q += 8) {
                for (size_t g = 0; g < groups_of_8; g += 8) {
                    turn(x, line + q, from + g * OF, to + (g * wide + q) * GROUP, wide * GROUP);
                }
            }
            for (size_t q = 0; q < lines; ++q) {
                const N* source = x.at(line + q, from);
                for (size_t g = q < eights ? groups_of_8 : 0; g < whole; ++g) {
                    uint32_t group;
                    std::memcpy(&group, source + g * OF, GROUP);
                    group ^= flip;
                    std::memcpy(to + (g * wide + q) * GROUP, &group, GROUP);
                }
            }
        } else {
            for (size_t g = 0; g < whole; ++g) {
                const N* source = x.at(line, from + g * OF);
                uint8_t* target = to + g * wide * GROUP;
                size_t q = 0;
                for (; q + 8 <= lines; q += 8) {
                    const auto load = [&](size_t i) { return reinterpret_cast<const __m128i*>(source + i * x.step + q); };
                    __m128i* out = reinterpret_cast<__m128i*>(target + q * GROUP);
                    if constexpr (OF == 4) {
                        const __m128i a = _mm_unpacklo_epi8(_mm_loadl_epi64(load(0)), _mm_loadl_epi64(load(1)));
                        const __m128i b = _mm_unpacklo_epi8(_mm_loadl_epi64(load(2)), _mm_loadl_epi64(load(3)));
                        _mm_storeu_si128(out, _mm_xor_si128(_mm_unpacklo_epi16(a, b), flips));
                        _mm_storeu_si128(out + 1, _mm_xor_si128(_mm_unpackhi_epi16(a, b), flips));
                    } else if constexpr (OF == 1) {
                        std::memcpy(out, load(0), 8 * GROUP);
                    } else {
                        const __m128i a = _mm_loadu_si128(load(0)), b = _mm_loadu_si128(load(1));
                        _mm_storeu_si128(out, _mm_unpacklo_epi16(a, b));
                        _mm_storeu_si128(out + 1, _mm_unpackhi_epi16(a, b));
                    }
                }
                for (; q < lines; ++q) {
                    for (size_t i = 0; i < OF; ++i) {
                        one(q, g * OF + i);
                    }
                }
            }
        }
        for (size_t k = whole * OF; k < length; ++k) {
            for (size_t q = 0; q < lines; ++q) {
                one(q, k);
            }
        }
    }
}
template void pack(const Lines<uint8_t>&, size_t, size_t, size_t, size_t, size_t, uint8_t*);
template void pack(const Lines<int16_t>&, size_t, size_t, size_t, size_t, size_t, uint8_t*);
template void pack(const Lines<int32_t>&, size_t, size_t, size_t, size_t, size_t, uint8_t*);

int largest(const int16_t* x, size_t count) {
    __m256i least = _mm256_setzero_si256(), most = least;
    for (size_t i = 0; i < count; i += 16) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        least = _mm256_min_epi16(least, v);
        most = _mm256_max_epi16(most, v);
    }
    int16_t low[16], high[16];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(low), least);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(high), most);
    return std::max(-int{*std::min_element(low, low + 16)}, int{*std::max_element(high, high + 16)});
}

void halves(const int16_t* x, size_t count, int16_t* high, int16_t* low) {
    const __m256i mask = _mm256_set1_epi16(0xFF);
    for (size_t i = 0; i < count; i += 16) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(high + i), _mm256_srai_epi16(v, 8));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(low + i), _mm256_and_si256(v, mask));
    }
}

void block(const Lines<uint8_t>& x, size_t line, size_t place, uint8_t* to) {
    const __m128i flips = _mm_set1_epi8(static_cast<char>(x.flip));
    const uint8_t* from = x.at(line, place);
    block_of(x.across, to, [&](size_t i) {
        return _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(from + i * x.step)), flips);
    });
}

void block(const Lines<int16_t>& x, uint32_t byte, size_t line, size_t place, uint8_t* to) {
    const int16_t* from = x.at(line, place);
    const auto load = [&](size_t i) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from + i * x.step)); };
    const auto bytes = [](__m256i v) {  // 16 numbers from 0 to 255
        return _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    };
    if (byte) {
        const __m128i flips = _mm_set1_epi8(static_cast<char>(0x80));
        block_of(x.across, to, [&](size_t i) { return _mm_xor_si128(bytes(_mm256_srli_epi16(load(i), 8)), flips); });
    } else {
        const __m256i mask = _mm256_set1_epi16(0xFF);
        block_of(x.across, to, [&](size_t i) { return bytes(_mm256_and_si256(load(i), mask)); });
    }
}

void block(const Lines<int32_t>& x, uint32_t byte, size_t line, size_t place, uint8_t* to) {
    const int32_t* from = x.at(line, place);
    const __m256i least = _mm256_set1_epi32(x.flip), mask = _mm256_set1_epi32(0xFF);
    const __m128i shift = _mm_cvtsi32_si128(static_cast<int>(8 * byte));
    block_of(x.across, to, [&](size_t i) {
        const auto bits = [&](size_t j) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from + i * x.step + j));
            return _mm256_and_si256(_mm256_srl_epi32(_mm256_sub_epi32(v, least), shift), mask);
        };
        const __m256i v = _mm256_permute4x64_epi64(_mm256_packus_epi32(bits(0), bits(8)), 0xD8);
        return _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    });
}

}  // namespace winblas::bytes
