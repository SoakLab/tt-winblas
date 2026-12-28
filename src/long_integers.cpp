// SPDX-License-Identifier: Apache-2.0
// Products of matrices of 32-bit whole numbers, with 64-bit ones as the result. No library has a name for them that we
// could find, so it follows those of Intel MKL for 8 and 16 bits, and the arguments are those of xGEMM.
//
// The card gets bytes. With u the least number of a and v that of b, the numbers a - u and b - v have no sign, and each matrix is
// cut into as many bytes a number as its largest one needs. Then
//
//     sum of a b = sum of (a - u) (b - v) + v (sum of a) + u (sum of b) - k u v
//
// The card adds up the products of the bytes that count 256^i times, for each i, and makes one long number of these sums; the PC
// adds the rest. All of this is exact, in 128 bits. The only rounding is that of a result with more than 64 bits, to the nearest
// number that fits.
#include <immintrin.h>
#include <intrin.h>

#include <algorithm>
#include <limits>
#include <mutex>
#include <vector>

#include "bytes.h"
#include "engine.h"
#include "host.h"
#include "integers.h"
#include "products.h"
#include "tt_winblas.h"

namespace winblas {
namespace {

// Numbers of 128 bits
struct Long {
    uint64_t low = 0;
    int64_t high = 0;
};
Long operator+(Long x, Long y) {
    const uint64_t low = x.low + y.low;
    return {low, x.high + y.high + (low < x.low)};
}
Long product(int64_t x, int64_t y) {
    int64_t high;
    const int64_t low = _mul128(x, y, &high);
    return {static_cast<uint64_t>(low), high};
}
Long product(Long x, int y) {
    uint64_t high;
    const uint64_t low = _umul128(x.low, static_cast<uint64_t>(int64_t{y}), &high);
    return {low, static_cast<int64_t>(high) + x.high * y - (y < 0 ? static_cast<int64_t>(x.low) : 0)};
}
int64_t nearest(Long x) {
    using Limits = std::numeric_limits<int64_t>;
    const int64_t low = static_cast<int64_t>(x.low);
    return x.high == low >> 63 ? low : x.high < 0 ? Limits::min() : Limits::max();
}

// Four of them
struct Longs {
    __m256i low, high;
};
__forceinline __m256i signs(__m256i x) { return _mm256_cmpgt_epi64(_mm256_setzero_si256(), x); }
__forceinline Longs operator+(Longs x, Longs y) {
    const __m256i top = _mm256_set1_epi64x(std::numeric_limits<int64_t>::min()), low = _mm256_add_epi64(x.low, y.low);
    const __m256i carry = _mm256_cmpgt_epi64(_mm256_xor_si256(x.low, top), _mm256_xor_si256(low, top));  // -1 if there is one
    return {low, _mm256_sub_epi64(_mm256_add_epi64(x.high, y.high), carry)};
}
__forceinline Longs longer(__m256i x) { return {x, signs(x)}; }
__forceinline __m256i nearest(Longs x) {
    const __m256i most = _mm256_set1_epi64x(std::numeric_limits<int64_t>::max());
    const __m256i fits = _mm256_cmpeq_epi64(x.high, signs(x.low));
    return _mm256_blendv_epi8(_mm256_xor_si256(most, signs(x.high)), x.low, fits);
}
template <typename N>
__forceinline __m256i four(const N* x) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
}

// An array of them, whose lines are whole groups of 4
class Table {
public:
    explicit Table(size_t lines, size_t length) : step_(parts(length, 4) * 4), low_(room_for<uint64_t>(step_, lines)), high_(room_for<int64_t>(step_, lines)) {
        if (!low_ || !high_) {
            throw Refused("the PC has no memory left for it");
        }
    }
    Longs at(size_t line, size_t i) const { return {four(&low_[line * step_ + i]), four(&high_[line * step_ + i])}; }
    void set(size_t line, size_t i, Longs x) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(&low_[line * step_ + i]), x.low);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(&high_[line * step_ + i]), x.high);
    }
    void set(size_t line, size_t i, Long x) { low_[line * step_ + i] = x.low, high_[line * step_ + i] = x.high; }
    Long one(size_t line, size_t i) const { return {low_[line * step_ + i], high_[line * step_ + i]}; }

private:
    size_t step_;
    Room<uint64_t> low_;
    Room<int64_t> high_;
};

using Lines = bytes::Lines<int32_t>;

// The numbers of a matrix are from `least` to `most`.
struct Range {
    int32_t least = 0, most = 0;

    uint32_t bytes() const {
        const uint32_t largest = static_cast<uint32_t>(most) - static_cast<uint32_t>(least);
        return largest < 1u << 8 ? 1 : largest < 1u << 16 ? 2 : largest < 1u << 24 ? 3 : 4;
    }
    double size() const { return std::max(-double(least), double(most)); }
};

// c = alpha op(a) op(b) + beta c for matrices by columns
struct Task {
    bool ta, tb;
    Int m, n, k;
    int alpha;
    const int32_t* a;
    Int lda;
    const int32_t* b;
    Int ldb;
    int beta;
    int64_t* c;
    Int ldc;
    Range of_a, of_b;

    // A part of the result
    Task part(Int row, Int rows, Int column, Int columns) const {
        Task t = *this;
        t.m = rows, t.n = columns;
        t.a += ta ? size_t(row) * lda : size_t(row);
        t.b += tb ? size_t(column) : size_t(column) * ldb;
        t.c += row + size_t(column) * ldc;
        return t;
    }
    // A part of the inner size, which begins with number `first`
    Task inner(Int first, Int count) const {
        Task t = *this;
        t.k = count;
        t.a += ta ? size_t(first) : size_t(first) * lda;
        t.b += tb ? size_t(first) * ldb : size_t(first);
        return t;
    }
    // The numbers of a that belong to a row of c, and those of b that belong to a column
    Lines rows() const { return {a, size_t(lda), !ta, size_t(m), size_t(k)}; }
    Lines columns() const { return {b, size_t(ldb), tb, size_t(n), size_t(k)}; }
};

// what(i) for i in [0, n), on several threads if that is worth it
constexpr size_t MANY = 1 << 18;  // numbers to go through
template <typename What>
void spread(size_t n, bool threads, const What& what) {
    if (!threads) {
        for (size_t i = 0; i < n; ++i) {
            what(i);
        }
    } else {
        host::Work(n, what).wait();
    }
}

Range range_of(const Lines& x) {
    const size_t lines = x.across ? x.length : x.count, length = x.across ? x.count : x.length;  // as they lie in the memory
    if (!lines || !length) {
        return {};
    }
    std::mutex mutex;
    Range all{std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::min()};
    constexpr size_t SOME = 16;
    spread(parts(lines, SOME), lines * length >= MANY, [&](size_t part) {
        Range mine{std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::min()};
        __m256i least = _mm256_set1_epi32(mine.least), most = _mm256_set1_epi32(mine.most);
        for (size_t line = part * SOME; line < std::min(lines, (part + 1) * SOME); ++line) {
            const int32_t* from = x.data + line * x.step;
            size_t i = 0;
            for (; i + 8 <= length; i += 8) {
                const __m256i v = four(from + i);
                least = _mm256_min_epi32(least, v), most = _mm256_max_epi32(most, v);
            }
            for (; i < length; ++i) {
                mine.least = std::min(mine.least, from[i]), mine.most = std::max(mine.most, from[i]);
            }
        }
        int32_t low[8], high[8];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(low), least);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(high), most);
        const std::lock_guard lock(mutex);
        all.least = std::min({all.least, mine.least, *std::min_element(low, low + 8)});
        all.most = std::max({all.most, mine.most, *std::max_element(high, high + 8)});
    });
    return all;
}

// The sum of each line. The inner size has 31 bits, so they fit.
std::vector<int64_t> sums(const Lines& x) {
    std::vector<int64_t> out(x.count);
    const size_t wide = x.across ? 512 : 16;
    spread(parts(x.count, wide), x.count * x.length >= MANY, [&](size_t part) {
        const auto add = [](__m256i sum, const int32_t* from) {
            return _mm256_add_epi64(sum, _mm256_cvtepi32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(from))));
        };
        const size_t first = part * wide, end = std::min(x.count, first + wide);
        if (x.across) {
            for (size_t k = 0; k < x.length; ++k) {
                size_t i = first;
                for (; i + 4 <= end; i += 4) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&out[i]), add(four(&out[i]), x.at(i, k)));
                }
                for (; i < end; ++i) {
                    out[i] += *x.at(i, k);
                }
            }
            return;
        }
        for (size_t line = first; line < end; ++line) {
            const int32_t* from = x.at(line, 0);
            __m256i sum = _mm256_setzero_si256(), more = sum;
            size_t i = 0;
            for (; i + 8 <= x.length; i += 8) {
                sum = add(sum, from + i), more = add(more, from + i + 4);
            }
            int64_t some[4];
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(some), _mm256_add_epi64(sum, more));
            out[line] = some[0] + some[1] + some[2] + some[3];
            for (; i < x.length; ++i) {
                out[line] += from[i];
            }
        }
    });
    return out;
}

// Writes alpha sum + beta c for the rows [row, row + n) of a column. sum(i): the exact products of the four from row + i on
template <typename Sum>
__forceinline void write(const Task& t, size_t column, size_t row, size_t n, const Sum& sum) {
    int64_t* to = t.c + row + column * t.ldc;
    const bool plain = t.alpha == 1 && (t.beta == 0 || t.beta == 1);
    for (size_t i = 0; i < n; i += 4) {
        const size_t count = std::min<size_t>(4, n - i);
        Longs x = sum(i);
        int64_t some[4] = {};
        if (plain) {
            if (t.beta) {
                std::copy_n(to + i, count, some);
                x = x + longer(four(some));
            }
            const __m256i out = nearest(x);
            if (count == 4) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(to + i), out);
                continue;
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(some), out);
        } else {
            uint64_t low[4];
            int64_t high[4];
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(low), x.low);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(high), x.high);
            for (size_t j = 0; j < count; ++j) {
                const Long y = product(Long{low[j], high[j]}, t.alpha);
                some[j] = nearest(t.beta ? y + product(to[i + j], int64_t{t.beta}) : y);
            }
        }
        std::copy_n(some, count, to + i);
    }
}

// The PC. A block of a and the sums stay in the cache of a core.
constexpr Int HIGH = 240, WIDE = 128, DEEP = 128;
constexpr double FULL = 9.2e18;  // sums up to this size fit into 64 bits

// Whether the sums can be too large. Then the numbers of b are cut into two halves from -32768 to 32768: DEEP products with one of
// them are not above 2^53, and MOST of them fit into 64 bits.
constexpr Int MOST = 1 << 15;
bool halves(const Task& t) {
    const double largest = t.of_a.size() * t.of_b.size();
    return largest * t.k > FULL || largest * std::min(DEEP, t.k) > bytes::kernel().long_most;
}

void multiply(const Task& t, Int row, Int high, Int column, Int wide) {
    const bytes::Kernel& kernel = bytes::kernel();
    const size_t step = parts(high, kernel.long_rows) * kernel.long_rows, columns = parts(wide, bytes::COLUMNS) * bytes::COLUMNS;
    const size_t size = step * columns, deep = std::min(DEEP, std::max(t.k, 1));
    const bool cut = halves(t);
    thread_local std::vector<int32_t> packed;
    thread_local std::vector<int64_t> sums;
    packed.resize(std::max(packed.size(), (step + 2 * columns) * deep));
    sums.resize(std::max(sums.size(), 4 * size));
    std::fill_n(sums.data(), (cut ? 4 : 1) * size, 0);
    int32_t *const a = packed.data(), *const b = a + step * deep, *const upper = b + columns * deep;
    int64_t *const low = sums.data(), *const more = low + size, *const total = more + size, *const top = total + size;
    const auto add = [&](size_t length, const int32_t* right, int64_t* to) {
        for (size_t i = 0; i < step; i += kernel.long_rows) {  // the rows of a stay in the first cache, as they are more
            for (size_t j = 0; j < columns; j += bytes::COLUMNS) {
                kernel.add_longs(length, a + i * length, right + j * length, to + i + j * step, step);
            }
        }
    };
    for (Int k = 0; k < t.k; k += DEEP) {
        const Int length = std::min(DEEP, t.k - k);
        bytes::pack(t.rows(), row, high, k, length, kernel.long_rows, reinterpret_cast<uint8_t*>(a));
        bytes::pack(t.columns(), column, wide, k, length, bytes::COLUMNS, reinterpret_cast<uint8_t*>(b));
        if (cut) {
            for (size_t i = 0; i < columns * length; ++i) {
                const int32_t part = static_cast<int16_t>(b[i]);
                upper[i] = static_cast<int32_t>((int64_t{b[i]} - part) >> 16), b[i] = part;
            }
            add(length, upper, more);
        }
        add(length, b, low);
        if (cut && ((k + DEEP) % MOST == 0 || k + DEEP >= t.k)) {  // total += 65536 more + low
            for (size_t i = 0; i < size; ++i) {
                const Long x = product(more[i], int64_t{1} << 16) + product(low[i], int64_t{1}) + Long{uint64_t(total[i]), top[i]};
                total[i] = static_cast<int64_t>(x.low), top[i] = x.high;
            }
            std::fill_n(low, 2 * size, 0);
        }
    }
    for (Int j = 0; j < wide; ++j) {
        write(t, column + j, row, high, [&, at = j * step](size_t i) {
            return cut ? Longs{four(total + at + i), four(top + at + i)} : longer(four(low + at + i));
        });
    }
}

void on_pc(const Task& t) {
    if (t.m <= 0 || t.n <= 0) {
        return;
    }
    Int high = HIGH, wide = WIDE;
    const auto blocks = [&] { return size_t{parts(t.m, high)} * parts(t.n, wide); };
    const bool alone = double(t.m) * t.n * t.k < 2e5;
    while (!alone && blocks() < 2 * host::threads() && high * wide > 48 * 16) {  // small results, for all threads to have some
        if (wide > 16 && (2 * wide >= high || high == 48)) {
            wide /= 2;
        } else {
            high = high == HIGH ? 120 : 48;
        }
    }
    const Int down = Int(parts(t.m, high));
    spread(blocks(), !alone, [&](size_t i) {
        const Int row = Int(i % down) * high, column = Int(i / down) * wide;
        multiply(t, row, std::min(high, t.m - row), column, std::min(wide, t.n - column));
    });
}

// The card

// What a product of these matrices takes on the card
struct Plan {
    uint32_t left, right;  // bytes of a number
    explicit Plan(const Task& t) : left(t.of_b.bytes()), right(t.of_a.bytes()) {}
    uint32_t places() const { return left + right - 1; }
    uint32_t words() const { return places() == 1 ? 1 : places() < 6 ? 2 : 3; }  // see card::Product
    // So many products of numbers from 0 to 255 have a sum below 2^31, for the places with the most of them.
    Int inner() const { return Int(32768 / std::min(left, right) / 32 * 32); }
};

// c^T = op(b)^T op(a)^T: columns in the memory of the PC are rows on the card
Matrix start(const Task& t) {
    const Plan plan(t);
    const uint32_t rows = tiles(t.n), columns = tiles(t.m), inner = tiles(t.k);
    const auto send = [](Lines x, const Range& range, uint32_t high, uint32_t wide) {
        const Ref buffer = card::allocate(range.bytes() * high * wide, Kind::BYTES);
        x.flip = range.least;
        for (uint32_t s = 0; s < range.bytes(); ++s) {
            host::send(x, s, Matrix{{buffer, s * high * wide, wide}, high, wide});
        }
        return buffer;
    };
    const auto slices = [&](const Ref& buffer, uint32_t lines) {
        return card::Slices{.buffer = buffer, .powers = {}, .lines = lines, .length = inner, .first = 0, .count = lines};
    };
    const Ref left = send(t.columns(), t.of_b, rows, inner);
    const Ref right = send({t.a, size_t(t.lda), t.ta, size_t(t.k), size_t(t.m)}, t.of_a, inner, columns);
    const Matrix out{{card::allocate(plan.words() * rows * columns, Kind::INTEGERS), 0, columns}, rows, columns};
    card::Product product{.left = slices(left, rows), .right = slices(right, columns), .inner = inner, .groups = {}, .out = out.place};
    for (uint32_t place = 0; place < plan.places(); ++place) {
        card::Group group;
        for (uint32_t i = 0; i < plan.left; ++i) {
            if (i <= place && place - i < plan.right) {
                group.push_back({i, place - i});
            }
        }
        product.groups.push_back(group);
        if (plan.places() > 1) {
            product.places.push_back(static_cast<int>(place));
        }
    }
    card::multiply(product);
    return out;
}

// What has to be added to the sums from the card
class Missing {
public:
    explicit Missing(const Task& t) : rows_(1, t.m), columns_(t.n) {
        const int64_t u = t.of_a.least, v = t.of_b.least;
        const Long all = product(product(u, v), -t.k);
        const std::vector<int64_t> a = v ? sums(t.rows()) : std::vector<int64_t>(t.m), b = u ? sums(t.columns()) : std::vector<int64_t>(t.n);
        for (size_t i = 0; i < a.size(); ++i) {
            rows_.set(0, i, product(v, a[i]) + all);
        }
        for (size_t j = 0; j < b.size(); ++j) {
            columns_[j] = product(u, b[j]);
        }
    }
    // For the four rows from `row` on
    __forceinline Longs of(size_t column, size_t row) const {
        const Long x = columns_[column];
        return rows_.at(0, row) + Longs{_mm256_set1_epi64x(static_cast<int64_t>(x.low)), _mm256_set1_epi64x(x.high)};
    }

private:
    Table rows_;
    std::vector<Long> columns_;
};

// Four sums of products from the card, each of so many parts
__forceinline Longs joined(const int32_t* x, uint32_t words) {
    const auto part = [&](size_t i) { return _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i * host::TILE))); };
    const __m256i zero = _mm256_setzero_si256();
    return {words > 1 ? _mm256_or_si256(part(0), _mm256_slli_epi64(part(1), 32)) : part(0), words > 2 ? part(2) : zero};
}

// `reached`: what of c is done if this throws
void on_card(const Task& t, host::Reached& reached) {
    const Plan plan(t);
    const Int most = plan.inner();
    const uint32_t words = plan.words();
    if (t.k <= most) {
        const Matrix out = start(t);
        const Missing missing(t);
        host::fetch(out, words, t.n, t.m, [&](size_t column, size_t row, const int32_t* x, size_t n) {
            write(t, column, row, n, [&](size_t i) { return joined(x + i, words) + missing.of(column, row + i); });
        }, reached);
        return;
    }
    Table total(t.n, t.m);
    for (Int k = 0; k < t.k; k += most) {
        const Task some = t.inner(k, std::min(most, t.k - k));
        const Matrix out = start(some);
        const Missing missing(some);
        host::Reached none;
        host::fetch(out, words, t.n, t.m, [&](size_t column, size_t row, const int32_t* x, size_t n) {
            for (size_t i = 0; i < n; i += 4) {
                const Longs sum = joined(x + i, words) + missing.of(column, row + i);
                total.set(column, row + i, k ? sum + total.at(column, row + i) : sum);
            }
        }, none);
    }
    host::Work(t.n, [&](size_t j) { write(t, j, 0, t.m, [&](size_t i) { return total.at(j, i); }); }).wait();
}

// Operations a second, measured with a processor of 6 cores and a card on PCIe 4.0 x4; on the card for each pair of bytes
constexpr double HOST = 2.6e11, CARD = 1.35e14, START = 0.6e-3;

void compute(const Task& t) {
    const Plan plan(t);
    const double x = t.m, y = t.n, z = t.k, operations = 2 * x * y * z;
    const double bytes = z * (plan.right * x + plan.left * y) + 4 * plan.words() * x * y;
    if (!worth_sending(bytes, (halves(t) ? 2 : 1) * operations / HOST, START + plan.left * plan.right * operations / CARD)) {
        on_pc(t);
        return;
    }
    const uint64_t high = tiles(t.m), wide = tiles(t.n), inner = std::min(tiles(t.k), tiles(plan.inner()));
    const uint64_t room = inner * (plan.right * high + plan.left * wide) * page_size(Kind::BYTES) +
                          plan.words() * high * wide * page_size(Kind::INTEGERS);
    share(t, room, on_card, on_pc, compute);
}

void begin(Task t) {
    if (t.m <= 0 || t.n <= 0) {
        return;
    }
    if (t.k <= 0 || t.alpha == 0) {
        t.k = 0;
        on_pc(t);
        return;
    }
    t.of_a = range_of(t.rows()), t.of_b = range_of(t.columns());
    compute(t);
}

// The number of the first argument that is wrong, as Fortran counts them, or 0
Int wrong(char ta, char tb, Int m, Int n, Int k, Int lda, Int ldb, Int ldc) {
    const auto plain = [](char t) { return t == 'N' || t == 'T' || t == 'C'; };
    return !plain(ta)                             ? 1
           : !plain(tb)                           ? 2
           : m < 0                                ? 3
           : n < 0                                ? 4
           : k < 0                                ? 5
           : lda < std::max(1, ta == 'N' ? m : k) ? 8
           : ldb < std::max(1, tb == 'N' ? k : n) ? 10
           : ldc < std::max(1, m)                 ? 13
                                                  : 0;
}

}  // namespace

void prepare_long_integers() {
    const std::vector<int32_t> ones(32 * 32, 1);
    for (int32_t most : {(1 << 24) - 1, std::numeric_limits<int32_t>::max()}) {  // three and four bytes; the others are there
        const Range range{most == (1 << 24) - 1 ? 0 : std::numeric_limits<int32_t>::min(), most};
        start(Task{false, false, 32, 32, 32, 1, ones.data(), 32, ones.data(), 32, 0, nullptr, 32, range, range});
    }
}

}  // namespace winblas

using namespace winblas;

extern "C" {

void gemm_s32s32s64_(
    const char* transa, const char* transb, const Int* m, const Int* n, const Int* k, const int* alpha, const int32_t* a, const Int* lda,
    const int32_t* b, const Int* ldb, const int* beta, int64_t* c, const Int* ldc) {
    const char ta = up(transa), tb = up(transb);
    if (const Int argument = wrong(ta, tb, *m, *n, *k, *lda, *ldb, *ldc)) {
        report("gemm_s32s32s64", argument);
        return;
    }
    const Report line("gemm_s32s32s64", *m, *n, *k);
    begin({ta != 'N', tb != 'N', *m, *n, *k, *alpha, a, *lda, b, *ldb, *beta, c, *ldc});
}

void cblas_gemm_s32s32s64(
    int layout, int transa, int transb, int m, int n, int k, int alpha, const int* a, int lda, const int* b, int ldb, int beta,
    long long* c, int ldc) {
    enum { ROWS = 101, COLUMNS = 102 };
    const auto trans = [](int t) { return t == 111 ? 'N' : t == 112 || t == 113 ? 'T' : '?'; };
    if (layout == ROWS) {
        std::swap(transa, transb), std::swap(m, n), std::swap(a, b), std::swap(lda, ldb);
    }
    const char ta = trans(transa), tb = trans(transb);
    const Int argument = layout != ROWS && layout != COLUMNS ? 1 : wrong(ta, tb, m, n, k, lda, ldb, ldc);
    if (argument) {
        report("cblas_gemm_s32s32s64", argument);
        return;
    }
    const Report line("gemm_s32s32s64", m, n, k);
    begin({ta != 'N', tb != 'N', m, n, k, alpha, a, lda, b, ldb, beta, reinterpret_cast<int64_t*>(c), ldc});
}
}
