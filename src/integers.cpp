// SPDX-License-Identifier: Apache-2.0
// Products of matrices of 8-bit whole numbers, with 32-bit ones as the result. BLAS has none; these have the names and the
// arguments of Intel MKL and oneDNN.
//
// The multiplier of the card can add up products of whole numbers without any error, for numbers from 0 to 255 and sums below
// 2^31. So 128 is added to numbers with a sign on their way to the card, which gets one byte a number, and what that and the
// offsets of the caller change in the result follows from the sums of the rows and columns:
//
//     sum of (a + x) (b + y) = sum of a b + y (sum of a) + x (sum of b) + k x y
//
// The PC computes these sums while the card multiplies. All of this is exact; the only rounding is that of the result in the
// end, to the nearest whole number that fits into 32 bits.
#include <immintrin.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "bytes.h"
#include "engine.h"
#include "host.h"
#include "products.h"
#include "tt_winblas.h"

namespace winblas {
namespace {

// c = alpha (op(a) + x) (op(b) + y) + beta c + z for matrices by columns. The numbers of a have a sign, those of b with b_flip
// 0x80 too. z is one number ('F'), one for each row of c ('C': a column of them) or one for each column ('R').
struct Task {
    bool ta, tb;
    Int m, n, k;
    double alpha;
    const uint8_t* a;
    Int lda;
    int x;
    const uint8_t* b;
    Int ldb;
    int y;
    uint8_t b_flip;
    double beta;
    int32_t* c;
    Int ldc;
    char kind;
    const int32_t* z;

    // A part of the result
    Task part(Int row, Int rows, Int column, Int columns) const {
        Task t = *this;
        t.m = rows, t.n = columns;
        t.a += ta ? size_t(row) * lda : size_t(row);
        t.b += tb ? size_t(column) : size_t(column) * ldb;
        t.c += row + size_t(column) * ldc;
        t.z += kind == 'C' ? row : kind == 'R' ? column : 0;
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
    bytes::Lines rows(uint8_t flip) const { return {a, size_t(lda), !ta, size_t(m), size_t(k), flip}; }
    bytes::Lines columns() const { return {b, size_t(ldb), tb, size_t(n), size_t(k), b_flip}; }
};

// What has to be added to the sums of products of a + more, which is 0 or 128, and b as Task::columns() has it
class Missing {
public:
    Missing(const Task& t, int more) : rows_(t.m), columns_(t.n) {
        const double x = t.x - more, y = t.y - t.b_flip, k = t.k;
        if (y != 0) {
            rows_ = bytes::sums(t.rows(0x80));  // of a + 128
            for (double& row : rows_) {
                row = y * (row - (128 - more) * k);
            }
        }
        for (double& row : rows_) {
            row += k * x * y;
        }
        if (x != 0) {
            columns_ = bytes::sums(t.columns());
            for (double& column : columns_) {
                column *= x;
            }
        }
    }
    const double* rows() const { return rows_.data(); }
    double column(size_t j) const { return columns_[j]; }

private:
    std::vector<double> rows_, columns_;
};

// Calls what(i, how many) for groups of 4 numbers, where the compiler knows that they are 4, and once for the rest
using Four = std::integral_constant<size_t, 4>;
template <typename What>
__forceinline void fours(size_t n, What&& what) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        what(i, Four{});
    }
    if (i < n) {
        what(i, n - i);
    }
}
template <typename N>
__forceinline __m256d integers(const int32_t* x, N n) {
    int32_t four[4] = {};
    if (n < 4) {
        std::copy_n(x, n, four);
        x = four;
    }
    return _mm256_cvtepi32_pd(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x)));
}
template <typename N>
__forceinline __m256d numbers(const double* x, N n) {
    double four[4] = {};
    if (n < 4) {
        std::copy_n(x, n, four);
        x = four;
    }
    return _mm256_loadu_pd(x);
}

// Writes results: alpha sum + beta c + z
class Results {
public:
    explicit Results(const Task& t) : t_(t), rows_(t.m) {
        for (Int i = 0; i < t.m; ++i) {
            rows_[i] = t.kind == 'C' ? t.z[i] : t.kind == 'F' ? *t.z : 0;
        }
    }
    // For the rows [row, row + n) of a column. sum(i, n): the exact products of n <= 4 of them from row + i on
    template <typename Sum>
    __forceinline void write(size_t column, size_t row, size_t n, Sum&& sum) const {
        int32_t* to = t_.c + row + column * t_.ldc;
        const __m256d alpha = _mm256_set1_pd(t_.alpha), beta = _mm256_set1_pd(t_.beta);
        const __m256d more = _mm256_set1_pd(t_.kind == 'R' ? t_.z[column] : 0);
        const __m256d least = _mm256_set1_pd(std::numeric_limits<int32_t>::min());
        const __m256d most = _mm256_set1_pd(std::numeric_limits<int32_t>::max());
        const bool adds = t_.beta != 0;
        const double* const rows = rows_.data() + row;
        fours(n, [&](size_t i, auto count) {
            __m256d y = _mm256_mul_pd(alpha, sum(i, count));
            if (adds) {
                y = _mm256_add_pd(y, _mm256_mul_pd(beta, integers(to + i, count)));
            }
            y = _mm256_add_pd(y, _mm256_add_pd(more, numbers(rows + i, count)));
            const __m128i out = _mm256_cvtpd_epi32(_mm256_max_pd(least, _mm256_min_pd(most, y)));
            if (count == 4) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(to + i), out);
            } else {
                int32_t four[4];
                _mm_storeu_si128(reinterpret_cast<__m128i*>(four), out);
                std::copy_n(four, count, to + i);
            }
        });
    }

private:
    const Task& t_;
    std::vector<double> rows_;
};

// The sums of products plus what is missing
__forceinline auto exact(const int32_t* x, const Missing& missing, size_t column, size_t row) {
    return [x, rows = missing.rows() + row, more = _mm256_set1_pd(missing.column(column))](size_t i, auto n) {
        return _mm256_add_pd(_mm256_add_pd(integers(x + i, n), numbers(rows + i, n)), more);
    };
}

// The PC

// The blocks that a thread works on stay in its cache. For small results they get smaller, so that there are some for all threads.
constexpr Int HIGH = 288, WIDE = 256, DEEP = 1024, LOW = 48, NARROW = 32;
constexpr size_t LINE = 64;  // bytes of the cache that go together
constexpr Int SAFE = 1 << 16;  // so many products of a number with a sign and one from 0 to 255 have a sum below 2^31

void on_pc(const Task& t) {
    if (t.m <= 0 || t.n <= 0) {
        return;
    }
    const Missing missing(t, 0);
    const Results results(t);
    const auto& kernel = bytes::kernel();
    const bool alone = double(t.m) * t.n * t.k < 1e6;
    Int block_high = HIGH, block_wide = WIDE;
    const auto blocks = [&] { return size_t{parts(t.m, block_high)} * parts(t.n, block_wide); };
    while (!alone && blocks() < 2 * host::threads() && block_high * block_wide > LOW * NARROW) {
        if (block_wide > NARROW && (block_wide >= block_high || block_high == LOW)) {
            block_wide /= 2;
        } else {
            block_high = block_high == HIGH ? HIGH / 2 : LOW;
        }
    }
    const Int down = Int(parts(t.m, block_high));
    const auto part = [&](size_t index) {
        const Int row = Int(index) % down * block_high, column = Int(index) / down * block_wide;
        const Int high = std::min(block_high, t.m - row), wide = std::min(block_wide, t.n - column);
        const size_t step = parts(high, kernel.rows) * kernel.rows, columns = parts(wide, bytes::COLUMNS) * bytes::COLUMNS;
        const size_t deep = std::min<size_t>(DEEP, (size_t(t.k) + 3) / 4 * 4);
        thread_local std::vector<uint8_t> memory;  // new memory is slow the first time
        memory.resize(std::max(memory.size(), (step + columns) * deep + 4 * step * columns + 2 * LINE));
        uint8_t* const a = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(memory.data()) + LINE - 1) / LINE * LINE);
        uint8_t* const b = a + step * deep;
        int32_t* const sums = reinterpret_cast<int32_t*>(a + parts((step + columns) * deep, LINE) * LINE);
        std::fill_n(sums, step * columns, 0);
        std::vector<double> total(t.k > SAFE ? step * columns : 0);
        const bytes::Lines left = t.rows(0), right = t.columns();
        for (Int k = 0; k < t.k; k += DEEP) {
            const Int length = std::min(DEEP, t.k - k);
            const size_t groups = parts(length, 4);
            bytes::pack(left, row, high, k, length, kernel.rows, a);
            bytes::pack(right, column, wide, k, length, bytes::COLUMNS, b);
            for (size_t j = 0; j < columns; j += bytes::COLUMNS) {
                for (size_t i = 0; i < step; i += kernel.rows) {
                    kernel.add(groups, a + i * groups * 4, b + j * groups * 4, sums + i + j * step, step);
                }
            }
            if (!total.empty() && ((k + DEEP) % SAFE == 0 || k + DEEP >= t.k)) {
                for (size_t i = 0; i < total.size(); ++i) {
                    total[i] += std::exchange(sums[i], 0);
                }
            }
        }
        for (Int j = 0; j < wide; ++j) {
            const auto sum = exact(sums + j * step, missing, column + j, row);  // sums are 0 now if there is a total
            if (total.empty()) {
                results.write(column + j, row, high, sum);
            } else {
                results.write(column + j, row, high, [&, from = &total[j * step]](size_t i, auto n) {
                    return _mm256_add_pd(sum(i, n), numbers(from + i, n));
                });
            }
        }
    };
    const size_t n = blocks();
    if (alone) {
        for (size_t i = 0; i < n; ++i) {
            part(i);
        }
    } else {
        host::Work(n, part).wait();
    }
}

// The card

constexpr Int INNER = 32768;  // so many products of numbers from 0 to 255 have a sum below 2^31

// c^T = op(b)^T op(a)^T: columns in the memory of the PC are rows on the card
Matrix start(const Task& t) {
    const auto allocate = [](Int rows, Int columns, Kind kind) {
        return Matrix{{card::allocate(tiles(rows) * tiles(columns), kind), 0, tiles(columns)}, tiles(rows), tiles(columns)};
    };
    const Matrix left = allocate(t.n, t.k, Kind::BYTES), right = allocate(t.k, t.m, Kind::BYTES);
    host::send(t.columns(), left);
    host::send(bytes::Lines{t.a, size_t(t.lda), t.ta, size_t(t.k), size_t(t.m), 0x80}, right);
    const Matrix out = allocate(t.n, t.m, Kind::INTEGERS);
    const auto whole = [&](const Matrix& x, uint32_t lines) {
        return card::Slices{.buffer = x.place.buffer, .powers = {}, .lines = lines, .length = tiles(t.k), .first = 0, .count = lines};
    };
    card::multiply({.left = whole(left, left.rows), .right = whole(right, right.columns), .inner = tiles(t.k), .groups = {{{0, 0}}},
                    .out = out.place});
    return out;
}

// `reached`: what of c is done if this throws
void on_card(const Task& t, host::Reached& reached) {
    const Results results(t);
    if (t.k <= INNER) {
        const Matrix out = start(t);
        const Missing missing(t, 128);
        host::fetch(out, t.n, t.m, [&](size_t column, size_t row, const int32_t* x, size_t n) {
            results.write(column, row, n, exact(x, missing, column, row));
        }, reached);
        return;
    }
    const auto total = room_for<double>(t.m, t.n);
    if (!total) {
        throw Refused("the PC has no memory left for it");
    }
    for (Int k = 0; k < t.k; k += INNER) {
        const Task some = t.inner(k, std::min(INNER, t.k - k));
        const Matrix out = start(some);
        const Missing missing(some, 128);
        host::Reached none;
        host::fetch(out, t.n, t.m, [&](size_t column, size_t row, const int32_t* x, size_t n) {
            double* to = &total[row + column * t.m];
            const auto sum = exact(x, missing, column, row);
            fours(n, [&](size_t i, auto count) {
                double four[4];
                _mm256_storeu_pd(four, k ? _mm256_add_pd(sum(i, count), numbers(to + i, count)) : sum(i, count));
                std::copy_n(four, count, to + i);
            });
        }, none);
    }
    host::Work(t.n, [&](size_t j) {
        results.write(j, 0, t.m, [from = &total[j * t.m]](size_t i, auto n) { return numbers(from + i, n); });
    }).wait();
}

// Operations a second, measured with a processor of 6 cores and a card on PCIe 4.0 x4
constexpr double HOST = 2.2e12, CARD = 1.35e14, START = 0.6e-3;

void compute(const Task& t) {
    const double numbers = double(t.m) * t.n, in = double(t.k) * (double(t.m) + t.n);
    const double operations = 2 * numbers * t.k;
    if (t.m <= 0 || t.n <= 0) {
        return;
    }
    if (t.k <= 0 || t.alpha == 0) {
        Task none = t;
        none.k = 0;
        on_pc(none);
        return;
    }
    if (!worth_sending(in + 4 * numbers, operations / HOST, START + operations / CARD)) {
        on_pc(t);
        return;
    }
    bool large = false;
    host::Reached reached;
    if (try_card([&] {
            const uint64_t inner = std::min(tiles(t.k), tiles(INNER));
            const uint64_t room = inner * (uint64_t{tiles(t.m)} + tiles(t.n)) * page_size(Kind::BYTES) +
                                  uint64_t{tiles(t.m)} * tiles(t.n) * page_size(Kind::INTEGERS);
            large = room > card::free_memory();
            if (!large) {
                on_card(t, reached);
            }
            return !large;
        })) {
        return;
    }
    const Int most = std::max(t.m, t.n);
    if (large && most > 32) {
        const Int h = half(most);
        const bool across = t.n == most;
        compute(across ? t.part(0, t.m, 0, h) : t.part(0, h, 0, t.n));
        compute(across ? t.part(0, t.m, h, t.n - h) : t.part(h, t.m - h, 0, t.n));
        return;
    }
    // What is there stays: with beta it can't be done twice.
    const Int column = std::min(t.n, Int(32 * reached.row)), row = std::min(t.m, Int(32 * reached.column));
    const Int next = row ? std::min(t.n, column + 32) : column;
    on_pc(t.part(row, t.m - row, column, next - column));
    on_pc(t.part(0, t.m, next, t.n - next));
}

}  // namespace

void prepare_integers() {
    const std::vector<uint8_t> ones(32 * 32, 1);
    start({false, false, 32, 32, 32, 1, ones.data(), 32, 0, ones.data(), 32, 0, 0, 0, nullptr, 32, 'F', nullptr});
}

namespace {

char up(const char* c) { return char(std::toupper(static_cast<unsigned char>(*c))); }

// The number of the first argument that is wrong, as Fortran counts them, or 0
Int wrong(char ta, char tb, char kind, Int m, Int n, Int k, Int lda, Int ldb, Int ldc) {
    const auto plain = [](char t) { return t == 'N' || t == 'T' || t == 'C'; };
    return !plain(ta)                                  ? 1
           : !plain(tb)                                ? 2
           : kind != 'F' && kind != 'C' && kind != 'R' ? 3
           : m < 0                                     ? 4
           : n < 0                                     ? 5
           : k < 0                                     ? 6
           : lda < std::max(1, ta == 'N' ? m : k)      ? 9
           : ldb < std::max(1, tb == 'N' ? k : n)      ? 12
           : ldc < std::max(1, m)                      ? 16
                                                       : 0;
}

void report(const char* name, Int argument) {
    static auto* const host = on_host<void(const char*, const Int*, size_t)>("xerbla_");
    host(name, &argument, std::strlen(name));
}

// Both functions of oneDNN. Its matrices are stored by rows, and it takes offsets off.
int by_rows(
    const char* name, char transa, char transb, char offsetc, int64_t m, int64_t n, int64_t k, float alpha, const void* a, int64_t lda,
    int ao, uint8_t a_flip, const int8_t* b, int64_t ldb, int8_t bo, float beta, int32_t* c, int64_t ldc, const int32_t* co) {
    enum { SUCCESS = 0, INVALID = 2, UNIMPLEMENTED = 3 };
    const char ta = up(&transa), tb = up(&transb), kind = up(&offsetc);
    if (!a || !b || !c || !co || ta == 'C' || tb == 'C') {
        return INVALID;
    }
    if (std::max({m, n, k, lda, ldb, ldc}) > std::numeric_limits<Int>::max()) {
        return UNIMPLEMENTED;
    }
    const char turned = kind == 'C' ? 'R' : kind == 'R' ? 'C' : kind;
    if (std::min({m, n, k, lda, ldb, ldc}) < 0 || wrong(tb, ta, turned, Int(n), Int(m), Int(k), Int(ldb), Int(lda), Int(ldc))) {
        return INVALID;
    }
    const Report line(name, Int(m), Int(n), Int(k));
    compute({tb == 'T', ta == 'T', Int(n), Int(m), Int(k), alpha, reinterpret_cast<const uint8_t*>(b), Int(ldb), -bo,
             static_cast<const uint8_t*>(a), Int(lda), -ao, a_flip, beta, c, Int(ldc), turned, co});
    return SUCCESS;
}

}  // namespace
}  // namespace winblas

using namespace winblas;

extern "C" {

void gemm_s8u8s32_(
    const char* transa, const char* transb, const char* offsetc, const Int* m, const Int* n, const Int* k, const float* alpha,
    const int8_t* a, const Int* lda, const int8_t* ao, const uint8_t* b, const Int* ldb, const int8_t* bo, const float* beta,
    int32_t* c, const Int* ldc, const int32_t* co) {
    const char ta = up(transa), tb = up(transb), kind = up(offsetc);
    if (const Int argument = wrong(ta, tb, kind, *m, *n, *k, *lda, *ldb, *ldc)) {
        report("GEMM_S8U8S32", argument);
        return;
    }
    const Report line("gemm_s8u8s32", *m, *n, *k);
    compute({ta != 'N', tb != 'N', *m, *n, *k, *alpha, reinterpret_cast<const uint8_t*>(a), *lda, *ao, b, *ldb, *bo, 0, *beta, c,
             *ldc, kind, co});
}

void cblas_gemm_s8u8s32(
    int layout, int transa, int transb, int offsetc, int m, int n, int k, float alpha, const void* a, int lda, signed char ao,
    const void* b, int ldb, signed char bo, float beta, int32_t* c, int ldc, const int32_t* co) {
    enum { ROWS = 101, COLUMNS = 102 };
    const auto trans = [](int t) { return t == 111 ? 'N' : t == 112 || t == 113 ? 'T' : '?'; };
    const bool rows = layout == ROWS;
    const char kind = offsetc == 173 ? 'F' : offsetc == (rows ? 171 : 172) ? 'C' : offsetc == (rows ? 172 : 171) ? 'R' : '?';
    if (rows) {  // The transpose: then the matrix whose numbers have a sign is a again.
        std::swap(transa, transb), std::swap(m, n), std::swap(a, b), std::swap(lda, ldb), std::swap(ao, bo);
    }
    const char ta = trans(transa), tb = trans(transb);
    const Int argument = !rows && layout != COLUMNS ? 1 : wrong(ta, tb, kind, m, n, k, lda, ldb, ldc);
    if (argument) {
        report("cblas_gemm_s8u8s32", argument);
        return;
    }
    const Report line("gemm_s8u8s32", m, n, k);
    compute({ta != 'N', tb != 'N', m, n, k, alpha, static_cast<const uint8_t*>(a), lda, ao, static_cast<const uint8_t*>(b), ldb, bo, 0,
             beta, c, ldc, kind, co});
}

int dnnl_gemm_u8s8s32(
    char transa, char transb, char offsetc, int64_t m, int64_t n, int64_t k, float alpha, const uint8_t* a, int64_t lda, uint8_t ao,
    const int8_t* b, int64_t ldb, int8_t bo, float beta, int32_t* c, int64_t ldc, const int32_t* co) {
    return by_rows("gemm_u8s8s32", transa, transb, offsetc, m, n, k, alpha, a, lda, ao, 0, b, ldb, bo, beta, c, ldc, co);
}

int dnnl_gemm_s8s8s32(
    char transa, char transb, char offsetc, int64_t m, int64_t n, int64_t k, float alpha, const int8_t* a, int64_t lda, int8_t ao,
    const int8_t* b, int64_t ldb, int8_t bo, float beta, int32_t* c, int64_t ldc, const int32_t* co) {
    return by_rows("gemm_s8s8s32", transa, transb, offsetc, m, n, k, alpha, a, lda, ao, 0x80, b, ldb, bo, beta, c, ldc, co);
}
}
