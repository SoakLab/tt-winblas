// SPDX-License-Identifier: Apache-2.0
// In memory a matrix has its columns one after the other; they become rows on the card. So for c = a b the card computes
// c^T = b^T a^T, and nothing is turned.
#include "products.h"

#include <algorithm>
#include <utility>
#include <vector>

#include "engine.h"
#include "host.h"

namespace winblas {
namespace {

// Bytes that a product takes at most, for tiles of the two matrices and of the result
template <typename T>
uint64_t room(uint64_t in, uint64_t out) {
    return sizeof(T) == 4 ? in * (4096 + 8192 + 26 * 1088) + out * (4096 + 8 * 4096)
                          : in * (8192 + 8192 + 19 * 1088) + out * 8 * 4096;
}

template <typename T>
using Gemm = void(
    const char*, const char*, const Int*, const Int*, const Int*, const T*, const T*, const Int*, const T*, const Int*,
    const T*, T*, const Int*);

template <typename T>
void host_gemm(char ta, char tb, Int m, Int n, Int k, T alpha, const T* a, Int lda, const T* b, Int ldb, T beta, T* c, Int ldc) {
    static Gemm<T>* const function = host_of<T, Gemm<T>>("gemm_");
    function(&ta, &tb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

// Where op(x) has this number
template <typename T>
const T* at(const T* x, Int ld, bool turned, Int row, Int column) {
    return turned ? x + column + size_t(row) * ld : x + row + size_t(column) * ld;
}

// c = alpha op(a) op(b) + beta c on the card, which has room for it. c is only touched when the product is there.
template <typename T>
void card_gemm(bool ta, bool tb, Int m, Int n, Int k, T alpha, const T* a, Int lda, const T* b, Int ldb, T beta, T* c, Int ldc) {
    // The transpose of op(x), which has these rows and columns
    const auto turned = [](const T* x, Int ld, bool t, Int rows, Int columns) {
        if (t) {
            std::swap(rows, columns);
        }
        const Matrix out = Real<T>::allocate(tiles(columns), tiles(rows));  // columns become rows
        host::send<T>({x, size_t(columns), size_t(rows), size_t(ld)}, out);
        return t ? Real<T>::transpose(out) : out;
    };
    const Matrix left = turned(b, ldb, tb, k, n), right = turned(a, lda, ta, m, k);
    Wrong wrong;
    const Matrix product = Real<T>::multiply(left, right, {uint32_t(n), uint32_t(k), uint32_t(m)}, wrong);

    // The card can't cut infinite numbers and NaN: the PC computes those columns and rows, or everything if there are many.
    std::vector<Int> columns, rows;
    for (size_t i = 0; i < wrong.rows.size(); ++i) {
        if (wrong.rows[i]) columns.push_back(Int(i));
    }
    for (size_t i = 0; i < wrong.columns.size(); ++i) {
        if (wrong.columns[i]) rows.push_back(Int(i));
    }
    if (rows.size() + columns.size() > 32) {
        throw Unsuitable();
    }
    const char oa = ta ? 'T' : 'N', ob = tb ? 'T' : 'N';
    std::vector<T> by_column(columns.size() * m), by_row(rows.size() * n);
    for (size_t i = 0; i < columns.size(); ++i) {
        const Int j = columns[i];
        std::copy_n(c + size_t(j) * ldc, m, &by_column[i * m]);
        host_gemm<T>(oa, ob, m, 1, k, alpha, a, lda, at(b, ldb, tb, 0, j), ldb, beta, &by_column[i * m], m);
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        for (Int j = 0; j < n; ++j) by_row[i * n + j] = c[rows[i] + size_t(j) * ldc];
        host_gemm<T>(oa, ob, 1, n, k, alpha, at(a, lda, ta, rows[i], 0), lda, b, ldb, beta, &by_row[i * n], 1);
    }
    host::fetch<T>(product, {c, size_t(n), size_t(m), size_t(ldc)}, alpha, beta);
    for (size_t i = 0; i < columns.size(); ++i) {
        std::copy_n(&by_column[i * m], m, c + size_t(columns[i]) * ldc);
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        for (Int j = 0; j < n; ++j) c[rows[i] + size_t(j) * ldc] = by_row[i * n + j];
    }
}

// The same in pieces for which the card has room. Each of them goes to the PC if the card can't do it: c must not be changed twice.
template <typename T>
bool pieces(bool ta, bool tb, Int m, Int n, Int k, T alpha, const T* a, Int lda, const T* b, Int ldb, T beta, T* c, Int ldc) {
    bool large = false;
    if (try_card([&] {
            const uint64_t in = uint64_t{tiles(k)} * (uint64_t{tiles(m)} + tiles(n)), out = uint64_t{tiles(m)} * tiles(n);
            large = room<T>(in, out) > card::free_memory();
            if (!large) {
                card_gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
            }
            return !large;
        })) {
        return true;
    }
    // In halves. The inner size comes last: then the results have to be added up.
    const Int most = std::max({m, n, k / 4});
    if (!large || most <= 32) {
        host_gemm<T>(ta ? 'T' : 'N', tb ? 'T' : 'N', m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return false;
    }
    const auto half = [](Int x) { return Int(tiles(x) + 1) / 2 * 32; };
    bool first, second;
    if (most == n) {
        const Int h = half(n);
        first = pieces(ta, tb, m, h, k, alpha, a, lda, b, ldb, beta, c, ldc);
        second = pieces(ta, tb, m, n - h, k, alpha, a, lda, at(b, ldb, tb, 0, h), ldb, beta, c + size_t(h) * ldc, ldc);
    } else if (most == m) {
        const Int h = half(m);
        first = pieces(ta, tb, h, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        second = pieces(ta, tb, m - h, n, k, alpha, at(a, lda, ta, h, 0), lda, b, ldb, beta, c + h, ldc);
    } else {
        const Int h = half(k);
        first = pieces(ta, tb, m, n, h, alpha, a, lda, b, ldb, beta, c, ldc);
        second = pieces(ta, tb, m, n, k - h, alpha, at(a, lda, ta, 0, h), lda, at(b, ldb, tb, h, 0), ldb, T(1), c, ldc);
    }
    return first || second;
}

// With each complex number of a as [re, -im; im, re] this is a product of real matrices: a number of b or c is two rows of
// them, just as it is in memory.
template <typename R>
bool complex_pieces(
    char ta, char tb, Int m, Int n, Int k, std::complex<R> alpha, const std::complex<R>* a, Int lda, const std::complex<R>* b,
    Int ldb, std::complex<R> beta, std::complex<R>* c, Int ldc) {
    using C = std::complex<R>;
    constexpr Int SIDE = 64;  // columns, and rows, that a thread turns at a time
    const auto blocks = [](Int n) { return size_t((n + SIDE - 1) / SIDE); };
    // At most 1 GB of a at a time
    const Int most = Int(std::min<size_t>(m, std::max<size_t>(16, (size_t{1} << 30) / (4 * sizeof(R) * size_t(k)) / 16 * 16)));
    const bool simple = beta.imag() == 0;
    const auto turned = room_for<C>(tb == 'N' ? 0 : k, n);
    const auto real = room_for<R>(4 * size_t(most), k);
    const auto product = room_for<C>(simple ? 0 : most, n);
    if (!turned || !real || !product) {
        host_gemm<C>(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return false;
    }
    if (tb != 'N') {
        host::Work(blocks(n), [&, conj = tb == 'C'](size_t block) {
            const Int begin = Int(block) * SIDE, end = std::min(n, begin + SIDE);
            for (Int top = 0; top < k; top += SIDE) {
                for (Int j = begin; j < end; ++j) {
                    for (Int i = top; i < std::min(k, top + SIDE); ++i) {
                        const C x = b[j + size_t(i) * ldb];
                        turned[i + size_t(j) * k] = conj ? std::conj(x) : x;
                    }
                }
            }
        }).wait();
        b = turned.get();
        ldb = k;
    }
    bool used = false;
    for (Int first = 0; first < m; first += most) {
        const Int high = std::min(most, m - first);
        host::Work(blocks(k), [&](size_t block) {
            for (Int j = Int(block) * SIDE; j < std::min(k, Int(block + 1) * SIDE); ++j) {
                R* one = real.get() + 4 * size_t(j) * high;
                R* other = one + 2 * size_t(high);
                for (Int i = 0; i < high; ++i) {
                    C x = *at(a, lda, ta != 'N', first + i, j);
                    x = ta == 'C' ? std::conj(x) : x;
                    x = alpha == C(1) ? x : alpha * x;
                    one[2 * i] = x.real(), one[2 * i + 1] = x.imag();
                    other[2 * i] = -x.imag(), other[2 * i + 1] = x.real();
                }
            }
        }).wait();
        const R* right = reinterpret_cast<const R*>(b);
        if (simple) {
            used |= pieces<R>(
                false, false, 2 * high, n, 2 * k, R(1), real.get(), 2 * high, right, 2 * ldb, beta.real(),
                reinterpret_cast<R*>(c + first), 2 * ldc);
            continue;
        }
        used |= pieces<R>(
            false, false, 2 * high, n, 2 * k, R(1), real.get(), 2 * high, right, 2 * ldb, R(0),
            reinterpret_cast<R*>(product.get()), 2 * high);
        host::Work(blocks(n), [&](size_t block) {
            for (Int j = Int(block) * SIDE; j < std::min(n, Int(block + 1) * SIDE); ++j) {
                C* to = c + first + size_t(j) * ldc;
                const C* from = product.get() + size_t(j) * high;
                for (Int i = 0; i < high; ++i) {
                    to[i] = from[i] + beta * to[i];
                }
            }
        }).wait();
    }
    return used;
}

}  // namespace

template <typename T>
bool multiply(
    char transa, char transb, Int m, Int n, Int k, T alpha, const T* a, Int lda, const T* b, Int ldb, T beta, T* c, Int ldc) {
    // The real matrices of complex ones have twice the rows and the inner size, which have to fit into an Int.
    constexpr Int MOST = 1 << 29;
    if (m > 0 && n > 0 && k > 0 && std::max({m, n, k, lda, ldb, ldc}) < MOST && alpha != T(0) && worth<T>(m, n, k)) {
        if constexpr (IS_COMPLEX<T>) {
            return complex_pieces(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        } else {
            return pieces(transa != 'N', transb != 'N', m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        }
    }
    host_gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return false;
}

#define WB_MULTIPLY(T) \
    template bool multiply<T>(char, char, Int, Int, Int, T, const T*, Int, const T*, Int, T, T*, Int);
WB_MULTIPLY(float)
WB_MULTIPLY(double)
WB_MULTIPLY(std::complex<float>)
WB_MULTIPLY(std::complex<double>)

}  // namespace winblas
