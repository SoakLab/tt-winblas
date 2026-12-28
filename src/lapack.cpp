// SPDX-License-Identifier: Apache-2.0
// All of these halve their matrices, as the functions for triangles in blas.cpp do: nearly all of the work are products then,
// and blocks for which the card is not worth it go to LAPACK on the PC.
#include "lapack.h"

#include <cctype>
#include <cmath>
#include <utility>

#include "host.h"

namespace winblas {
namespace {

using Length = size_t;  // of a character argument: Fortran passes it behind all others

// Calls a function of the library on the PC, such as "potrf_", for numbers of type T
#define HOST(name, ...)                                                                       \
    do {                                                                                      \
        static void* const function = host_function((TYPE<T> + std::string(name)).c_str()); \
        call(function, __VA_ARGS__);                                                          \
    } while (0)
template <typename... Arguments>
void call(void* function, Arguments... arguments) {
    reinterpret_cast<void (*)(Arguments...)>(function)(arguments...);
}
template <typename T>
constexpr const char* ORGQR = IS_COMPLEX<T> ? "ungqr_" : "orgqr_";
template <typename T>
constexpr const char* ORMQR = IS_COMPLEX<T> ? "unmqr_" : "ormqr_";

char up(Char c) { return char(std::toupper(static_cast<unsigned char>(*c))); }
bool lower_or_upper(Char c) { return up(c) == 'L' || up(c) == 'U'; }

// Matrices up to this size go to LAPACK on the PC. The functions here are faster for larger ones even if the card is not worth
// it for any of their products: LAPACK has more of its work outside of products.
constexpr Int SMALL = 256;

// If products can be most of the work in a system of n equations
bool many(Int n, Int nrhs) { return n > SMALL && nrhs >= 32; }

// The functions of BLAS with values

template <typename T>
void product(char ta, char tb, Int m, Int n, Int k, T alpha, const T* a, Int lda, const T* b, Int ldb, T beta, T* c, Int ldc) {
    if (m > 0 && n > 0) {
        gemm<T>(&ta, &tb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
    }
}
// c = alpha a a^H + c, or alpha a^H a + c if trans is 'C'
template <typename T>
void square(bool lower, char trans, Int n, Int k, RealOf<T> alpha, const T* a, Int lda, T* c, Int ldc) {
    const RealOf<T> one = 1;
    syrk<T, IS_COMPLEX<T>>(lower ? "L" : "U", &trans, &n, &k, &alpha, a, &lda, &one, c, &ldc);
}
template <typename T>
void solve(char side, bool lower, char trans, bool unit, Int m, Int n, T alpha, const T* a, Int lda, T* b, Int ldb) {
    if (m > 0 && n > 0) {
        trsm<T>(&side, lower ? "L" : "U", &trans, unit ? "U" : "N", &m, &n, &alpha, a, &lda, b, &ldb);
    }
}
template <typename T>
void triangle_times(
    char side, bool lower, char trans, Int m, Int n, T alpha, const T* a, Int lda, T* b, Int ldb, bool unit = false) {
    if (m > 0 && n > 0) {
        trmm<T>(&side, lower ? "L" : "U", &trans, unit ? "U" : "N", &m, &n, &alpha, a, &lda, b, &ldb);
    }
}

// Calls each(column) for n columns, on several threads
template <typename Each>
void over_columns(Int n, Each each) {
    constexpr Int WIDE = 16;
    host::Work(size_t((n + WIDE - 1) / WIDE), [&](size_t block) {
        for (Int j = Int(block) * WIDE; j < std::min(n, Int(block + 1) * WIDE); ++j) {
            each(j);
        }
    }).wait();
}

// The smallest blocks. LAPACK on the PC is faster with one thread for them than with all.
constexpr Int LEAF = 256;     // of triangles
constexpr Int COLUMNS = 64;   // columns of an LU factorization
constexpr Int NARROW = 32;    // reflections

class OneThread {
public:
    OneThread() {
        std::lock_guard lock(mutex_);
        if (users_++ == 0) {
            static auto* const get = on_host<int()>("openblas_get_num_threads");
            before_ = get();
            set(1);
        }
    }
    ~OneThread() {
        std::lock_guard lock(mutex_);
        if (--users_ == 0) {
            set(before_);
        }
    }

private:
    static void set(int n) {
        static auto* const function = on_host<void(int)>("openblas_set_num_threads");
        function(n);
    }
    // The number is one for the whole library, and other threads of the program may be here at the same time.
    static inline std::mutex mutex_;
    static inline int users_ = 0, before_ = 0;
};

// Cholesky

template <typename T>
Int potrf_blocks(bool lower, Int n, T* a, Int lda) {
    const Int h = half(n), rest = n - h;
    Int info = 0;
    if (n <= LEAF) {
        const OneThread one;
        HOST("potrf_", Char(lower ? "L" : "U"), Size(&n), a, Size(&lda), &info, Length(1));
        return info;
    }
    if (info = potrf_blocks<T>(lower, h, a, lda)) {
        return info;
    }
    T* const beside = lower ? at(a, lda, h, 0) : at(a, lda, 0, h);
    T* const last = at(a, lda, h, h);
    if (lower) {
        solve<T>('R', true, 'C', false, rest, h, T(1), a, lda, beside, lda);
    } else {
        solve<T>('L', false, 'C', false, h, rest, T(1), a, lda, beside, lda);
    }
    square<T>(lower, lower ? 'N' : 'C', rest, h, -1, beside, lda, last, lda);
    info = potrf_blocks<T>(lower, rest, last, lda);
    return info ? info + h : 0;
}

template <typename T>
void potrs_blocks(bool lower, Int n, Int nrhs, const T* a, Int lda, T* b, Int ldb) {
    solve<T>('L', lower, lower ? 'N' : 'C', false, n, nrhs, T(1), a, lda, b, ldb);
    solve<T>('L', lower, lower ? 'C' : 'N', false, n, nrhs, T(1), a, lda, b, ldb);
}

// l^H l for a lower triangle, u u^H for an upper one
template <typename T>
void lauum_blocks(bool lower, Int n, T* a, Int lda) {
    const Int h = half(n), rest = n - h;
    if (n <= LEAF) {
        const OneThread one;
        Int info;
        HOST("lauum_", Char(lower ? "L" : "U"), Size(&n), a, Size(&lda), &info, Length(1));
        return;
    }
    T* const beside = lower ? at(a, lda, h, 0) : at(a, lda, 0, h);
    T* const last = at(a, lda, h, h);
    lauum_blocks<T>(lower, h, a, lda);
    square<T>(lower, lower ? 'C' : 'N', h, rest, 1, beside, lda, a, lda);
    if (lower) {
        triangle_times<T>('L', true, 'C', rest, h, T(1), last, lda, beside, lda);
    } else {
        triangle_times<T>('R', false, 'C', h, rest, T(1), last, lda, beside, lda);
    }
    lauum_blocks<T>(lower, rest, last, lda);
}

// Triangles

// The first zero on the diagonal, counted from 1, or 0
template <typename T>
Int zero_on_diagonal(Int n, const T* a, Int lda) {
    for (Int i = 0; i < n; ++i) {
        if (*at(a, lda, i, i) == T(0)) return i + 1;
    }
    return 0;
}

template <typename T>
void trtri_blocks(bool lower, bool unit, Int n, T* a, Int lda) {
    const Int h = half(n), rest = n - h;
    if (n <= LEAF) {
        const OneThread one;
        Int info;
        HOST("trtri_", Char(lower ? "L" : "U"), Char(unit ? "U" : "N"), Size(&n), a, Size(&lda), &info, Length(1), Length(1));
        return;
    }
    T* const last = at(a, lda, h, h);
    if (lower) {
        T* const under = at(a, lda, h, 0);
        solve<T>('R', true, 'N', unit, rest, h, T(-1), a, lda, under, lda);
        solve<T>('L', true, 'N', unit, rest, h, T(1), last, lda, under, lda);
    } else {
        T* const above = at(a, lda, 0, h);
        solve<T>('L', false, 'N', unit, h, rest, T(-1), a, lda, above, lda);
        solve<T>('R', false, 'N', unit, h, rest, T(1), last, lda, above, lda);
    }
    trtri_blocks<T>(lower, unit, h, a, lda);
    trtri_blocks<T>(lower, unit, rest, last, lda);
}

// LU

template <typename T>
void swap_rows(Int n, T* a, Int lda, Int first, Int last, const Int* ipiv, Int step = 1) {
    if (n > 0) {
        ++first;
        HOST("laswp_", Size(&n), a, Size(&lda), Size(&first), Size(&last), ipiv, Size(&step));
    }
}

template <typename T>
Int getrf_blocks(Int m, Int n, T* a, Int lda, Int* ipiv) {
    const Int k = std::min(m, n), h = half(k);
    Int info = 0;
    if (k <= COLUMNS && (n <= m || n <= 2 * COLUMNS)) {
        const OneThread one;
        HOST("getrf_", Size(&m), Size(&n), a, Size(&lda), ipiv, &info);
        return info;
    }
    if (n > m) {
        info = getrf_blocks<T>(m, m, a, lda, ipiv);
        T* const right = at(a, lda, 0, m);
        swap_rows<T>(n - m, right, lda, 0, m, ipiv);
        solve<T>('L', true, 'N', true, m, n - m, T(1), a, lda, right, lda);
        return info;
    }
    info = getrf_blocks<T>(m, h, a, lda, ipiv);
    T* const right = at(a, lda, 0, h);
    T* const last = at(a, lda, h, h);
    swap_rows<T>(n - h, right, lda, 0, h, ipiv);
    solve<T>('L', true, 'N', true, h, n - h, T(1), a, lda, right, lda);
    product<T>('N', 'N', m - h, n - h, h, T(-1), a + h, lda, right, lda, T(1), last, lda);
    const Int second = getrf_blocks<T>(m - h, n - h, last, lda, ipiv + h);
    for (Int i = h; i < n; ++i) {
        ipiv[i] += h;
    }
    swap_rows<T>(h, a, lda, h, n, ipiv);
    return info ? info : second ? second + h : 0;
}

template <typename T>
void getrs_blocks(char trans, Int n, Int nrhs, const T* a, Int lda, const Int* ipiv, T* b, Int ldb) {
    if (trans == 'N') {
        swap_rows<T>(nrhs, b, ldb, 0, n, ipiv);
        solve<T>('L', true, 'N', true, n, nrhs, T(1), a, lda, b, ldb);
        solve<T>('L', false, 'N', false, n, nrhs, T(1), a, lda, b, ldb);
    } else {
        solve<T>('L', false, trans, false, n, nrhs, T(1), a, lda, b, ldb);
        solve<T>('L', true, trans, true, n, nrhs, T(1), a, lda, b, ldb);
        swap_rows<T>(nrhs, b, ldb, 0, n, ipiv, -1);
    }
}

// QR: reflections as I - v t v^H with an upper triangle t. v is an m by k matrix with ones on the diagonal and zeros above it:
// geqrf leaves the rest of it below the diagonal of the matrix. The products leave out its first k rows, which are a triangle.
// So there are no zeros in them, and next to the ones there all other numbers would look small.

// c = q c for q = I - v t v^H, or c q if not `left`, with q^H if trans is 'C'; `work` has room for k rows, or columns, of c.
template <typename T>
void apply(bool left, char trans, Int m, Int n, Int k, const T* v, Int ldv, const T* t, Int ldt, T* c, Int ldc, T* work) {
    const T one = 1;
    const auto take = [=] {
        over_columns(left ? n : k, [=](Int j) { std::copy_n(at(c, ldc, 0, j), left ? k : m, at(work, left ? k : m, 0, j)); });
    };
    const auto give = [=] {
        over_columns(left ? n : k, [=](Int j) {
            const T* const from = at(work, left ? k : m, 0, j);
            T* const to = at(c, ldc, 0, j);
            for (Int i = 0; i < (left ? k : m); ++i) {
                to[i] -= from[i];
            }
        });
    };
    const T* const v2 = v + k;
    take();
    if (left) {
        triangle_times<T>('L', true, 'C', k, n, one, v, ldv, work, k, true);
        product<T>('C', 'N', k, n, m - k, one, v2, ldv, c + k, ldc, one, work, k);
        triangle_times<T>('L', false, trans, k, n, one, t, ldt, work, k);
        product<T>('N', 'N', m - k, n, k, -one, v2, ldv, work, k, one, c + k, ldc);
        triangle_times<T>('L', true, 'N', k, n, one, v, ldv, work, k, true);
    } else {
        T* const c2 = at(c, ldc, 0, k);
        triangle_times<T>('R', true, 'N', m, k, one, v, ldv, work, m, true);
        product<T>('N', 'N', m, k, n - k, one, c2, ldc, v2, ldv, one, work, m);
        triangle_times<T>('R', false, trans, m, k, one, t, ldt, work, m);
        product<T>('N', 'C', m, n - k, k, -one, work, m, v2, ldv, one, c2, ldc);
        triangle_times<T>('R', true, 'C', m, k, one, v, ldv, work, m, true);
    }
    give();
}

// The part of t above the diagonal for the k reflections of two blocks, the first one of h: -t1 v1^H v2 t2
template <typename T>
void join(Int m, Int k, Int h, const T* v, Int ldv, T* t, Int ldt) {
    T* const to = at(t, ldt, 0, h);
    const Int rest = k - h;
    for (Int j = 0; j < rest; ++j) {
        for (Int i = 0; i < h; ++i) {
            to[i + size_t(j) * ldt] = conjugate(*at(v, ldv, h + j, i));
        }
    }
    triangle_times<T>('R', true, 'N', h, rest, T(1), at(v, ldv, h, h), ldv, to, ldt, true);
    product<T>('C', 'N', h, rest, m - k, T(1), v + k, ldv, at(v, ldv, k, h), ldv, T(1), to, ldt);
    triangle_times<T>('L', false, 'N', h, rest, T(-1), t, ldt, to, ldt);
    triangle_times<T>('R', false, 'N', h, rest, T(1), at(t, ldt, h, h), ldt, to, ldt);
}

template <typename T>
void triangle_of(Int m, Int k, const T* v, Int ldv, const T* tau, T* t, Int ldt) {
    if (k <= NARROW) {
        const OneThread one;
        HOST("larft_", Char("F"), Char("C"), Size(&m), Size(&k), const_cast<T*>(v), Size(&ldv), tau, t, Size(&ldt), Length(1), Length(1));
        return;
    }
    const Int h = half(k);
    triangle_of<T>(m, h, v, ldv, tau, t, ldt);
    triangle_of<T>(m - h, k - h, at(v, ldv, h, h), ldv, tau + h, at(t, ldt, h, h), ldt);
    join<T>(m, k, h, v, ldv, t, ldt);
}

// The QR factorization of a with m >= n. t: n x n, where the parts above the diagonal that nothing needs are left out unless
// `whole`; work: room for n x n / 4
template <typename T>
void geqrf_blocks(Int m, Int n, T* a, Int lda, T* tau, T* t, Int ldt, T* work, bool whole) {
    if (n <= NARROW) {
        Int info;
        const OneThread one;
        HOST("geqrt3_", Size(&m), Size(&n), a, Size(&lda), t, Size(&ldt), &info);
        for (Int j = 0; j < n; ++j) {
            tau[j] = *at(t, ldt, j, j);
        }
        return;
    }
    const Int h = half(n);
    geqrf_blocks<T>(m, h, a, lda, tau, t, ldt, work, true);
    apply<T>(true, 'C', m, n - h, h, a, lda, t, ldt, at(a, lda, 0, h), lda, work);
    geqrf_blocks<T>(m - h, n - h, at(a, lda, h, h), lda, tau + h, at(t, ldt, h, h), ldt, work, whole);
    if (whole) {
        join<T>(m, n, h, a, lda, t, ldt);
    }
}

// The first k columns of I - v t v^H: v is [v1; v2] with a triangle v1, and this is [1 - v1 t v1^H; -v2 t v1^H].
template <typename T>
void own_columns(Int m, Int k, const T* v, Int ldv, const T* t, Int ldt, T* to, Int ld) {
    over_columns(k, [=](Int j) {  // t in the first k rows
        std::copy_n(at(t, ldt, 0, j), j + 1, at(to, ld, 0, j));
        std::fill(at(to, ld, j + 1, j), at(to, ld, m, j), T(0));
    });
    triangle_times<T>('R', true, 'C', k, k, T(-1), v, ldv, to, ld, true);
    product<T>('N', 'N', m - k, k, k, T(1), v + k, ldv, to, ld, T(0), to + k, ld);
    triangle_times<T>('L', true, 'N', k, k, T(1), v, ldv, to, ld, true);
    for (Int j = 0; j < k; ++j) {
        *at(to, ld, j, j) += T(1);
    }
}

constexpr Int WIDE = 512;  // reflections that are applied together

// Calls each(first, count) for blocks of k reflections, from the first or from the last one on, until one returns false
template <typename Each>
bool over_blocks(Int k, bool forward, Each each) {
    const Int count = (k + WIDE - 1) / WIDE;
    for (Int i = 0; i < count; ++i) {
        const Int first = (forward ? i : count - 1 - i) * WIDE;
        if (!each(first, std::min(WIDE, k - first))) return false;
    }
    return true;
}

template <typename T>
bool ormqr_blocks(bool left, char trans, Int m, Int n, Int k, const T* a, Int lda, const T* tau, T* c, Int ldc) {
    const Int size = left ? m : n;
    const auto t = room_for<T>(WIDE, WIDE), work = room_for<T>(WIDE, left ? n : m);
    return t && work && over_blocks(k, left == (trans != 'N'), [&](Int first, Int count) {
        const T* const v = at(a, lda, first, first);
        triangle_of<T>(size - first, count, v, lda, tau + first, t.get(), WIDE);
        apply<T>(
            left, trans, left ? m - first : m, left ? n : n - first, count, v, lda, t.get(), WIDE,
            left ? c + first : at(c, ldc, 0, first), ldc, work.get());
        return true;
    });
}

template <typename T>
bool orgqr_blocks(Int m, Int n, Int k, T* a, Int lda, const T* tau) {
    const auto v = room_for<T>(m, k), t = room_for<T>(WIDE, WIDE), work = room_for<T>(WIDE, n);
    if (!v || !t || !work) {
        return false;
    }
    over_columns(n, [&](Int j) {
        if (j < k) {
            std::copy(at(a, lda, j + 1, j), at(a, lda, m, j), at(v.get(), m, j + 1, j));
        }
        std::fill_n(at(a, lda, 0, j), m, T(0));
        *at(a, lda, j, j) = 1;
    });
    return over_blocks(k, false, [&](Int first, Int count) {
        const T* const reflections = at(v.get(), m, first, first);
        T* const to = at(a, lda, first, first);
        const Int rest = n - first - count;
        triangle_of<T>(m - first, count, reflections, m, tau + first, t.get(), WIDE);
        // The rows of a that belong to these reflections are zeros right of its diagonal: v^H c is a product less there.
        apply<T>(true, 'N', m - first, rest, count, reflections, m, t.get(), WIDE, at(to, lda, 0, count), lda, work.get());
        // Its own columns: the first ones of I - v t v^H
        own_columns<T>(m - first, count, reflections, m, t.get(), WIDE, to, lda);
        return true;
    });
}

// The size of `work` that a caller should give, as LAPACK reports it there
template <typename T>
void report_work(T* work, Int columns) {
    work[0] = T(RealOf<T>(std::max<Int>(1, columns)) * 32);
}

template <typename T>
bool all_of_normal_size(Int m, Int n, const T* a, Int lda) {
    using R = RealOf<T>;
    // LAPACK scales matrices outside of this range.
    const R small = std::numeric_limits<R>::min() / std::numeric_limits<R>::epsilon(), large = 1 / small;
    const auto most = room_for<R>(n);
    if (!most) {
        return false;
    }
    over_columns(n, [&](Int j) {
        R found = 0;
        for (Int i = 0; i < m; ++i) {
            const T x = *at(a, lda, i, j);
            const R size = std::max(std::abs(std::real(x)), std::abs(std::imag(x)));
            found = size <= found ? found : size;  // NaN stays
        }
        most[j] = found;
    });
    R all = 0;
    for (Int j = 0; j < n; ++j) {
        all = most[j] <= all ? all : most[j];
    }
    return all >= small && all <= large;
}

}  // namespace

template <typename T>
void potrf(Char uplo, Size n, T* a, Size lda, Int* info) {
    Report report(TYPE<T>, "potrf", *n, 0, 0);
    if (lower_or_upper(uplo) && *n > SMALL && *lda >= *n) {
        *info = potrf_blocks<T>(up(uplo) == 'L', *n, a, *lda);
        return;
    }
    HOST("potrf_", uplo, n, a, lda, info, Length(1));
}

template <typename T>
void potrs(Char uplo, Size n, Size nrhs, const T* a, Size lda, T* b, Size ldb, Int* info) {
    Report report(TYPE<T>, "potrs", *n, *nrhs, 0);
    if (lower_or_upper(uplo) && many(*n, *nrhs) && *lda >= *n && *ldb >= *n) {
        *info = 0;
        potrs_blocks<T>(up(uplo) == 'L', *n, *nrhs, a, *lda, b, *ldb);
        return;
    }
    HOST("potrs_", uplo, n, nrhs, a, lda, b, ldb, info, Length(1));
}

template <typename T>
void posv(Char uplo, Size n, Size nrhs, T* a, Size lda, T* b, Size ldb, Int* info) {
    Report report(TYPE<T>, "posv", *n, *nrhs, 0);
    if (lower_or_upper(uplo) && *n > SMALL && *nrhs > 0 && *lda >= *n && *ldb >= *n) {
        const bool lower = up(uplo) == 'L';
        *info = potrf_blocks<T>(lower, *n, a, *lda);
        if (*info == 0) {
            potrs_blocks<T>(lower, *n, *nrhs, a, *lda, b, *ldb);
        }
        return;
    }
    HOST("posv_", uplo, n, nrhs, a, lda, b, ldb, info, Length(1));
}

template <typename T>
void lauum(Char uplo, Size n, T* a, Size lda, Int* info) {
    Report report(TYPE<T>, "lauum", *n, 0, 0);
    if (lower_or_upper(uplo) && *n > SMALL && *lda >= *n) {
        *info = 0;
        lauum_blocks<T>(up(uplo) == 'L', *n, a, *lda);
        return;
    }
    HOST("lauum_", uplo, n, a, lda, info, Length(1));
}

template <typename T>
void potri(Char uplo, Size n, T* a, Size lda, Int* info) {
    Report report(TYPE<T>, "potri", *n, 0, 0);
    if (lower_or_upper(uplo) && *n > SMALL && *lda >= *n) {
        *info = zero_on_diagonal<T>(*n, a, *lda);
        if (*info == 0) {
            trtri_blocks<T>(up(uplo) == 'L', false, *n, a, *lda);
            lauum_blocks<T>(up(uplo) == 'L', *n, a, *lda);
        }
        return;
    }
    HOST("potri_", uplo, n, a, lda, info, Length(1));
}

template <typename T>
void trtri(Char uplo, Char diag, Size n, T* a, Size lda, Int* info) {
    Report report(TYPE<T>, "trtri", *n, 0, 0);
    const bool unit = up(diag) == 'U';
    if (lower_or_upper(uplo) && (unit || up(diag) == 'N') && *n > SMALL && *lda >= *n) {
        *info = unit ? 0 : zero_on_diagonal<T>(*n, a, *lda);
        if (*info == 0) {
            trtri_blocks<T>(up(uplo) == 'L', unit, *n, a, *lda);
        }
        return;
    }
    HOST("trtri_", uplo, diag, n, a, lda, info, Length(1), Length(1));
}

template <typename T>
void trtrs(Char uplo, Char trans, Char diag, Size n, Size nrhs, const T* a, Size lda, T* b, Size ldb, Int* info) {
    Report report(TYPE<T>, "trtrs", *n, *nrhs, 0);
    const bool unit = up(diag) == 'U';
    const char t = up(trans);
    if (lower_or_upper(uplo) && (unit || up(diag) == 'N') && (t == 'N' || t == 'T' || t == 'C') && many(*n, *nrhs) &&
        *lda >= *n && *ldb >= *n) {
        *info = unit ? 0 : zero_on_diagonal<T>(*n, a, *lda);
        if (*info == 0) {
            solve<T>('L', up(uplo) == 'L', t, unit, *n, *nrhs, T(1), a, *lda, b, *ldb);
        }
        return;
    }
    HOST("trtrs_", uplo, trans, diag, n, nrhs, a, lda, b, ldb, info, Length(1), Length(1), Length(1));
}

template <typename T>
void getrf(Size m, Size n, T* a, Size lda, Int* ipiv, Int* info) {
    Report report(TYPE<T>, "getrf", *m, *n, 0);
    // Also without the card: OpenBLAS takes up to ten times as long now and then if there are more threads than cores.
    if (std::min(*m, *n) > COLUMNS && *lda >= *m) {
        *info = getrf_blocks<T>(*m, *n, a, *lda, ipiv);
        return;
    }
    HOST("getrf_", m, n, a, lda, ipiv, info);
}

template <typename T>
void getrs(Char trans, Size n, Size nrhs, const T* a, Size lda, const Int* ipiv, T* b, Size ldb, Int* info) {
    Report report(TYPE<T>, "getrs", *n, *nrhs, 0);
    const char t = up(trans);
    if ((t == 'N' || t == 'T' || t == 'C') && many(*n, *nrhs) && *lda >= *n && *ldb >= *n) {
        *info = 0;
        getrs_blocks<T>(t, *n, *nrhs, a, *lda, ipiv, b, *ldb);
        return;
    }
    HOST("getrs_", trans, n, nrhs, a, lda, ipiv, b, ldb, info, Length(1));
}

template <typename T>
void gesv(Size n, Size nrhs, T* a, Size lda, Int* ipiv, T* b, Size ldb, Int* info) {
    Report report(TYPE<T>, "gesv", *n, *nrhs, 0);
    if (*n > COLUMNS && *nrhs > 0 && *lda >= *n && *ldb >= *n) {
        *info = getrf_blocks<T>(*n, *n, a, *lda, ipiv);
        if (*info == 0) {
            getrs<T>("N", n, nrhs, a, lda, ipiv, b, ldb, info);
        }
        return;
    }
    HOST("gesv_", n, nrhs, a, lda, ipiv, b, ldb, info);
}

template <typename T>
void getri(Size n, T* a, Size lda, const Int* ipiv, T* work, Size lwork, Int* info) {
    Report report(TYPE<T>, "getri", *n, 0, 0);
    const Int size = *n, ld = *lda;
    if (size > SMALL && ld >= size && *lwork >= size) {
        if (const auto lower = room_for<T>(size, size)) {
            *info = zero_on_diagonal<T>(size, a, ld);
            if (*info) {
                return;
            }
            // inv(a) l = inv(u), and then the columns are exchanged.
            T* const l = lower.get();
            trtri_blocks<T>(false, false, size, a, ld);
            over_columns(size, [=](Int j) {
                std::copy(at(a, ld, j + 1, j), at(a, ld, size, j), at(l, size, j + 1, j));
                std::fill(at(a, ld, j + 1, j), at(a, ld, size, j), T(0));
            });
            solve<T>('R', true, 'N', true, size, size, T(1), l, size, a, ld);
            constexpr Int ROWS = 256;
            host::Work(size_t((size + ROWS - 1) / ROWS), [=](size_t block) {
                const Int first = Int(block) * ROWS, count = std::min(ROWS, size - first);
                for (Int j = size - 1; j >= 0; --j) {
                    if (const Int other = ipiv[j] - 1; other != j) {
                        std::swap_ranges(at(a, ld, first, j), at(a, ld, first, j) + count, at(a, ld, first, other));
                    }
                }
            }).wait();
            report_work<T>(work, size);
            return;
        }
    }
    HOST("getri_", n, a, lda, ipiv, work, lwork, info);
}

template <typename T>
void geqrf(Size m, Size n, T* a, Size lda, T* tau, T* work, Size lwork, Int* info) {
    Report report(TYPE<T>, "geqrf", *m, *n, 0);
    const Int k = std::min(*m, *n);
    if (k > SMALL && *lda >= *m && *lwork >= *n) {
        const auto t = room_for<T>(k, k), space = room_for<T>(k, std::max(*n - k, k));
        if (t && space) {
            *info = 0;
            geqrf_blocks<T>(*m, k, a, *lda, tau, t.get(), k, space.get(), *n > k);
            if (*n > k) {
                apply<T>(true, 'C', *m, *n - k, k, a, *lda, t.get(), k, at(a, *lda, 0, k), *lda, space.get());
            }
            report_work<T>(work, *n);
            return;
        }
    }
    HOST("geqrf_", m, n, a, lda, tau, work, lwork, info);
}

template <typename T>
void orgqr(Size m, Size n, Size k, T* a, Size lda, const T* tau, T* work, Size lwork, Int* info) {
    Report report(TYPE<T>, IS_COMPLEX<T> ? "ungqr" : "orgqr", *m, *n, *k);
    if (*k > SMALL && *n >= *k && *m >= *n && *lda >= *m && *lwork >= *n &&
        orgqr_blocks<T>(*m, *n, *k, a, *lda, tau)) {
        *info = 0;
        report_work<T>(work, *n);
        return;
    }
    HOST(ORGQR<T>, m, n, k, a, lda, tau, work, lwork, info);
}

template <typename T>
void ormqr(
    Char side, Char trans, Size m, Size n, Size k, const T* a, Size lda, const T* tau, T* c, Size ldc, T* work, Size lwork,
    Int* info) {
    Report report(TYPE<T>, IS_COMPLEX<T> ? "unmqr" : "ormqr", *m, *n, *k);
    const bool left = up(side) == 'L';
    const Int size = left ? *m : *n, other = left ? *n : *m;
    const char t = up(trans);
    if ((left || up(side) == 'R') && (t == 'N' || t == (IS_COMPLEX<T> ? 'C' : 'T')) && *k > SMALL && size >= *k && other > 0 &&
        *lda >= size && *ldc >= *m && *lwork >= other && other >= 32 &&
        ormqr_blocks<T>(left, t == 'N' ? 'N' : 'C', *m, *n, *k, a, *lda, tau, c, *ldc)) {
        *info = 0;
        report_work<T>(work, other);
        return;
    }
    HOST(ORMQR<T>, side, trans, m, n, k, a, lda, tau, c, ldc, work, lwork, info, Length(1), Length(1));
}

template <typename T>
void gels(Char trans, Size m, Size n, Size nrhs, T* a, Size lda, T* b, Size ldb, T* work, Size lwork, Int* info) {
    Report report(TYPE<T>, "gels", *m, *n, *nrhs);
    const char t = up(trans);
    const bool plain = t == 'N';
    // More equations than unknowns, or as many; those with fewer, which need the LQ factorization, are for the PC.
    if ((plain || t == (IS_COMPLEX<T> ? 'C' : 'T')) && *n > SMALL && *m >= *n && *nrhs > 0 && *lda >= *m && *ldb >= *m &&
        *lwork >= *n + std::max(*n, *nrhs) && all_of_normal_size<T>(*m, *n, a, *lda) &&
        all_of_normal_size<T>(plain ? *m : *n, *nrhs, b, *ldb)) {
        T* const tau = work;
        T* const space = work + *n;
        const Int left = *lwork - *n;
        Int failure;
        geqrf<T>(m, n, a, lda, tau, space, &left, &failure);
        *info = zero_on_diagonal<T>(*n, a, *lda);
        if (*info == 0) {
            const char turn = IS_COMPLEX<T> ? 'C' : 'T';
            if (plain) {
                ormqr<T>("L", &turn, m, nrhs, n, a, lda, tau, b, ldb, space, &left, &failure);
                solve<T>('L', false, 'N', false, *n, *nrhs, T(1), a, *lda, b, *ldb);
            } else {
                solve<T>('L', false, 'C', false, *n, *nrhs, T(1), a, *lda, b, *ldb);
                over_columns(*nrhs, [&](Int j) { std::fill(at(b, *ldb, *n, j), at(b, *ldb, *m, j), T(0)); });
                ormqr<T>("L", "N", m, nrhs, n, a, lda, tau, b, ldb, space, &left, &failure);
            }
        }
        report_work<T>(work, *n + std::max(*n, *nrhs));
        return;
    }
    HOST("gels_", trans, m, n, nrhs, a, lda, b, ldb, work, lwork, info, Length(1));
}

}  // namespace winblas

using winblas::Char;
using winblas::Int;
using winblas::Size;
using CFloat = std::complex<float>;
using CDouble = std::complex<double>;

// The names of these functions come first in a line of their own: build.py looks for them.
#define POTRF(name, T) \
    void name(Char uplo, Size n, T* a, Size lda, Int* info) { winblas::potrf<T>(uplo, n, a, lda, info); }
#define POTRS(name, T)                                                                                     \
    void name(Char uplo, Size n, Size nrhs, const T* a, Size lda, T* b, Size ldb, Int* info) {             \
        winblas::potrs<T>(uplo, n, nrhs, a, lda, b, ldb, info);                                            \
    }
#define POSV(name, T)                                                                                      \
    void name(Char uplo, Size n, Size nrhs, T* a, Size lda, T* b, Size ldb, Int* info) {                   \
        winblas::posv<T>(uplo, n, nrhs, a, lda, b, ldb, info);                                             \
    }
#define POTRI(name, T) \
    void name(Char uplo, Size n, T* a, Size lda, Int* info) { winblas::potri<T>(uplo, n, a, lda, info); }
#define LAUUM(name, T) \
    void name(Char uplo, Size n, T* a, Size lda, Int* info) { winblas::lauum<T>(uplo, n, a, lda, info); }
#define TRTRI(name, T) \
    void name(Char uplo, Char diag, Size n, T* a, Size lda, Int* info) { winblas::trtri<T>(uplo, diag, n, a, lda, info); }
#define TRTRS(name, T)                                                                                                    \
    void name(Char uplo, Char trans, Char diag, Size n, Size nrhs, const T* a, Size lda, T* b, Size ldb, Int* info) {     \
        winblas::trtrs<T>(uplo, trans, diag, n, nrhs, a, lda, b, ldb, info);                                              \
    }
#define GETRF(name, T) \
    void name(Size m, Size n, T* a, Size lda, Int* ipiv, Int* info) { winblas::getrf<T>(m, n, a, lda, ipiv, info); }
#define GETRS(name, T)                                                                                                    \
    void name(Char trans, Size n, Size nrhs, const T* a, Size lda, const Int* ipiv, T* b, Size ldb, Int* info) {          \
        winblas::getrs<T>(trans, n, nrhs, a, lda, ipiv, b, ldb, info);                                                    \
    }
#define GESV(name, T)                                                                                                     \
    void name(Size n, Size nrhs, T* a, Size lda, Int* ipiv, T* b, Size ldb, Int* info) {                                  \
        winblas::gesv<T>(n, nrhs, a, lda, ipiv, b, ldb, info);                                                            \
    }
#define GETRI(name, T)                                                                                                    \
    void name(Size n, T* a, Size lda, const Int* ipiv, T* work, Size lwork, Int* info) {                                  \
        winblas::getri<T>(n, a, lda, ipiv, work, lwork, info);                                                            \
    }
#define GEQRF(name, T)                                                                                                    \
    void name(Size m, Size n, T* a, Size lda, T* tau, T* work, Size lwork, Int* info) {                                   \
        winblas::geqrf<T>(m, n, a, lda, tau, work, lwork, info);                                                          \
    }
#define ORGQR(name, T)                                                                                                    \
    void name(Size m, Size n, Size k, T* a, Size lda, const T* tau, T* work, Size lwork, Int* info) {                     \
        winblas::orgqr<T>(m, n, k, a, lda, tau, work, lwork, info);                                                       \
    }
#define ORMQR(name, T)                                                                                                    \
    void name(Char side, Char trans, Size m, Size n, Size k, const T* a, Size lda, const T* tau, T* c, Size ldc, T* work, \
              Size lwork, Int* info) {                                                                                    \
        winblas::ormqr<T>(side, trans, m, n, k, a, lda, tau, c, ldc, work, lwork, info);                                  \
    }
#define GELS(name, T)                                                                                                     \
    void name(Char trans, Size m, Size n, Size nrhs, T* a, Size lda, T* b, Size ldb, T* work, Size lwork, Int* info) {    \
        winblas::gels<T>(trans, m, n, nrhs, a, lda, b, ldb, work, lwork, info);                                           \
    }

extern "C" {
POTRF(spotrf_, float)
POTRF(dpotrf_, double)
POTRF(cpotrf_, CFloat)
POTRF(zpotrf_, CDouble)
POTRS(spotrs_, float)
POTRS(dpotrs_, double)
POTRS(cpotrs_, CFloat)
POTRS(zpotrs_, CDouble)
POSV(sposv_, float)
POSV(dposv_, double)
POSV(cposv_, CFloat)
POSV(zposv_, CDouble)
POTRI(spotri_, float)
POTRI(dpotri_, double)
POTRI(cpotri_, CFloat)
POTRI(zpotri_, CDouble)
LAUUM(slauum_, float)
LAUUM(dlauum_, double)
LAUUM(clauum_, CFloat)
LAUUM(zlauum_, CDouble)
TRTRI(strtri_, float)
TRTRI(dtrtri_, double)
TRTRI(ctrtri_, CFloat)
TRTRI(ztrtri_, CDouble)
TRTRS(strtrs_, float)
TRTRS(dtrtrs_, double)
TRTRS(ctrtrs_, CFloat)
TRTRS(ztrtrs_, CDouble)
GETRF(sgetrf_, float)
GETRF(dgetrf_, double)
GETRF(cgetrf_, CFloat)
GETRF(zgetrf_, CDouble)
GETRS(sgetrs_, float)
GETRS(dgetrs_, double)
GETRS(cgetrs_, CFloat)
GETRS(zgetrs_, CDouble)
GESV(sgesv_, float)
GESV(dgesv_, double)
GESV(cgesv_, CFloat)
GESV(zgesv_, CDouble)
GETRI(sgetri_, float)
GETRI(dgetri_, double)
GETRI(cgetri_, CFloat)
GETRI(zgetri_, CDouble)
GEQRF(sgeqrf_, float)
GEQRF(dgeqrf_, double)
GEQRF(cgeqrf_, CFloat)
GEQRF(zgeqrf_, CDouble)
ORGQR(sorgqr_, float)
ORGQR(dorgqr_, double)
ORGQR(cungqr_, CFloat)
ORGQR(zungqr_, CDouble)
ORMQR(sormqr_, float)
ORMQR(dormqr_, double)
ORMQR(cunmqr_, CFloat)
ORMQR(zunmqr_, CDouble)
GELS(sgels_, float)
GELS(dgels_, double)
GELS(cgels_, CFloat)
GELS(zgels_, CDouble)
}
