// SPDX-License-Identifier: Apache-2.0
// Parts that the functions of LAPACK share: calls of BLAS and of the PC's LAPACK with values, and reflections in blocks
#pragma once

#include <cctype>
#include <cmath>
#include <limits>
#include <mutex>
#include <string>
#include <utility>

#include "host.h"
#include "lapack.h"

namespace winblas {

using Length = size_t;  // of a character argument: Fortran passes it behind all others

// Calls a function of the library on the PC, such as "potrf_", for numbers of type T
#define HOST(name, ...)                                                                       \
    do {                                                                                      \
        static void* const function = host_function((TYPE<T> + std::string(name)).c_str()); \
        call(function, __VA_ARGS__);                                                          \
    } while (0)
// The same for real numbers of the precision of T
#define HOST_REAL(name, ...)                                                                          \
    do {                                                                                              \
        static void* const function = host_function((TYPE<RealOf<T>> + std::string(name)).c_str()); \
        call(function, __VA_ARGS__);                                                                  \
    } while (0)
template <typename... Arguments>
void call(void* function, Arguments... arguments) {
    reinterpret_cast<void (*)(Arguments...)>(function)(arguments...);
}
template <typename T>
constexpr const char* ORGQR = IS_COMPLEX<T> ? "ungqr_" : "orgqr_";
template <typename T>
constexpr const char* ORMQR = IS_COMPLEX<T> ? "unmqr_" : "ormqr_";

inline char up(Char c) { return char(std::toupper(static_cast<unsigned char>(*c))); }
inline bool lower_or_upper(Char c) { return up(c) == 'L' || up(c) == 'U'; }

// Matrices up to this size go to LAPACK on the PC. The functions here are faster for larger ones even if the card is not worth
// it for any of their products: LAPACK has more of its work outside of products.
constexpr Int SMALL = 256;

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

// For the smallest blocks: LAPACK on the PC is faster with one thread for them than with all.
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

// Reflections as I - v t v^H with an upper triangle t. v is an m by k matrix with ones on the diagonal and zeros above it:
// geqrf leaves the rest of it below the diagonal of the matrix. The products leave out its first k rows, which are a triangle.
// So there are no zeros in them, and next to the ones there all other numbers would look small.

constexpr Int NARROW = 32;  // the smallest blocks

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

}  // namespace winblas
