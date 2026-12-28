// SPDX-License-Identifier: Apache-2.0
// LAPACK for C programs. A matrix stored by rows is turned before and after that, as in LAPACKE itself. What is small or wrong
// in some way goes to LAPACKE on the PC, with all of its checks and codes for errors.
#include "host.h"
#include "lapack.h"

#include <atomic>
#include <cmath>

namespace winblas {
namespace {

enum { ROWS = 101, COLUMNS = 102 };
constexpr Int SMALL = 256;  // as in lapack.cpp

template <typename Each>
void over_blocks(size_t n, size_t size, Each each) {
    host::Work((n + size - 1) / size, [=](size_t i) { each(i * size, std::min(n, (i + 1) * size)); }).wait();
}

// to(j, i) = from(i, j), for m by n numbers stored by columns
template <typename T>
void turn(size_t m, size_t n, const T* from, size_t step, T* to, size_t to_step) {
    constexpr size_t SIDE = 32;
    over_blocks(n, SIDE, [=](size_t begin, size_t end) {
        for (size_t top = 0; top < m; top += SIDE) {
            for (size_t j = begin; j < end; ++j) {
                for (size_t i = top; i < std::min(m, top + SIDE); ++i) {
                    to[j + i * to_step] = from[i + j * step];
                }
            }
        }
    });
}

enum class Shape { FULL, LOWER, UPPER };
Shape shape_of(char uplo) { return uplo == 'L' || uplo == 'l' ? Shape::LOWER : Shape::UPPER; }

// An m by n matrix as an argument, stored by columns for as long as this lives
template <typename T>
class Turned {
public:
    Turned(int layout, Int m, Int n, T* x, Int ld, Shape shape = Shape::FULL, bool result = true)
        : rows_(layout == ROWS), result_(result), m_(m), n_(n), ld_(ld), x_(x), shape_(shape), step(rows_ ? std::max(1, m) : ld) {
        fine_ = (layout == ROWS || layout == COLUMNS) && m >= 0 && n >= 0 && ld >= std::max(1, rows_ ? n : m);
        if (fine_ && rows_) {
            memory_ = room_for<Number>(step, n);
            fine_ = bool(memory_);
            if (fine_) {
                turn<Number>(n, m, x, ld, memory_.get(), step);
            }
        }
        data = rows_ ? memory_.get() : x;
    }
    // Writes the result back. Not in the destructor: the library on the PC may have to do it all from the start.
    void finish() {
        if constexpr (!std::is_const_v<T>) {
            if (rows_ && result_) {
                turn<T>(m_, n_, data, step, x_, ld_);
            }
        }
    }
    // If it can be used, and has no NaN where that counts
    bool good() const {
        if (!fine_) {
            return false;
        }
        std::atomic<bool> nan = false;
        const T* const x = data;
        const Int m = m_, step_ = step;
        const Shape shape = shape_;
        over_blocks(n_, 16, [=, &nan](size_t begin, size_t end) {
            for (size_t j = begin; j < end; ++j) {
                const size_t first = shape == Shape::LOWER ? j : 0, last = shape == Shape::UPPER ? std::min<size_t>(j + 1, m) : m;
                bool found = false;
                for (size_t i = first; i < last; ++i) {
                    const auto y = x[i + j * step_];
                    found |= y != y;
                }
                if (found) nan = true;
            }
        });
        return !nan;
    }

private:
    using Number = std::remove_const_t<T>;
    bool rows_, result_, fine_;
    Int m_, n_, ld_;
    T* x_;
    Shape shape_;
    Room<Number> memory_;

public:
    const Int step;
    T* data;
};

// Memory for the work of LAPACK, which the functions with _work get from their callers
template <typename T>
struct Space {
    explicit Space(size_t size) : n(Int(std::min<size_t>(size, INT32_MAX))), memory(room_for<T>(n)) {}
    Int n;
    Room<T> memory;
    explicit operator bool() const { return bool(memory); }
};

}  // namespace
}  // namespace winblas

using namespace winblas;
using CFloat = std::complex<float>;
using CDouble = std::complex<double>;

// The function of LAPACKE on the PC
#define ELSE(name, ...)                                     \
    static auto* const host = on_host<decltype(name)>(#name); \
    return host(__VA_ARGS__);

// The names of these functions come first in a line of their own: build.py looks for them.
#define POTRF(name, T, function)                                       \
    Int name(int layout, char uplo, Int n, T* a, Int lda) {            \
        if (n > SMALL) {                                               \
            Turned<T> x(layout, n, n, a, lda, shape_of(uplo));         \
            if (Int info; x.good()) {                                  \
                function<T>(&uplo, &n, x.data, &x.step, &info);        \
                if (info >= 0) {                                       \
                    x.finish();                                        \
                    return info;                                       \
                }                                                      \
            }                                                          \
        }                                                              \
        ELSE(name, layout, uplo, n, a, lda)                            \
    }
#define POTRS(name, T)                                                                             \
    Int name(int layout, char uplo, Int n, Int nrhs, const T* a, Int lda, T* b, Int ldb) {         \
        if (n > SMALL) {                                                                           \
            Turned<const T> x(layout, n, n, a, lda, shape_of(uplo));                               \
            Turned<T> y(layout, n, nrhs, b, ldb);                                                  \
            if (Int info; x.good() && y.good()) {                                                  \
                potrs<T>(&uplo, &n, &nrhs, x.data, &x.step, y.data, &y.step, &info);               \
                if (info >= 0) {                                                                   \
                    y.finish();                                                                    \
                    return info;                                                                   \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        ELSE(name, layout, uplo, n, nrhs, a, lda, b, ldb)                                          \
    }
#define POSV(name, T)                                                                              \
    Int name(int layout, char uplo, Int n, Int nrhs, T* a, Int lda, T* b, Int ldb) {               \
        if (n > SMALL) {                                                                           \
            Turned<T> x(layout, n, n, a, lda, shape_of(uplo)), y(layout, n, nrhs, b, ldb);         \
            if (Int info; x.good() && y.good()) {                                                  \
                posv<T>(&uplo, &n, &nrhs, x.data, &x.step, y.data, &y.step, &info);                \
                if (info >= 0) {                                                                   \
                    x.finish();                                                                    \
                    y.finish();                                                                    \
                    return info;                                                                   \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        ELSE(name, layout, uplo, n, nrhs, a, lda, b, ldb)                                          \
    }
#define TRTRI(name, T)                                                                             \
    Int name(int layout, char uplo, char diag, Int n, T* a, Int lda) {                             \
        if (n > SMALL) {                                                                           \
            Turned<T> x(layout, n, n, a, lda, shape_of(uplo));                                     \
            if (Int info; x.good()) {                                                              \
                trtri<T>(&uplo, &diag, &n, x.data, &x.step, &info);                                \
                if (info >= 0) {                                                                   \
                    x.finish();                                                                    \
                    return info;                                                                   \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        ELSE(name, layout, uplo, diag, n, a, lda)                                                  \
    }
#define TRTRS(name, T)                                                                                               \
    Int name(int layout, char uplo, char trans, char diag, Int n, Int nrhs, const T* a, Int lda, T* b, Int ldb) {    \
        if (n > SMALL) {                                                                                             \
            Turned<const T> x(layout, n, n, a, lda, shape_of(uplo));                                                 \
            Turned<T> y(layout, n, nrhs, b, ldb);                                                                    \
            if (Int info; x.good() && y.good()) {                                                                    \
                trtrs<T>(&uplo, &trans, &diag, &n, &nrhs, x.data, &x.step, y.data, &y.step, &info);                  \
                if (info >= 0) {                                                                                     \
                    y.finish();                                                                                      \
                    return info;                                                                                     \
                }                                                                                                    \
            }                                                                                                        \
        }                                                                                                            \
        ELSE(name, layout, uplo, trans, diag, n, nrhs, a, lda, b, ldb)                                               \
    }
#define GETRF(name, T)                                                                             \
    Int name(int layout, Int m, Int n, T* a, Int lda, Int* ipiv) {                                 \
        if (std::min(m, n) > SMALL) {                                                              \
            Turned<T> x(layout, m, n, a, lda);                                                     \
            if (Int info; x.good()) {                                                              \
                getrf<T>(&m, &n, x.data, &x.step, ipiv, &info);                                    \
                if (info >= 0) {                                                                   \
                    x.finish();                                                                    \
                    return info;                                                                   \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        ELSE(name, layout, m, n, a, lda, ipiv)                                                     \
    }
#define GETRS(name, T)                                                                                       \
    Int name(int layout, char trans, Int n, Int nrhs, const T* a, Int lda, const Int* ipiv, T* b, Int ldb) { \
        if (n > SMALL) {                                                                                     \
            Turned<const T> x(layout, n, n, a, lda);                                                         \
            Turned<T> y(layout, n, nrhs, b, ldb);                                                            \
            if (Int info; x.good() && y.good()) {                                                            \
                getrs<T>(&trans, &n, &nrhs, x.data, &x.step, ipiv, y.data, &y.step, &info);                  \
                if (info >= 0) {                                                                             \
                    y.finish();                                                                              \
                    return info;                                                                             \
                }                                                                                            \
            }                                                                                                \
        }                                                                                                    \
        ELSE(name, layout, trans, n, nrhs, a, lda, ipiv, b, ldb)                                             \
    }
#define GESV(name, T)                                                                              \
    Int name(int layout, Int n, Int nrhs, T* a, Int lda, Int* ipiv, T* b, Int ldb) {               \
        if (n > SMALL) {                                                                           \
            Turned<T> x(layout, n, n, a, lda), y(layout, n, nrhs, b, ldb);                         \
            if (Int info; x.good() && y.good()) {                                                  \
                gesv<T>(&n, &nrhs, x.data, &x.step, ipiv, y.data, &y.step, &info);                 \
                if (info >= 0) {                                                                   \
                    x.finish();                                                                    \
                    y.finish();                                                                    \
                    return info;                                                                   \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        ELSE(name, layout, n, nrhs, a, lda, ipiv, b, ldb)                                          \
    }
#define GETRI(name, T)                                                                             \
    Int name(int layout, Int n, T* a, Int lda, const Int* ipiv) {                                  \
        if (n > SMALL) {                                                                           \
            Turned<T> x(layout, n, n, a, lda);                                                     \
            const Space<T> work(size_t{64} * n);                                                   \
            if (Int info; work && x.good()) {                                                      \
                getri<T>(&n, x.data, &x.step, ipiv, work.memory.get(), &work.n, &info);            \
                if (info >= 0) {                                                                   \
                    x.finish();                                                                    \
                    return info;                                                                   \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        ELSE(name, layout, n, a, lda, ipiv)                                                        \
    }
#define GEQRF(name, T)                                                                             \
    Int name(int layout, Int m, Int n, T* a, Int lda, T* tau) {                                    \
        if (std::min(m, n) > SMALL) {                                                              \
            Turned<T> x(layout, m, n, a, lda);                                                     \
            const Space<T> work(size_t{64} * n);                                                   \
            if (Int info; work && x.good()) {                                                      \
                geqrf<T>(&m, &n, x.data, &x.step, tau, work.memory.get(), &work.n, &info);         \
                if (info >= 0) {                                                                   \
                    x.finish();                                                                    \
                    return info;                                                                   \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        ELSE(name, layout, m, n, a, lda, tau)                                                      \
    }
#define ORGQR(name, T)                                                                             \
    Int name(int layout, Int m, Int n, Int k, T* a, Int lda, const T* tau) {                       \
        if (k > SMALL && n >= k && m >= n) {                                                       \
            Turned<T> x(layout, m, n, a, lda);                                                     \
            const Space<T> work(size_t{64} * n);                                                   \
            if (Int info; work && x.good() && Turned<const T>(COLUMNS, k, 1, tau, k).good()) {     \
                orgqr<T>(&m, &n, &k, x.data, &x.step, tau, work.memory.get(), &work.n, &info);     \
                if (info >= 0) {                                                                   \
                    x.finish();                                                                    \
                    return info;                                                                   \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        ELSE(name, layout, m, n, k, a, lda, tau)                                                   \
    }
#define ORMQR(name, T)                                                                                             \
    Int name(int layout, char side, char trans, Int m, Int n, Int k, const T* a, Int lda, const T* tau, T* c,      \
             Int ldc) {                                                                                            \
        const Int size = side == 'L' || side == 'l' ? m : n, other = m + n - size;                                 \
        if (k > SMALL && size >= k && other > 0) {                                                                 \
            Turned<const T> x(layout, size, k, a, lda);                                                            \
            Turned<T> y(layout, m, n, c, ldc);                                                                     \
            const Space<T> work(size_t{64} * other);                                                               \
            if (Int info; work && x.good() && y.good() && Turned<const T>(COLUMNS, k, 1, tau, k).good()) {         \
                ormqr<T>(&side, &trans, &m, &n, &k, x.data, &x.step, tau, y.data, &y.step, work.memory.get(),      \
                         &work.n, &info);                                                                          \
                if (info >= 0) {                                                                                   \
                    y.finish();                                                                                    \
                    return info;                                                                                   \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        ELSE(name, layout, side, trans, m, n, k, a, lda, tau, c, ldc)                                              \
    }
#define GELS(name, T)                                                                                              \
    Int name(int layout, char trans, Int m, Int n, Int nrhs, T* a, Int lda, T* b, Int ldb) {                       \
        if (n > SMALL && m >= n) {                                                                                 \
            Turned<T> x(layout, m, n, a, lda), y(layout, m, nrhs, b, ldb);                                         \
            const Space<T> work(size_t{64} * (size_t(n) + std::max(n, nrhs)));                                     \
            /* Of b only the first n rows are given if the system is a transposed one. */                         \
            const Int given = trans == 'N' || trans == 'n' ? m : n;                                                \
            if (Int info; work && x.good() && y.data && Turned<const T>(COLUMNS, given, nrhs, y.data, y.step).good()) { \
                gels<T>(&trans, &m, &n, &nrhs, x.data, &x.step, y.data, &y.step, work.memory.get(), &work.n, &info); \
                if (info >= 0) {                                                                                   \
                    x.finish();                                                                                    \
                    y.finish();                                                                                    \
                    return info;                                                                                   \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        ELSE(name, layout, trans, m, n, nrhs, a, lda, b, ldb)                                                      \
    }

// The same with memory from the caller, who may also ask how much that has to be. These don't look for NaN: the PC takes
// matrices with some.
#define GETRI_WORK(name, function, T)                                                                                  \
    Int name(int layout, Int n, T* a, Int lda, const Int* ipiv,                                                        \
             T* work, Int lwork) {                                                                                     \
        if (lwork != -1) {                                                                                             \
            const Int info = function(layout, n, a, lda, ipiv);                                                        \
            if (info >= 0) {                                                                                           \
                return info;                                                                                           \
            }                                                                                                          \
        }                                                                                                              \
        ELSE(name, layout, n, a, lda, ipiv, work, lwork)                                                               \
    }
#define GEQRF_WORK(name, function, T)                                                                                  \
    Int name(int layout, Int m, Int n, T* a, Int lda, T* tau,                                                          \
             T* work, Int lwork) {                                                                                     \
        if (lwork != -1) {                                                                                             \
            const Int info = function(layout, m, n, a, lda, tau);                                                      \
            if (info >= 0) {                                                                                           \
                return info;                                                                                           \
            }                                                                                                          \
        }                                                                                                              \
        ELSE(name, layout, m, n, a, lda, tau, work, lwork)                                                             \
    }
#define ORGQR_WORK(name, function, T)                                                                                  \
    Int name(int layout, Int m, Int n, Int k, T* a, Int lda, const T* tau,                                             \
             T* work, Int lwork) {                                                                                     \
        if (lwork != -1) {                                                                                             \
            const Int info = function(layout, m, n, k, a, lda, tau);                                                   \
            if (info >= 0) {                                                                                           \
                return info;                                                                                           \
            }                                                                                                          \
        }                                                                                                              \
        ELSE(name, layout, m, n, k, a, lda, tau, work, lwork)                                                          \
    }
#define ORMQR_WORK(name, function, T)                                                                                  \
    Int name(int layout, char side, char trans, Int m, Int n, Int k, const T* a, Int lda, const T* tau, T* c, Int ldc, \
             T* work, Int lwork) {                                                                                     \
        if (lwork != -1) {                                                                                             \
            const Int info = function(layout, side, trans, m, n, k, a, lda, tau, c, ldc);                              \
            if (info >= 0) {                                                                                           \
                return info;                                                                                           \
            }                                                                                                          \
        }                                                                                                              \
        ELSE(name, layout, side, trans, m, n, k, a, lda, tau, c, ldc, work, lwork)                                     \
    }
#define GELS_WORK(name, function, T)                                                                                   \
    Int name(int layout, char trans, Int m, Int n, Int nrhs, T* a, Int lda, T* b, Int ldb,                             \
             T* work, Int lwork) {                                                                                     \
        if (lwork != -1) {                                                                                             \
            const Int info = function(layout, trans, m, n, nrhs, a, lda, b, ldb);                                      \
            if (info >= 0) {                                                                                           \
                return info;                                                                                           \
            }                                                                                                          \
        }                                                                                                              \
        ELSE(name, layout, trans, m, n, nrhs, a, lda, b, ldb, work, lwork)                                             \
    }

extern "C" {
POTRF(LAPACKE_spotrf, float, potrf)
POTRF(LAPACKE_dpotrf, double, potrf)
POTRF(LAPACKE_cpotrf, CFloat, potrf)
POTRF(LAPACKE_zpotrf, CDouble, potrf)
POTRF(LAPACKE_spotri, float, potri)
POTRF(LAPACKE_dpotri, double, potri)
POTRF(LAPACKE_cpotri, CFloat, potri)
POTRF(LAPACKE_zpotri, CDouble, potri)
POTRF(LAPACKE_slauum, float, lauum)
POTRF(LAPACKE_dlauum, double, lauum)
POTRF(LAPACKE_clauum, CFloat, lauum)
POTRF(LAPACKE_zlauum, CDouble, lauum)
POTRS(LAPACKE_spotrs, float)
POTRS(LAPACKE_dpotrs, double)
POTRS(LAPACKE_cpotrs, CFloat)
POTRS(LAPACKE_zpotrs, CDouble)
POSV(LAPACKE_sposv, float)
POSV(LAPACKE_dposv, double)
POSV(LAPACKE_cposv, CFloat)
POSV(LAPACKE_zposv, CDouble)
TRTRI(LAPACKE_strtri, float)
TRTRI(LAPACKE_dtrtri, double)
TRTRI(LAPACKE_ctrtri, CFloat)
TRTRI(LAPACKE_ztrtri, CDouble)
TRTRS(LAPACKE_strtrs, float)
TRTRS(LAPACKE_dtrtrs, double)
TRTRS(LAPACKE_ctrtrs, CFloat)
TRTRS(LAPACKE_ztrtrs, CDouble)
GETRF(LAPACKE_sgetrf, float)
GETRF(LAPACKE_dgetrf, double)
GETRF(LAPACKE_cgetrf, CFloat)
GETRF(LAPACKE_zgetrf, CDouble)
GETRS(LAPACKE_sgetrs, float)
GETRS(LAPACKE_dgetrs, double)
GETRS(LAPACKE_cgetrs, CFloat)
GETRS(LAPACKE_zgetrs, CDouble)
GESV(LAPACKE_sgesv, float)
GESV(LAPACKE_dgesv, double)
GESV(LAPACKE_cgesv, CFloat)
GESV(LAPACKE_zgesv, CDouble)
GETRI(LAPACKE_sgetri, float)
GETRI(LAPACKE_dgetri, double)
GETRI(LAPACKE_cgetri, CFloat)
GETRI(LAPACKE_zgetri, CDouble)
GEQRF(LAPACKE_sgeqrf, float)
GEQRF(LAPACKE_dgeqrf, double)
GEQRF(LAPACKE_cgeqrf, CFloat)
GEQRF(LAPACKE_zgeqrf, CDouble)
ORGQR(LAPACKE_sorgqr, float)
ORGQR(LAPACKE_dorgqr, double)
ORGQR(LAPACKE_cungqr, CFloat)
ORGQR(LAPACKE_zungqr, CDouble)
ORMQR(LAPACKE_sormqr, float)
ORMQR(LAPACKE_dormqr, double)
ORMQR(LAPACKE_cunmqr, CFloat)
ORMQR(LAPACKE_zunmqr, CDouble)
GELS(LAPACKE_sgels, float)
GELS(LAPACKE_dgels, double)
GELS(LAPACKE_cgels, CFloat)
GELS(LAPACKE_zgels, CDouble)
POTRF(LAPACKE_spotrf_work, float, potrf)
POTRF(LAPACKE_dpotrf_work, double, potrf)
POTRF(LAPACKE_cpotrf_work, CFloat, potrf)
POTRF(LAPACKE_zpotrf_work, CDouble, potrf)
POTRF(LAPACKE_spotri_work, float, potri)
POTRF(LAPACKE_dpotri_work, double, potri)
POTRF(LAPACKE_cpotri_work, CFloat, potri)
POTRF(LAPACKE_zpotri_work, CDouble, potri)
POTRF(LAPACKE_slauum_work, float, lauum)
POTRF(LAPACKE_dlauum_work, double, lauum)
POTRF(LAPACKE_clauum_work, CFloat, lauum)
POTRF(LAPACKE_zlauum_work, CDouble, lauum)
POTRS(LAPACKE_spotrs_work, float)
POTRS(LAPACKE_dpotrs_work, double)
POTRS(LAPACKE_cpotrs_work, CFloat)
POTRS(LAPACKE_zpotrs_work, CDouble)
POSV(LAPACKE_sposv_work, float)
POSV(LAPACKE_dposv_work, double)
POSV(LAPACKE_cposv_work, CFloat)
POSV(LAPACKE_zposv_work, CDouble)
TRTRI(LAPACKE_strtri_work, float)
TRTRI(LAPACKE_dtrtri_work, double)
TRTRI(LAPACKE_ctrtri_work, CFloat)
TRTRI(LAPACKE_ztrtri_work, CDouble)
TRTRS(LAPACKE_strtrs_work, float)
TRTRS(LAPACKE_dtrtrs_work, double)
TRTRS(LAPACKE_ctrtrs_work, CFloat)
TRTRS(LAPACKE_ztrtrs_work, CDouble)
GETRF(LAPACKE_sgetrf_work, float)
GETRF(LAPACKE_dgetrf_work, double)
GETRF(LAPACKE_cgetrf_work, CFloat)
GETRF(LAPACKE_zgetrf_work, CDouble)
GETRS(LAPACKE_sgetrs_work, float)
GETRS(LAPACKE_dgetrs_work, double)
GETRS(LAPACKE_cgetrs_work, CFloat)
GETRS(LAPACKE_zgetrs_work, CDouble)
GESV(LAPACKE_sgesv_work, float)
GESV(LAPACKE_dgesv_work, double)
GESV(LAPACKE_cgesv_work, CFloat)
GESV(LAPACKE_zgesv_work, CDouble)
GETRI_WORK(LAPACKE_sgetri_work, LAPACKE_sgetri, float)
GETRI_WORK(LAPACKE_dgetri_work, LAPACKE_dgetri, double)
GETRI_WORK(LAPACKE_cgetri_work, LAPACKE_cgetri, CFloat)
GETRI_WORK(LAPACKE_zgetri_work, LAPACKE_zgetri, CDouble)
GEQRF_WORK(LAPACKE_sgeqrf_work, LAPACKE_sgeqrf, float)
GEQRF_WORK(LAPACKE_dgeqrf_work, LAPACKE_dgeqrf, double)
GEQRF_WORK(LAPACKE_cgeqrf_work, LAPACKE_cgeqrf, CFloat)
GEQRF_WORK(LAPACKE_zgeqrf_work, LAPACKE_zgeqrf, CDouble)
ORGQR_WORK(LAPACKE_sorgqr_work, LAPACKE_sorgqr, float)
ORGQR_WORK(LAPACKE_dorgqr_work, LAPACKE_dorgqr, double)
ORGQR_WORK(LAPACKE_cungqr_work, LAPACKE_cungqr, CFloat)
ORGQR_WORK(LAPACKE_zungqr_work, LAPACKE_zungqr, CDouble)
ORMQR_WORK(LAPACKE_sormqr_work, LAPACKE_sormqr, float)
ORMQR_WORK(LAPACKE_dormqr_work, LAPACKE_dormqr, double)
ORMQR_WORK(LAPACKE_cunmqr_work, LAPACKE_cunmqr, CFloat)
ORMQR_WORK(LAPACKE_zunmqr_work, LAPACKE_zunmqr, CDouble)
GELS_WORK(LAPACKE_sgels_work, LAPACKE_sgels, float)
GELS_WORK(LAPACKE_dgels_work, LAPACKE_dgels, double)
GELS_WORK(LAPACKE_cgels_work, LAPACKE_cgels, CFloat)
GELS_WORK(LAPACKE_zgels_work, LAPACKE_zgels, CDouble)
}
