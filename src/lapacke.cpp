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

// The rest of these functions returns `ELSEWHERE` if LAPACKE on the PC has to do it. Their workspaces are only as large as LAPACK
// asks for at least: the functions of this library have their own.
constexpr Int ELSEWHERE = -1000;
constexpr bool wants(char job) { return job != 'N' && job != 'n'; }

template <typename T>
Int eigen_of(bool divide, int layout, char jobz, char uplo, Int n, T* a, Int lda, RealOf<T>* w) {
    if (n <= SMALL) {
        return ELSEWHERE;
    }
    Turned<T> x(layout, n, n, a, lda, shape_of(uplo));
    const size_t size = n, square = divide && wants(jobz) ? size * size : 0;
    const Space<T> work((IS_COMPLEX<T> ? 1 : 2) * square + 64 * size);
    const Space<RealOf<T>> rwork(IS_COMPLEX<T> ? 2 * square + 5 * size + 1 : 1);
    const Space<Int> iwork(5 * size + 3);
    Int info = -1;
    if (work && rwork && iwork && x.good()) {
        if (divide) {
            syevd<T>(&jobz, &uplo, &n, x.data, &x.step, w, work.memory.get(), &work.n, rwork.memory.get(), &rwork.n, iwork.memory.get(),
                     &iwork.n, &info);
        } else {
            syev<T>(&jobz, &uplo, &n, x.data, &x.step, w, work.memory.get(), &work.n, rwork.memory.get(), &info);
        }
    }
    if (info < 0) {
        return ELSEWHERE;
    }
    x.finish();
    return info;
}

template <typename T>
Int some_eigen_of(int layout, char jobz, char range, char uplo, Int n, T* a, Int lda, RealOf<T> vl, RealOf<T> vu, Int il, Int iu,
                  RealOf<T> abstol, Int* m, RealOf<T>* w, T* z, Int ldz, Int* isuppz) {
    const Int columns = !wants(jobz) ? 0 : range == 'I' || range == 'i' ? iu - il + 1 : n;
    if (n <= SMALL || columns < 0 || columns > n || !(vl == vl && vu == vu && abstol == abstol)) {
        return ELSEWHERE;
    }
    Turned<T> x(layout, n, n, a, lda, shape_of(uplo));
    Turned<T> y(layout, n, columns, columns ? z : a, columns ? ldz : lda);
    const Space<T> work(size_t{64} * n);
    const Space<RealOf<T>> rwork(size_t{24} * n);
    const Space<Int> iwork(size_t{10} * n);
    Int info = -1;
    if (work && rwork && iwork && x.good() && y.data) {
        syevr<T>(&jobz, &range, &uplo, &n, x.data, &x.step, &vl, &vu, &il, &iu, &abstol, m, w, y.data, &y.step, isuppz, work.memory.get(),
                 &work.n, rwork.memory.get(), &rwork.n, iwork.memory.get(), &iwork.n, &info);
    }
    if (info < 0) {
        return ELSEWHERE;
    }
    x.finish();
    if (columns) {
        y.finish();
    }
    return info;
}

// gesdd if jobvt is 0, or else gesvd, which also writes to `superb` what is left if it fails
template <typename T>
Int singular_of(int layout, char job, char jobvt, Int m, Int n, T* a, Int lda, RealOf<T>* s, T* u, Int ldu, T* vt, Int ldvt,
                RealOf<T>* superb) {
    const Int small = std::min(m, n);
    if (small <= SMALL) {
        return ELSEWHERE;
    }
    const auto is = [](char c, char what) { return c == what || c == what + 32; };
    const bool divide = !jobvt;
    // How many columns of u and rows of v^H go to places of their own
    const auto count = [&](char c, Int all) { return is(c, 'A') ? all : is(c, 'S') ? small : 0; };
    Int columns = count(job, m), rows = count(divide ? job : jobvt, n);
    if (divide && is(job, 'O')) {
        columns = m >= n ? 0 : m;
        rows = m >= n ? n : 0;
    }
    Turned<T> x(layout, m, n, a, lda);
    Turned<T> left(layout, columns ? m : 0, columns, u, columns ? ldu : std::max(1, m));
    Turned<T> right(layout, rows, rows ? n : 0, vt, rows ? ldvt : std::max(1, n));
    if (!x.good() || (columns && !left.data) || (rows && !right.data)) {
        return ELSEWHERE;
    }
    const Int query = -1, one = 1;
    const Int step_u = columns ? left.step : one, step_vt = rows ? right.step : one;
    T best = 0;
    const size_t mx = std::max(m, n), mn = small;
    const size_t reals = !divide || is(job, 'N') ? 7 * mn : std::max(5 * mn * mn + 7 * mn, 2 * mx * mn + 2 * mn * mn + mn);
    const Space<RealOf<T>> rwork(IS_COMPLEX<T> ? reals : 1);
    const Space<Int> iwork(divide ? 8 * mn : 1);
    if (!rwork || !iwork) {
        return ELSEWHERE;
    }
    Int info = -1;
    const auto run = [&](T* work, const Int* size) {
        if (divide) {
            gesdd<T>(&job, &m, &n, x.data, &x.step, s, left.data, &step_u, right.data, &step_vt, work, size, rwork.memory.get(),
                     iwork.memory.get(), &info);
        } else {
            gesvd<T>(&job, &jobvt, &m, &n, x.data, &x.step, s, left.data, &step_u, right.data, &step_vt, work, size, rwork.memory.get(),
                     &info);
        }
    };
    run(&best, &query);
    if (info < 0) {
        return ELSEWHERE;
    }
    const Space<T> work(size_t(std::real(best)) + 1);
    if (!work) {
        return ELSEWHERE;
    }
    run(work.memory.get(), &work.n);
    if (info < 0) {
        return ELSEWHERE;
    }
    if (superb) {
        for (Int i = 0; i < small - 1; ++i) {
            if (info == 0) {
                superb[i] = 0;
            } else if constexpr (IS_COMPLEX<T>) {
                superb[i] = rwork.memory[i];
            } else {
                superb[i] = work.memory[i + 1];
            }
        }
    }
    x.finish();
    if (columns) {
        left.finish();
    }
    if (rows) {
        right.finish();
    }
    return info;
}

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

#define SYEV(name, T, divide)                                                                                       \
    Int name(int layout, char jobz, char uplo, Int n, T* a, Int lda, RealOf<T>* w) {                                \
        const Int info = eigen_of<T>(divide, layout, jobz, uplo, n, a, lda, w);                                     \
        if (info != ELSEWHERE) {                                                                                    \
            return info;                                                                                            \
        }                                                                                                           \
        ELSE(name, layout, jobz, uplo, n, a, lda, w)                                                                \
    }
#define SYEVR(name, T)                                                                                              \
    Int name(int layout, char jobz, char range, char uplo, Int n, T* a, Int lda, RealOf<T> vl, RealOf<T> vu,        \
             Int il, Int iu, RealOf<T> abstol, Int* m, RealOf<T>* w, T* z, Int ldz, Int* isuppz) {                  \
        const Int info = some_eigen_of<T>(layout, jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m,          \
                w, z, ldz, isuppz);                                                                                 \
        if (info != ELSEWHERE) {                                                                                    \
            return info;                                                                                            \
        }                                                                                                           \
        ELSE(name, layout, jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, z, ldz, isuppz)              \
    }
#define GESDD(name, T)                                                                                              \
    Int name(int layout, char jobz, Int m, Int n, T* a, Int lda, RealOf<T>* s, T* u, Int ldu, T* vt,                \
             Int ldvt) {                                                                                            \
        const Int info = singular_of<T>(layout, jobz, 0, m, n, a, lda, s, u, ldu, vt, ldvt, nullptr);               \
        if (info != ELSEWHERE) {                                                                                    \
            return info;                                                                                            \
        }                                                                                                           \
        ELSE(name, layout, jobz, m, n, a, lda, s, u, ldu, vt, ldvt)                                                 \
    }
#define GESVD(name, T)                                                                                              \
    Int name(int layout, char jobu, char jobvt, Int m, Int n, T* a, Int lda, RealOf<T>* s, T* u, Int ldu,           \
             T* vt, Int ldvt, RealOf<T>* superb) {                                                                  \
        const Int info = singular_of<T>(layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb);            \
        if (info != ELSEWHERE) {                                                                                    \
            return info;                                                                                            \
        }                                                                                                           \
        ELSE(name, layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb)                                  \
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
#define SYEV_WORK(name, T)                                                                                          \
    Int name(int layout, char jobz, char uplo, Int n, T* a, Int lda, RealOf<T>* w, T* work, Int lwork) {            \
        if (lwork != -1) {                                                                                          \
            const Int info = eigen_of<T>(false, layout, jobz, uplo, n, a, lda, w);                                  \
            if (info != ELSEWHERE) {                                                                                \
                return info;                                                                                        \
            }                                                                                                       \
        }                                                                                                           \
        ELSE(name, layout, jobz, uplo, n, a, lda, w, work, lwork)                                                   \
    }
#define HEEV_WORK(name, T)                                                                                          \
    Int name(int layout, char jobz, char uplo, Int n, T* a, Int lda, RealOf<T>* w, T* work, Int lwork,              \
             RealOf<T>* rwork) {                                                                                    \
        if (lwork != -1) {                                                                                          \
            const Int info = eigen_of<T>(false, layout, jobz, uplo, n, a, lda, w);                                  \
            if (info != ELSEWHERE) {                                                                                \
                return info;                                                                                        \
            }                                                                                                       \
        }                                                                                                           \
        ELSE(name, layout, jobz, uplo, n, a, lda, w, work, lwork, rwork)                                            \
    }
#define SYEVD_WORK(name, T)                                                                                         \
    Int name(int layout, char jobz, char uplo, Int n, T* a, Int lda, RealOf<T>* w, T* work, Int lwork,              \
             Int* iwork, Int liwork) {                                                                              \
        if (lwork != -1 && liwork != -1) {                                                                          \
            const Int info = eigen_of<T>(true, layout, jobz, uplo, n, a, lda, w);                                   \
            if (info != ELSEWHERE) {                                                                                \
                return info;                                                                                        \
            }                                                                                                       \
        }                                                                                                           \
        ELSE(name, layout, jobz, uplo, n, a, lda, w, work, lwork, iwork, liwork)                                    \
    }
#define HEEVD_WORK(name, T)                                                                                         \
    Int name(int layout, char jobz, char uplo, Int n, T* a, Int lda, RealOf<T>* w, T* work, Int lwork,              \
             RealOf<T>* rwork, Int lrwork, Int* iwork, Int liwork) {                                                \
        if (lwork != -1 && lrwork != -1 && liwork != -1) {                                                          \
            const Int info = eigen_of<T>(true, layout, jobz, uplo, n, a, lda, w);                                   \
            if (info != ELSEWHERE) {                                                                                \
                return info;                                                                                        \
            }                                                                                                       \
        }                                                                                                           \
        ELSE(name, layout, jobz, uplo, n, a, lda, w, work, lwork, rwork, lrwork, iwork, liwork)                     \
    }
#define SYEVR_WORK(name, T)                                                                                         \
    Int name(int layout, char jobz, char range, char uplo, Int n, T* a, Int lda, RealOf<T> vl, RealOf<T> vu,        \
             Int il, Int iu, RealOf<T> abstol, Int* m, RealOf<T>* w, T* z, Int ldz, Int* isuppz, T* work,           \
             Int lwork, Int* iwork, Int liwork) {                                                                   \
        if (lwork != -1 && liwork != -1) {                                                                          \
            const Int info = some_eigen_of<T>(layout, jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol,         \
                    m, w, z, ldz, isuppz);                                                                          \
            if (info != ELSEWHERE) {                                                                                \
                return info;                                                                                        \
            }                                                                                                       \
        }                                                                                                           \
        ELSE(name, layout, jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, z, ldz, isuppz, work,        \
                     lwork, iwork, liwork)                                                                          \
    }
#define HEEVR_WORK(name, T)                                                                                         \
    Int name(int layout, char jobz, char range, char uplo, Int n, T* a, Int lda, RealOf<T> vl, RealOf<T> vu,        \
             Int il, Int iu, RealOf<T> abstol, Int* m, RealOf<T>* w, T* z, Int ldz, Int* isuppz, T* work,           \
             Int lwork, RealOf<T>* rwork, Int lrwork, Int* iwork, Int liwork) {                                     \
        if (lwork != -1 && lrwork != -1 && liwork != -1) {                                                          \
            const Int info = some_eigen_of<T>(layout, jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol,         \
                    m, w, z, ldz, isuppz);                                                                          \
            if (info != ELSEWHERE) {                                                                                \
                return info;                                                                                        \
            }                                                                                                       \
        }                                                                                                           \
        ELSE(name, layout, jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, z, ldz, isuppz, work,        \
                     lwork, rwork, lrwork, iwork, liwork)                                                           \
    }
#define GESDD_WORK(name, T)                                                                                         \
    Int name(int layout, char jobz, Int m, Int n, T* a, Int lda, RealOf<T>* s, T* u, Int ldu, T* vt,                \
             Int ldvt, T* work, Int lwork, Int* iwork) {                                                            \
        if (lwork != -1) {                                                                                          \
            const Int info = singular_of<T>(layout, jobz, 0, m, n, a, lda, s, u, ldu, vt, ldvt, nullptr);           \
            if (info != ELSEWHERE) {                                                                                \
                return info;                                                                                        \
            }                                                                                                       \
        }                                                                                                           \
        ELSE(name, layout, jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, iwork)                             \
    }
#define GESDD_WORK_COMPLEX(name, T)                                                                                 \
    Int name(int layout, char jobz, Int m, Int n, T* a, Int lda, RealOf<T>* s, T* u, Int ldu, T* vt,                \
             Int ldvt, T* work, Int lwork, RealOf<T>* rwork, Int* iwork) {                                          \
        if (lwork != -1) {                                                                                          \
            const Int info = singular_of<T>(layout, jobz, 0, m, n, a, lda, s, u, ldu, vt, ldvt, nullptr);           \
            if (info != ELSEWHERE) {                                                                                \
                return info;                                                                                        \
            }                                                                                                       \
        }                                                                                                           \
        ELSE(name, layout, jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, rwork, iwork)                      \
    }
#define GESVD_WORK(name, T)                                                                                         \
    Int name(int layout, char jobu, char jobvt, Int m, Int n, T* a, Int lda, RealOf<T>* s, T* u, Int ldu,           \
             T* vt, Int ldvt, T* work, Int lwork) {                                                                 \
        if (lwork != -1) {                                                                                          \
            const Int info = singular_of<T>(layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, nullptr);       \
            if (info != ELSEWHERE) {                                                                                \
                return info;                                                                                        \
            }                                                                                                       \
        }                                                                                                           \
        ELSE(name, layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork)                             \
    }
#define GESVD_WORK_COMPLEX(name, T)                                                                                 \
    Int name(int layout, char jobu, char jobvt, Int m, Int n, T* a, Int lda, RealOf<T>* s, T* u, Int ldu,           \
             T* vt, Int ldvt, T* work, Int lwork, RealOf<T>* rwork) {                                               \
        if (lwork != -1) {                                                                                          \
            const Int info = singular_of<T>(layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, nullptr);       \
            if (info != ELSEWHERE) {                                                                                \
                return info;                                                                                        \
            }                                                                                                       \
        }                                                                                                           \
        ELSE(name, layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, rwork)                      \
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
SYEV(LAPACKE_ssyev, float, false)
SYEV(LAPACKE_dsyev, double, false)
SYEV(LAPACKE_cheev, CFloat, false)
SYEV(LAPACKE_zheev, CDouble, false)
SYEV(LAPACKE_ssyevd, float, true)
SYEV(LAPACKE_dsyevd, double, true)
SYEV(LAPACKE_cheevd, CFloat, true)
SYEV(LAPACKE_zheevd, CDouble, true)
SYEVR(LAPACKE_ssyevr, float)
SYEVR(LAPACKE_dsyevr, double)
SYEVR(LAPACKE_cheevr, CFloat)
SYEVR(LAPACKE_zheevr, CDouble)
GESDD(LAPACKE_sgesdd, float)
GESDD(LAPACKE_dgesdd, double)
GESDD(LAPACKE_cgesdd, CFloat)
GESDD(LAPACKE_zgesdd, CDouble)
GESVD(LAPACKE_sgesvd, float)
GESVD(LAPACKE_dgesvd, double)
GESVD(LAPACKE_cgesvd, CFloat)
GESVD(LAPACKE_zgesvd, CDouble)
SYEV_WORK(LAPACKE_ssyev_work, float)
SYEV_WORK(LAPACKE_dsyev_work, double)
HEEV_WORK(LAPACKE_cheev_work, CFloat)
HEEV_WORK(LAPACKE_zheev_work, CDouble)
SYEVD_WORK(LAPACKE_ssyevd_work, float)
SYEVD_WORK(LAPACKE_dsyevd_work, double)
HEEVD_WORK(LAPACKE_cheevd_work, CFloat)
HEEVD_WORK(LAPACKE_zheevd_work, CDouble)
SYEVR_WORK(LAPACKE_ssyevr_work, float)
SYEVR_WORK(LAPACKE_dsyevr_work, double)
HEEVR_WORK(LAPACKE_cheevr_work, CFloat)
HEEVR_WORK(LAPACKE_zheevr_work, CDouble)
GESDD_WORK(LAPACKE_sgesdd_work, float)
GESDD_WORK(LAPACKE_dgesdd_work, double)
GESDD_WORK_COMPLEX(LAPACKE_cgesdd_work, CFloat)
GESDD_WORK_COMPLEX(LAPACKE_zgesdd_work, CDouble)
GESVD_WORK(LAPACKE_sgesvd_work, float)
GESVD_WORK(LAPACKE_dgesvd_work, double)
GESVD_WORK_COMPLEX(LAPACKE_cgesvd_work, CFloat)
GESVD_WORK_COMPLEX(LAPACKE_zgesvd_work, CDouble)
}
