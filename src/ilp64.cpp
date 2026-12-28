// SPDX-License-Identifier: Apache-2.0
// The functions of Fortran that use the card once more, for programs whose whole numbers have 64 bits (ILP64): dgemm_64_ next to
// dgemm_, as OpenBLAS and MKL name them. Julia is such a program, and NumPy, which takes products from cblas_dgemm64_ and so on. With isamax_64_, sdot_64_, cdotc_64_ and zdotc_64_ it finds
// out what kind of library this is. All other functions such a program has to take from a library of its own.
#include <algorithm>
#include <limits>
#include <vector>

#include "lapack.h"

namespace winblas {
namespace {

using Big = int64_t;

// A size as the functions here take it. One that is too large becomes negative, and is reported as wrong.
struct In {
    Int x;
    In(const Big* big) : x(*big > std::numeric_limits<Int>::max() || *big < std::numeric_limits<Int>::min() ? -1 : Int(*big)) {}
    operator const Int*() const { return &x; }
};

// The length of a workspace: more than fits is not needed.
struct Workspace : In {
    explicit Workspace(const Big* big) : In(big) { x = Int(std::min<Big>(*big, std::numeric_limits<Int>::max())); }
};

// Whole numbers that a function writes: they go to where they belong at the end of the call.
class Out {
public:
    Out(Big* to, Big count) : to_(to), numbers_(size_t(std::max<Big>(count, 0))) {}
    ~Out() { std::copy(numbers_.begin(), numbers_.end(), to_); }
    operator Int*() { return numbers_.data(); }

private:
    Big* to_;
    std::vector<Int> numbers_;
};

struct Info : Out {
    explicit Info(Big* to) : Out(to, 1) {}
};

// The rows that a factorization has exchanged
std::vector<Int> pivots(const Big* from, Big count) {
    return {from, from + std::max<Big>(count, 0)};
}

}  // namespace
}  // namespace winblas

using namespace winblas;
using Long = const Big*;
using Any = const void*;

// Those of cblas.cpp
extern "C" void cblas_sgemm(int, int, int, Int, Int, Int, float, const float*, Int, const float*, Int, float, float*, Int);
extern "C" void cblas_dgemm(int, int, int, Int, Int, Int, double, const double*, Int, const double*, Int, double, double*, Int);
extern "C" void cblas_cgemm(int, int, int, Int, Int, Int, Any, Any, Int, Any, Int, Any, void*, Int);
extern "C" void cblas_zgemm(int, int, int, Int, Int, Int, Any, Any, Int, Any, Int, Any, void*, Int);
extern "C" void cblas_ssyrk(int, int, int, Int, Int, float, const float*, Int, float, float*, Int);
extern "C" void cblas_dsyrk(int, int, int, Int, Int, double, const double*, Int, double, double*, Int);
extern "C" void cblas_csyrk(int, int, int, Int, Int, Any, Any, Int, Any, void*, Int);
extern "C" void cblas_zsyrk(int, int, int, Int, Int, Any, Any, Int, Any, void*, Int);
using CFloat = std::complex<float>;
using CDouble = std::complex<double>;

// The names of these functions come first in a line of their own: build.py looks for them.
#define CBLAS_GEMM(name, narrow, Scalar, From, To)                                                                          \
    void name(int order, int ta, int tb, Big m, Big n, Big k, Scalar alpha, From a, Big lda, From b, Big ldb, Scalar beta,  \
              To c, Big ldc) {                                                                                              \
        narrow(order, ta, tb, In(&m).x, In(&n).x, In(&k).x, alpha, a, In(&lda).x, b, In(&ldb).x, beta, c, In(&ldc).x);      \
    }
#define CBLAS_SYRK(name, narrow, Scalar, From, To)                                                                          \
    void name(int order, int uplo, int trans, Big n, Big k, Scalar alpha, From a, Big lda, Scalar beta, To c, Big ldc) {    \
        narrow(order, uplo, trans, In(&n).x, In(&k).x, alpha, a, In(&lda).x, beta, c, In(&ldc).x);                          \
    }
#define GEMM(name, T)                                                                                                       \
    void name(Char ta, Char tb, Long m, Long n, Long k, const T* alpha, const T* a, Long lda, const T* b, Long ldb,         \
              const T* beta, T* c, Long ldc) {                                                                              \
        gemm<T>(ta, tb, In(m), In(n), In(k), alpha, a, In(lda), b, In(ldb), beta, c, In(ldc));                              \
    }
#define SYMM(name, T, H)                                                                                                    \
    void name(Char side, Char uplo, Long m, Long n, const T* alpha, const T* a, Long lda, const T* b, Long ldb,             \
              const T* beta, T* c, Long ldc) {                                                                              \
        symm<T, H>(side, uplo, In(m), In(n), alpha, a, In(lda), b, In(ldb), beta, c, In(ldc));                              \
    }
#define SYRK(name, T, H, R)                                                                                                 \
    void name(Char uplo, Char trans, Long n, Long k, const R* alpha, const T* a, Long lda, const R* beta, T* c, Long ldc) { \
        syrk<T, H>(uplo, trans, In(n), In(k), alpha, a, In(lda), beta, c, In(ldc));                                         \
    }
#define SYR2K(name, T, H, R)                                                                                                \
    void name(Char uplo, Char trans, Long n, Long k, const T* alpha, const T* a, Long lda, const T* b, Long ldb,            \
              const R* beta, T* c, Long ldc) {                                                                              \
        syr2k<T, H>(uplo, trans, In(n), In(k), alpha, a, In(lda), b, In(ldb), beta, c, In(ldc));                            \
    }
#define TRIANGULAR(name, function, T)                                                                                       \
    void name(Char side, Char uplo, Char trans, Char diag, Long m, Long n, const T* alpha, const T* a, Long lda, T* b,      \
              Long ldb) {                                                                                                   \
        function<T>(side, uplo, trans, diag, In(m), In(n), alpha, a, In(lda), b, In(ldb));                                  \
    }
#define ON_TRIANGLE(name, function, T)                                                                                      \
    void name(Char uplo, Long n, T* a, Long lda, Big* info) { function<T>(uplo, In(n), a, In(lda), Info(info)); }
#define POTRS(name, T)                                                                                                      \
    void name(Char uplo, Long n, Long nrhs, const T* a, Long lda, T* b, Long ldb, Big* info) {                              \
        potrs<T>(uplo, In(n), In(nrhs), a, In(lda), b, In(ldb), Info(info));                                                \
    }
#define POSV(name, T)                                                                                                       \
    void name(Char uplo, Long n, Long nrhs, T* a, Long lda, T* b, Long ldb, Big* info) {                                    \
        posv<T>(uplo, In(n), In(nrhs), a, In(lda), b, In(ldb), Info(info));                                                 \
    }
#define TRTRI(name, T)                                                                                                      \
    void name(Char uplo, Char diag, Long n, T* a, Long lda, Big* info) {                                                    \
        trtri<T>(uplo, diag, In(n), a, In(lda), Info(info));                                                                \
    }
#define TRTRS(name, T)                                                                                                      \
    void name(Char uplo, Char trans, Char diag, Long n, Long nrhs, const T* a, Long lda, T* b, Long ldb, Big* info) {       \
        trtrs<T>(uplo, trans, diag, In(n), In(nrhs), a, In(lda), b, In(ldb), Info(info));                                   \
    }
#define GETRF(name, T)                                                                                                      \
    void name(Long m, Long n, T* a, Long lda, Big* ipiv, Big* info) {                                                       \
        getrf<T>(In(m), In(n), a, In(lda), Out(ipiv, std::min(*m, *n)), Info(info));                                        \
    }
#define GETRS(name, T)                                                                                                      \
    void name(Char trans, Long n, Long nrhs, const T* a, Long lda, Long ipiv, T* b, Long ldb, Big* info) {                  \
        getrs<T>(trans, In(n), In(nrhs), a, In(lda), pivots(ipiv, *n).data(), b, In(ldb), Info(info));                      \
    }
#define GESV(name, T)                                                                                                       \
    void name(Long n, Long nrhs, T* a, Long lda, Big* ipiv, T* b, Long ldb, Big* info) {                                    \
        gesv<T>(In(n), In(nrhs), a, In(lda), Out(ipiv, *n), b, In(ldb), Info(info));                                        \
    }
#define GETRI(name, T)                                                                                                      \
    void name(Long n, T* a, Long lda, Long ipiv, T* work, Long lwork, Big* info) {                                          \
        getri<T>(In(n), a, In(lda), pivots(ipiv, *lwork == -1 ? 0 : *n).data(), work, Workspace(lwork), Info(info));        \
    }
#define GEQRF(name, T)                                                                                                      \
    void name(Long m, Long n, T* a, Long lda, T* tau, T* work, Long lwork, Big* info) {                                     \
        geqrf<T>(In(m), In(n), a, In(lda), tau, work, Workspace(lwork), Info(info));                                        \
    }
#define ORGQR(name, T)                                                                                                      \
    void name(Long m, Long n, Long k, T* a, Long lda, const T* tau, T* work, Long lwork, Big* info) {                       \
        orgqr<T>(In(m), In(n), In(k), a, In(lda), tau, work, Workspace(lwork), Info(info));                                 \
    }
#define ORMQR(name, T)                                                                                                      \
    void name(Char side, Char trans, Long m, Long n, Long k, const T* a, Long lda, const T* tau, T* c, Long ldc, T* work,   \
              Long lwork, Big* info) {                                                                                      \
        ormqr<T>(side, trans, In(m), In(n), In(k), a, In(lda), tau, c, In(ldc), work, Workspace(lwork), Info(info));        \
    }
#define GELS(name, T)                                                                                                       \
    void name(Char trans, Long m, Long n, Long nrhs, T* a, Long lda, T* b, Long ldb, T* work, Long lwork, Big* info) {      \
        gels<T>(trans, In(m), In(n), In(nrhs), a, In(lda), b, In(ldb), work, Workspace(lwork), Info(info));                 \
    }

// Workspaces of whole numbers: there is room for twice as many of the smaller ones, and the first one says how many are needed.
struct Numbers {
    explicit Numbers(Big* to) : to(to) {}
    ~Numbers() { *to = *reinterpret_cast<Int*>(to); }
    operator Int*() const { return reinterpret_cast<Int*>(to); }
    Big* to;
};

// xSYEVR and xHEEVR. Of isuppz there is only room for the vectors that were found.
template <typename T, typename R>
static void some_eigen(Char jobz, Char range, Char uplo, Long n, T* a, Long lda, const R* vl, const R* vu, Long il, Long iu, const R* abstol,
                       Big* m, R* w, T* z, Long ldz, Big* isuppz, T* work, Long lwork, R* rwork, const Int* lrwork, Big* iwork, Long liwork,
                       Big* info) {
    const bool vectors = (*jobz == 'V' || *jobz == 'v') && *lwork != -1 && *liwork != -1;
    std::vector<Int> support(vectors ? 2 * std::clamp<Big>(*n, 1, std::numeric_limits<Int>::max()) : 0);
    Int count = 0;
    syevr<T>(jobz, range, uplo, In(n), a, In(lda), vl, vu, In(il), In(iu), abstol, &count, w, z, In(ldz), support.data(), work,
             Workspace(lwork), rwork, lrwork, Numbers(iwork), Workspace(liwork), Info(info));
    if (*info == 0 && vectors) {
        std::copy_n(support.begin(), 2 * size_t(count), isuppz);
    }
    *m = count;
}

#define SYEV(name, T, R)                                                                                            \
    void name(Char jobz, Char uplo, Long n, T* a, Long lda, R* w, T* work, Long lwork, Big* info) {                 \
        syev<T>(jobz, uplo, In(n), a, In(lda), w, work, Workspace(lwork), nullptr, Info(info));                     \
    }
#define HEEV(name, T, R)                                                                                            \
    void name(Char jobz, Char uplo, Long n, T* a, Long lda, R* w, T* work, Long lwork, R* rwork, Big* info) {       \
        syev<T>(jobz, uplo, In(n), a, In(lda), w, work, Workspace(lwork), rwork, Info(info));                       \
    }
#define SYEVD(name, T, R)                                                                                           \
    void name(Char jobz, Char uplo, Long n, T* a, Long lda, R* w, T* work, Long lwork, Big* iwork,                  \
              Long liwork, Big* info) {                                                                             \
        syevd<T>(jobz, uplo, In(n), a, In(lda), w, work, Workspace(lwork), nullptr, nullptr, Numbers(iwork),        \
                Workspace(liwork), Info(info));                                                                     \
    }
#define HEEVD(name, T, R)                                                                                           \
    void name(Char jobz, Char uplo, Long n, T* a, Long lda, R* w, T* work, Long lwork, R* rwork,                    \
              Long lrwork, Big* iwork, Long liwork, Big* info) {                                                    \
        syevd<T>(jobz, uplo, In(n), a, In(lda), w, work, Workspace(lwork), rwork, Workspace(lrwork),                \
                Numbers(iwork), Workspace(liwork), Info(info));                                                     \
    }
#define SYEVR(name, T, R)                                                                                           \
    void name(Char jobz, Char range, Char uplo, Long n, T* a, Long lda, const R* vl, const R* vu, Long il,          \
              Long iu, const R* abstol, Big* m, R* w, T* z, Long ldz, Big* isuppz, T* work, Long lwork,             \
              Big* iwork, Long liwork, Big* info) {                                                                 \
        some_eigen<T, R>(jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, z, ldz, isuppz, work, lwork,   \
                         nullptr, nullptr, iwork, liwork, info);                                                    \
    }
#define HEEVR(name, T, R)                                                                                           \
    void name(Char jobz, Char range, Char uplo, Long n, T* a, Long lda, const R* vl, const R* vu, Long il,          \
              Long iu, const R* abstol, Big* m, R* w, T* z, Long ldz, Big* isuppz, T* work, Long lwork,             \
              R* rwork, Long lrwork, Big* iwork, Long liwork, Big* info) {                                          \
        some_eigen<T, R>(jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, z, ldz, isuppz, work, lwork,   \
                         rwork, Workspace(lrwork), iwork, liwork, info);                                            \
    }
#define GESDD(name, T, R)                                                                                           \
    void name(Char jobz, Long m, Long n, T* a, Long lda, R* s, T* u, Long ldu, T* vt, Long ldvt, T* work,           \
              Long lwork, Big* iwork, Big* info) {                                                                  \
        gesdd<T>(jobz, In(m), In(n), a, In(lda), s, u, In(ldu), vt, In(ldvt), work, Workspace(lwork),               \
                nullptr, reinterpret_cast<Int*>(iwork), Info(info));                                                \
    }
#define GESDD_COMPLEX(name, T, R)                                                                                   \
    void name(Char jobz, Long m, Long n, T* a, Long lda, R* s, T* u, Long ldu, T* vt, Long ldvt, T* work,           \
              Long lwork, R* rwork, Big* iwork, Big* info) {                                                        \
        gesdd<T>(jobz, In(m), In(n), a, In(lda), s, u, In(ldu), vt, In(ldvt), work, Workspace(lwork), rwork,        \
                reinterpret_cast<Int*>(iwork), Info(info));                                                         \
    }
#define GESVD(name, T, R)                                                                                           \
    void name(Char jobu, Char jobvt, Long m, Long n, T* a, Long lda, R* s, T* u, Long ldu, T* vt, Long ldvt,        \
              T* work, Long lwork, Big* info) {                                                                     \
        gesvd<T>(jobu, jobvt, In(m), In(n), a, In(lda), s, u, In(ldu), vt, In(ldvt), work, Workspace(lwork),        \
                nullptr, Info(info));                                                                               \
    }
#define GESVD_COMPLEX(name, T, R)                                                                                   \
    void name(Char jobu, Char jobvt, Long m, Long n, T* a, Long lda, R* s, T* u, Long ldu, T* vt, Long ldvt,        \
              T* work, Long lwork, R* rwork, Big* info) {                                                           \
        gesvd<T>(jobu, jobvt, In(m), In(n), a, In(lda), s, u, In(ldu), vt, In(ldvt), work, Workspace(lwork),        \
                rwork, Info(info));                                                                                 \
    }

// A complex number as C returns it: std::complex would come back another way.
struct FloatPair {
    float real, imaginary;
};
struct DoublePair {
    double real, imaginary;
};

// If all of this fits into 32 bits
static bool fits(Long n, std::initializer_list<Long> steps) {
    constexpr Big most = std::numeric_limits<Int>::max();
    return *n <= most && std::all_of(steps.begin(), steps.end(), [](Long s) { return std::abs(*s) <= most; });
}

// The sum of f(x[i], y[i]), for vectors that are too long for the library on the PC
template <typename T, typename F>
static T sum(Long n, const T* x, Long step_x, const T* y, Long step_y, F f) {
    const Big in_x = *step_x < 0 ? (1 - *n) * *step_x : 0, in_y = *step_y < 0 ? (1 - *n) * *step_y : 0;
    T out{};
    for (Big i = 0; i < *n; ++i) {
        out += f(x[in_x + i * *step_x], y[in_y + i * *step_y]);
    }
    return out;
}

template <typename Pair, typename T>
static Pair dotc(const char* name, Long n, const std::complex<T>* x, Long step_x, const std::complex<T>* y, Long step_y) {
    using Numbers = const std::complex<T>*;
    if (fits(n, {step_x, step_y})) {
        return on_host<Pair(Size, Numbers, Size, Numbers, Size)>(name)(In(n), x, In(step_x), y, In(step_y));
    }
    const auto out = sum(n, x, step_x, y, step_y, [](std::complex<T> a, std::complex<T> b) { return std::conj(a) * b; });
    return {out.real(), out.imag()};
}

extern "C" {
int64_t isamax_64_(Long n, const float* x, Long step) {
    if (fits(n, {step})) {
        return on_host<Int(Size, const float*, Size)>("isamax_")(In(n), x, In(step));
    }
    Big best = 0;
    for (Big i = 1; i < *n && *step > 0; ++i) {
        best = std::abs(x[i * *step]) > std::abs(x[best * *step]) ? i : best;
    }
    return *n > 0 && *step > 0 ? best + 1 : 0;
}
float sdot_64_(Long n, const float* x, Long step_x, const float* y, Long step_y) {
    if (fits(n, {step_x, step_y})) {
        return on_host<float(Size, const float*, Size, const float*, Size)>("sdot_")(In(n), x, In(step_x), y, In(step_y));
    }
    return sum(n, x, step_x, y, step_y, [](float a, float b) { return a * b; });
}
FloatPair cdotc_64_(Long n, const CFloat* x, Long step_x, const CFloat* y, Long step_y) {
    return dotc<FloatPair>("cdotc_", n, x, step_x, y, step_y);
}
DoublePair zdotc_64_(Long n, const CDouble* x, Long step_x, const CDouble* y, Long step_y) {
    return dotc<DoublePair>("zdotc_", n, x, step_x, y, step_y);
}
CBLAS_GEMM(cblas_sgemm64_, cblas_sgemm, float, const float*, float*)
CBLAS_GEMM(cblas_dgemm64_, cblas_dgemm, double, const double*, double*)
CBLAS_GEMM(cblas_cgemm64_, cblas_cgemm, Any, Any, void*)
CBLAS_GEMM(cblas_zgemm64_, cblas_zgemm, Any, Any, void*)
CBLAS_SYRK(cblas_ssyrk64_, cblas_ssyrk, float, const float*, float*)
CBLAS_SYRK(cblas_dsyrk64_, cblas_dsyrk, double, const double*, double*)
CBLAS_SYRK(cblas_csyrk64_, cblas_csyrk, Any, Any, void*)
CBLAS_SYRK(cblas_zsyrk64_, cblas_zsyrk, Any, Any, void*)
GEMM(sgemm_64_, float)
GEMM(dgemm_64_, double)
GEMM(cgemm_64_, CFloat)
GEMM(zgemm_64_, CDouble)
SYMM(ssymm_64_, float, false)
SYMM(dsymm_64_, double, false)
SYMM(csymm_64_, CFloat, false)
SYMM(zsymm_64_, CDouble, false)
SYMM(chemm_64_, CFloat, true)
SYMM(zhemm_64_, CDouble, true)
SYRK(ssyrk_64_, float, false, float)
SYRK(dsyrk_64_, double, false, double)
SYRK(csyrk_64_, CFloat, false, CFloat)
SYRK(zsyrk_64_, CDouble, false, CDouble)
SYRK(cherk_64_, CFloat, true, float)
SYRK(zherk_64_, CDouble, true, double)
SYR2K(ssyr2k_64_, float, false, float)
SYR2K(dsyr2k_64_, double, false, double)
SYR2K(csyr2k_64_, CFloat, false, CFloat)
SYR2K(zsyr2k_64_, CDouble, false, CDouble)
SYR2K(cher2k_64_, CFloat, true, float)
SYR2K(zher2k_64_, CDouble, true, double)
TRIANGULAR(strmm_64_, trmm, float)
TRIANGULAR(dtrmm_64_, trmm, double)
TRIANGULAR(ctrmm_64_, trmm, CFloat)
TRIANGULAR(ztrmm_64_, trmm, CDouble)
TRIANGULAR(strsm_64_, trsm, float)
TRIANGULAR(dtrsm_64_, trsm, double)
TRIANGULAR(ctrsm_64_, trsm, CFloat)
TRIANGULAR(ztrsm_64_, trsm, CDouble)
ON_TRIANGLE(spotrf_64_, potrf, float)
ON_TRIANGLE(dpotrf_64_, potrf, double)
ON_TRIANGLE(cpotrf_64_, potrf, CFloat)
ON_TRIANGLE(zpotrf_64_, potrf, CDouble)
POTRS(spotrs_64_, float)
POTRS(dpotrs_64_, double)
POTRS(cpotrs_64_, CFloat)
POTRS(zpotrs_64_, CDouble)
POSV(sposv_64_, float)
POSV(dposv_64_, double)
POSV(cposv_64_, CFloat)
POSV(zposv_64_, CDouble)
ON_TRIANGLE(spotri_64_, potri, float)
ON_TRIANGLE(dpotri_64_, potri, double)
ON_TRIANGLE(cpotri_64_, potri, CFloat)
ON_TRIANGLE(zpotri_64_, potri, CDouble)
ON_TRIANGLE(slauum_64_, lauum, float)
ON_TRIANGLE(dlauum_64_, lauum, double)
ON_TRIANGLE(clauum_64_, lauum, CFloat)
ON_TRIANGLE(zlauum_64_, lauum, CDouble)
TRTRI(strtri_64_, float)
TRTRI(dtrtri_64_, double)
TRTRI(ctrtri_64_, CFloat)
TRTRI(ztrtri_64_, CDouble)
TRTRS(strtrs_64_, float)
TRTRS(dtrtrs_64_, double)
TRTRS(ctrtrs_64_, CFloat)
TRTRS(ztrtrs_64_, CDouble)
GETRF(sgetrf_64_, float)
GETRF(dgetrf_64_, double)
GETRF(cgetrf_64_, CFloat)
GETRF(zgetrf_64_, CDouble)
GETRS(sgetrs_64_, float)
GETRS(dgetrs_64_, double)
GETRS(cgetrs_64_, CFloat)
GETRS(zgetrs_64_, CDouble)
GESV(sgesv_64_, float)
GESV(dgesv_64_, double)
GESV(cgesv_64_, CFloat)
GESV(zgesv_64_, CDouble)
GETRI(sgetri_64_, float)
GETRI(dgetri_64_, double)
GETRI(cgetri_64_, CFloat)
GETRI(zgetri_64_, CDouble)
GEQRF(sgeqrf_64_, float)
GEQRF(dgeqrf_64_, double)
GEQRF(cgeqrf_64_, CFloat)
GEQRF(zgeqrf_64_, CDouble)
ORGQR(sorgqr_64_, float)
ORGQR(dorgqr_64_, double)
ORGQR(cungqr_64_, CFloat)
ORGQR(zungqr_64_, CDouble)
ORMQR(sormqr_64_, float)
ORMQR(dormqr_64_, double)
ORMQR(cunmqr_64_, CFloat)
ORMQR(zunmqr_64_, CDouble)
GELS(sgels_64_, float)
GELS(dgels_64_, double)
GELS(cgels_64_, CFloat)
GELS(zgels_64_, CDouble)
SYEV(ssyev_64_, float, float)
SYEV(dsyev_64_, double, double)
HEEV(cheev_64_, CFloat, float)
HEEV(zheev_64_, CDouble, double)
SYEVD(ssyevd_64_, float, float)
SYEVD(dsyevd_64_, double, double)
HEEVD(cheevd_64_, CFloat, float)
HEEVD(zheevd_64_, CDouble, double)
SYEVR(ssyevr_64_, float, float)
SYEVR(dsyevr_64_, double, double)
HEEVR(cheevr_64_, CFloat, float)
HEEVR(zheevr_64_, CDouble, double)
GESDD(sgesdd_64_, float, float)
GESDD(dgesdd_64_, double, double)
GESDD_COMPLEX(cgesdd_64_, CFloat, float)
GESDD_COMPLEX(zgesdd_64_, CDouble, double)
GESVD(sgesvd_64_, float, float)
GESVD(dgesvd_64_, double, double)
GESVD_COMPLEX(cgesvd_64_, CFloat, float)
GESVD_COMPLEX(zgesvd_64_, CDouble, double)
}
