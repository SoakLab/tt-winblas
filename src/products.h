// SPDX-License-Identifier: Apache-2.0
// Products of matrices in the memory of the PC, of any size: on the card where that is faster, in pieces if they are large
#pragma once

#include <algorithm>
#include <complex>
#include <cstdlib>
#include <memory>
#include <type_traits>

#include "library.h"

namespace winblas {

template <typename T>
struct Number {
    using Real = T;
    static constexpr bool COMPLEX = false;
};
template <typename R>
struct Number<std::complex<R>> {
    using Real = R;
    static constexpr bool COMPLEX = true;
};
template <typename T>
using RealOf = typename Number<T>::Real;
template <typename T>
constexpr bool IS_COMPLEX = Number<T>::COMPLEX;
template <typename T>
constexpr char TYPE = std::is_same_v<T, float> ? 's' : std::is_same_v<T, double> ? 'd' : std::is_same_v<RealOf<T>, float> ? 'c' : 'z';

// The conjugate, of the same type for real numbers
template <typename T>
T conjugate(T x) {
    if constexpr (IS_COMPLEX<T>) {
        return std::conj(x);
    } else {
        return x;
    }
}

// Memory for numbers, which are not set to anything; nullptr if there is none left. An exception must not leave the library.
struct Free {
    void operator()(void* p) const { std::free(p); }
};
template <typename T>
using Room = std::unique_ptr<T[], Free>;
template <typename T>
Room<T> room_for(size_t rows, size_t columns = 1) {
    return Room<T>(static_cast<T*>(std::malloc(std::max<size_t>(1, rows * columns) * sizeof(T))));
}

// Where a matrix has this number
template <typename T>
T* at(T* x, Int ld, Int row, Int column) {
    return x + row + size_t(column) * ld;
}
// Where to cut n in two: at whole tiles
inline Int half(Int n) { return (n / 2 + 31) / 32 * 32; }

// A function of the library on the PC for numbers of type T: host_of<T, void(...)>("gemm_")
template <typename T, typename Function>
Function* host_of(const char* name) {
    return on_host<Function>((TYPE<T> + std::string(name)).c_str());
}

// If the card is faster for an m by n product with the inner size k. `share`: the part of the operations that a function of the
// PC needs, which knows for example that the result is symmetric
template <typename T>
bool worth(Int m, Int n, Int k, double share = 1) {
    const double x = m, y = n, z = k, parts = IS_COMPLEX<T> ? 4 : 1;
    const double operations = 2 * parts * x * y * z;
    return worth_it(sizeof(RealOf<T>), share * operations, operations, parts * x * z + (IS_COMPLEX<T> ? 2 : 1) * (z * y + x * y));
}

// c = alpha op(a) op(b) + beta c, as xGEMM has it; transa, transb: 'N', 'T' or 'C'. Returns if the card did some of it.
template <typename T>
bool multiply(
    char transa, char transb, Int m, Int n, Int k, T alpha, const T* a, Int lda, const T* b, Int ldb, T beta, T* c, Int ldc);

}  // namespace winblas
