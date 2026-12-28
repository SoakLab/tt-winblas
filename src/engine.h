// SPDX-License-Identifier: Apache-2.0
// Products of FP32 and FP64 matrices as exact as those of a processor, from a multiplier of 7 by 5 bits: both matrices are
// cut into slices of 6 bits, and the products of the slices that matter are added up.
//
// K. Ozaki, T. Ogita, S. Oishi, S. M. Rump, "Error-free transformations of matrix multiplication by using fast routines of
// matrix multiplication and its applications", Numerical Algorithms 59 (2012), 95-118.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "card.h"

namespace winblas {

enum class Side { ROW, COLUMN };  // the left matrix of a product, whose rows matter, and the right one

struct Shape {
    uint32_t rows, inner, columns;  // in numbers
};

// The rows and columns of a product that have to be computed in another way: there are infinite numbers, NaN, or numbers that
// are far too small in this row of the left matrix or this column of the right one. Empty if there are none.
struct Wrong {
    std::vector<char> rows, columns;
};

// The numbers do not suit the card: infinite ones, NaN, some that are far too small, or sizes that differ so much that the
// product could be less exact than that of a processor. The PC has to do the work.
struct Unsuitable : Refused {
    Unsuitable() : Refused("infinite numbers, or some that are far too small next to others") {}
};

// What there is for numbers of type T. Matrices are tiled.
template <typename T>
struct Real {
    static Matrix allocate(uint32_t rows, uint32_t columns);  // in tiles
    static Matrix transpose(const Matrix& x);
    // A product as exact as that of a processor for each of its numbers
    static Matrix multiply(const Matrix& a, const Matrix& b, const Shape& shape, Wrong& wrong);
    static void prepare();  // makes all programs for the card that these functions need

    // For work that leaves its matrices on the card. The errors of these products are small next to the largest numbers of a row
    // of a and of a column of b, which is all that matters for a whole matrix. No number may be larger than 2^12, and those of
    // a matrix that are far below 1 only count next to 1.
    static card::Slices cut(const Matrix& x, Side side);  // the left or the right matrix of products
    static void multiply(const card::Slices& a, const card::Slices& b, const Matrix& out);
    static void subtract(const card::Slices& a, const card::Slices& b, const Matrix& from);  // from -= a b
    static void transpose(const Matrix& x, const Matrix& to);
};

namespace fp64 {
Matrix widen(const Matrix& x);  // from FP32
void narrow(const Matrix& x, const Matrix& to);
}  // namespace fp64

// The smallest number of |A||B|, on its way from the card
class Least {
public:
    explicit Least(const card::Product& sizes);
    double get();

private:
    Ref found_;
};

// Makes the program for products of 8-bit whole numbers
void prepare_integers();

}  // namespace winblas
