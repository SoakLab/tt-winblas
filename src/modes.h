// SPDX-License-Identifier: Apache-2.0
// How many slices a product needs. What the card leaves out is small next to the largest number of a row of A times the
// largest one of a column of B. If the numbers of a row differ much in size, a number of the product can be small next to
// that as well, and more slices are needed. |A||B| shows it: the card multiplies the sizes of all numbers, to a few bits, and
// looks for the smallest result.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

#include "engine.h"

namespace winblas {

constexpr int WIDTH = 6;  // bits of a slice

// Slice i times slice j is about 2^(-6 (i + j)) of the largest products: only i + j < order is multiplied.
struct Mode {
    uint32_t order;
    double dropped;     // what is left out is as large as that many products of slices with i + j = order
    double limit;       // the largest error, relative to |A||B|, for which this mode is used
    bool wide = false;  // if the last slice of the left matrix in each sum has 2 bits more

    uint32_t slices(Side side) const { return wide && side == Side::ROW ? order - 1 : order; }
    uint32_t wides(Side side) const { return wide && side == Side::ROW ? order : 0; }
    // Tiles for 32 by 32 numbers, with the one for their sizes, which comes after the slices and before the wide ones
    uint32_t tiles(Side side) const { return 1 + slices(side) + wides(side); }

    // Which tile that is, on the left and on the right
    card::Pair sizes() const { return {slices(Side::ROW), slices(Side::COLUMN)}; }

    // An error of the result is about `limit` where |A||B| is that small. |A||B| is in units of the powers of two of the
    // largest magnitudes of the row in A and the column in B.
    //
    // Slices of ordinary numbers are spread evenly from -32 to 32 units of 1/16: 18.5 on average (the root of the mean
    // square). `inner` of their products add up like steps in random directions, and 5 times the average step is not passed by
    // one in a million numbers.
    double least(uint32_t inner) const {
        return 5 * 18.5 * 18.5 / 256 * std::sqrt(dropped * inner) * std::pow(2.0, -WIDTH * int(order)) / limit;
    }
};

namespace fp64 {
// The product with the first of these modes that is enough; throws Unsuitable if none is. `least`: the smallest number of |A||B|
// if it is known.
Matrix multiply(
    const Matrix& a, const Matrix& b, const Shape& shape, Wrong& wrong, std::span<const Mode> modes,
    double least = std::numeric_limits<double>::infinity());
void prepare(std::span<const Mode> modes);  // makes the programs for them
}  // namespace fp64

}  // namespace winblas
