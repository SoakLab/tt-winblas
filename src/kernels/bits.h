// SPDX-License-Identifier: Apache-2.0

// Where things lie in DST when FP64 matrices come as pairs of 32-bit words.
//
// A row-major FP64 matrix seen as UINT32 has the low and the high word of each number side by side, so a tile of FP64
// is two UINT32 tiles, one for columns 0 to 15 and one for 16 to 31. The vector unit reads 4 rows by the 8 even or the
// 8 odd columns of a face at a time: the even ones are low words, the odd ones high words. No word has to be moved.
//
// The results of these 8 lanes go to the even or the odd columns of a face again. In such a "shuffled" tile, column
// 16 g + 2 j + p holds column 16 g + 8 p + j of the matrix.

#pragma once

#ifdef TRISC_MATH
namespace ckernel::sfpu {

constexpr int TILE = 32;  // vectors in a tile

// |x|, of NaN too: sfpi::abs() leaves that negative, and then it counts as smaller than any other number.
sfpi_inline sfpi::vFloat magnitude(sfpi::vFloat x) {
    return sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(x) & 0x7FFFFFFF);
}

// The 32 vectors of a shuffled tile are visited in 8 runs of 4, run R being face F = R / 2 and half P = R % 2 of its
// columns. dst_reg moves on by 2 within a run, so by 8 a run; at() takes that off again.
constexpr int at(int slot, int vector, int run) { return slot * TILE + vector - 8 * run; }
constexpr int shuffled(int run) { return 8 * (run / 2) + run % 2; }
constexpr int raw_low(int run) { return 32 * (run / 2 % 2) + 16 * (run / 4) + 8 * (run % 2); }  // from the first of the pair
constexpr int raw_high(int run) { return raw_low(run) + 1; }

// What a + b = sum carries out of its 32 bits. The vector unit compares by the sign of a difference, so asking whether
// sum < a goes wrong for numbers more than 2^31 apart.
sfpi_inline sfpi::vUInt carry(sfpi::vUInt a, sfpi::vUInt b, sfpi::vUInt sum) {
    return ((a & b) | ((a | b) & ~sum)) >> 31;
}

}  // namespace ckernel::sfpu
#endif
