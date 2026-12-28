#pragma once
// SPDX-License-Identifier: Apache-2.0

// Between the order of the columns in a tile and the one in a shuffled tile (bits.h)

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// Exchanges the lanes l of a that have bit W with the lanes l - W of b, in each row of 8 lanes
template <int W>
sfpi_inline void exchange(sfpi::vUInt& a, sfpi::vUInt& b) {
    for (int i = 0; i < W; i++) {
        b = sfpi::subvec_shflror1(b);  // lane l gets what lane l - 1 had
    }
    sfpi::vInt lane = sfpi::vConstTileId;  // 2 l
    v_if((lane & (2 * W)) != 0) {
        sfpi::vUInt c = a;
        a = b;
        b = c;
    }
    v_endif;
    for (int i = W; i < 8; i++) {
        b = sfpi::subvec_shflror1(b);
    }
}

// Between the order of the columns in a tile and the one in a shuffled tile. The place of a column in 16 has four bits: one
// says which of two vectors, three which lane. The other order has the same bits in other places, and each exchange swaps
// two of them.
template <int SLOT, bool SHUFFLE>
inline void reorder() {
    for (int d = 0; d < 16; d++) {
        sfpi::vUInt a = sfpi::dst_reg[SLOT * TILE].mode<sfpi::DataLayout::U32>();
        sfpi::vUInt b = sfpi::dst_reg[SLOT * TILE + 1].mode<sfpi::DataLayout::U32>();
        if constexpr (SHUFFLE) {
            exchange<1>(a, b);
            exchange<2>(a, b);
            exchange<4>(a, b);
        } else {
            exchange<4>(a, b);
            exchange<2>(a, b);
            exchange<1>(a, b);
        }
        sfpi::dst_reg[SLOT * TILE].mode<sfpi::DataLayout::U32>() = a;
        sfpi::dst_reg[SLOT * TILE + 1].mode<sfpi::DataLayout::U32>() = b;
        sfpi::dst_reg += 2;
    }
}

}  // namespace ckernel::sfpu
#endif
