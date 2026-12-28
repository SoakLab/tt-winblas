// SPDX-License-Identifier: Apache-2.0

// Cuts FP32 numbers into BFP8a slices of 6 bits: x = slice 0 + slice 1 + ... The multiplier adds 16 products at a time
// and keeps 11 bits below the largest exponent among them, so these 16 must be whole multiples of one unit: a slice is a
// number from -32 to 32 times a power of two that is the same for the 16 numbers in a row of a face, or with WB_RIGHT,
// where a column of the face meets such a row, for the whole face. Then every product is at most 2^10 units and nothing
// is cut off. The unit of the next slice is 2^6 times smaller. The exponents of the numbers carry the slices' places:
// nothing has to be put back after a product.
//
// Circular buffer 1 has the powers of two that bring the largest magnitude of each row (or column) of the matrix into
// [2^14, 2^15). FP16, which the slices become in the multiplier, is exact from 2^-14 on; so the unit of the last of
// 4 slices is never smaller, and a number loses nothing above 2^-15, or 2^-29 of the largest one. WB_SLICES: how many.
// After them comes a tile with the sizes of the numbers: their magnitudes, divided by 2^14. It is 1 in rows (columns) of
// zeros, where nothing can go wrong, and 0 in those with an infinite number or NaN, which can't be cut.

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

static_assert(WB_SLICES <= 4, "there is no room for more, neither in FP16 nor in DST");

#ifdef TRISC_MATH
namespace ckernel::sfpu {

constexpr int GRID = 7 * TILE, SIZE = WB_SLICES * TILE;

// 1.5 * 2^23 units, for the largest magnitude of 16 numbers: added to a number, it leaves no room for less than a unit.
sfpi_inline sfpi::vFloat grid_of(sfpi::vFloat largest) {
    sfpi::vInt e = sfpi::exexp(largest);
    v_if(e < 8) { e = 8; }  // unit 2^4, and 2^-14 three slices later
    v_endif;
    return sfpi::setexp(sfpi::vFloat(1.5f), e + (127 + 23 - 4));
}

sfpi_inline sfpi::vFloat largest_of_row(sfpi::vFloat a) {
    for (int step = 1; step < 8; step *= 2) {  // compare with the neighbor 1, then 2, then 4 columns away
        sfpi::vFloat b = a;
        for (int i = 0; i < step; i++) {
            b = sfpi::subvec_shflror1(b);
        }
        a = sfpi::min_max(b, a).second;
    }
    return a;
}

inline void find_grids() {
#ifdef WB_RIGHT
    for (int face = 0; face < 4; face++) {
        sfpi::vFloat a = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[0]));
#pragma GCC unroll 8
        for (int i = 1; i < 8; i++) {
            sfpi::vFloat b = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[i]));
            a = sfpi::min_max(b, a).second;
        }
        a = largest_of_row(a);
        sfpi::vFloat b = 0.0f, c = 0.0f, d = 0.0f, e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);  // its four rows, each to the first row of a vector
        a = sfpi::min_max(b, a).second;
        c = sfpi::min_max(d, c).second;
        a = sfpi::min_max(c, a).second;
        b = a, c = a, d = a;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        a = grid_of(a);
#pragma GCC unroll 8
        for (int i = 0; i < 8; i++) {
            sfpi::dst_reg[GRID + i] = a;
        }
        sfpi::dst_reg += 3;  // 3 at most
        sfpi::dst_reg += 3;
        sfpi::dst_reg += 2;
    }
#else
    for (int row = 0; row < 16; row++) {
        sfpi::vFloat a = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[0]));
        sfpi::vFloat b = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[1]));
        a = sfpi::min_max(b, a).second;
        a = grid_of(largest_of_row(a));
        sfpi::dst_reg[GRID] = a;
        sfpi::dst_reg[GRID + 1] = a;
        sfpi::dst_reg += 2;
    }
#endif
}

template <int S = 0>
sfpi_inline void take(sfpi::vFloat x, sfpi::vFloat grid) {
    if constexpr (S < WB_SLICES) {
        sfpi::vFloat slice = x + grid;
        slice = slice - grid;
        sfpi::dst_reg[S * TILE] = slice;
        if constexpr (S + 1 < WB_SLICES) {
            take<S + 1>(x - slice, sfpi::addexp(grid, -6));
        }
    }
}

inline void scale() {
    for (int d = 0; d < 32; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat power = sfpi::dst_reg[TILE];
        sfpi::dst_reg[0] = x * power;
        sfpi::dst_reg++;
    }
}

inline void cut() {
    for (int d = 0; d < 32; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat size = sfpi::abs(x) * 0x1p-14f;
        sfpi::vFloat power = sfpi::dst_reg[TILE];
        v_if(power == 0x1p127f) { size = 1.0f; }
        v_elseif(power == 0x1p-114f) { size = 0.0f; }
        v_endif;
        sfpi::dst_reg[SIZE] = size;
        sfpi::vFloat grid = sfpi::dst_reg[GRID];
        take(x, grid);
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

#define WB_SFPU(function) \
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, function, 0, VectorMode::None)))

void kernel_main() {
    const uint32_t tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    pack_slices(16);
    copy_init(0);
    abs_tile_init();  // sets the vector unit up
    for (uint32_t t = 0; t < tiles; ++t) {
        tile_regs_acquire();
        cb_wait_front(0, 1);
        copy_tile(0, 0, 0);
        cb_pop_front(0, 1);
        cb_wait_front(1, 1);
        copy_tile(1, 0, 1);
        cb_pop_front(1, 1);
        WB_SFPU(scale);
        WB_SFPU(find_grids);
        WB_SFPU(cut);
        tile_regs_commit();
        cb_reserve_back(16, WB_SLICES + 1);
        tile_regs_wait();
        for (uint32_t i = 0; i < WB_SLICES + 1; ++i) {
            pack_tile(i, 16);
        }
        tile_regs_release();
        cb_push_back(16, WB_SLICES + 1);
    }
}
