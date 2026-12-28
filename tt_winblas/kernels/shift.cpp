// SPDX-License-Identifier: Apache-2.0

// Multiplies FP64 numbers with powers of two: adds the number of its row, or with WB_COLUMNS of its column, to the exponent
// of each. What becomes smaller than 2^-1022 is 0 then, what becomes too large is infinite.
//
// Circular buffers: 0 the UINT32 tiles, two a tile (bits.h); 1 the numbers to add: for rows all along the row; for columns
// where the high words of the columns are, in the upper half of the tile those of the first of the two, in the lower half
// those of the second; 16 the result.

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// Half HALF of the rows of the UINT32 tile in DST PAIR; the numbers to add are in DST 2.
template <int PAIR, int HALF>
inline void shift_half() {
#ifdef WB_COLUMNS
    constexpr int FROM = 2 * TILE + 16 * PAIR;
#else
    constexpr int FROM = 2 * TILE + 16 * HALF;
#endif
    constexpr int AT = PAIR * TILE + 16 * HALF;
    for (int i = 0; i < 8; i++) {
        sfpi::vInt high = sfpi::dst_reg[AT + 1].mode<sfpi::DataLayout::I32>();
        sfpi::vInt low = sfpi::dst_reg[AT].mode<sfpi::DataLayout::I32>();
        sfpi::vInt more = sfpi::dst_reg[FROM + 1].mode<sfpi::DataLayout::I32>();
        sfpi::vInt e = (high >> 20) & 0x7FF;
        sfpi::vInt sum = e + more;
        v_if(sum >= 0x7FF) {
            high = (high & 0x80000000) | 0x7FF00000;
            low = 0;
        }
        v_elseif(sum > 0) { high = high + (more << 20); }
        v_endif;
        v_if(sum <= 0) {
            high = 0;
            low = 0;
        }
        v_endif;
        v_if(e == 0) {
            high = 0;
            low = 0;
        }
        v_endif;
        sfpi::dst_reg[AT + 1].mode<sfpi::DataLayout::I32>() = high;
        sfpi::dst_reg[AT].mode<sfpi::DataLayout::I32>() = low;
        sfpi::dst_reg += 2;
    }
}

}  // namespace ckernel::sfpu
#endif

#define WB_SFPU(...) \
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, shift_half, (__VA_ARGS__), 0, VectorMode::None)))

void kernel_main() {
    const uint32_t tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    abs_tile_init();  // sets the vector unit up
    for (uint32_t t = 0; t < tiles; ++t) {
        cb_wait_front(0, 2);
        cb_wait_front(1, 1);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        copy_tile(0, 1, 1);
        copy_tile(1, 0, 2);
        WB_SFPU(0, 0);
        WB_SFPU(0, 1);
        WB_SFPU(1, 0);
        WB_SFPU(1, 1);
        tile_regs_commit();
        cb_pop_front(0, 2);
        cb_pop_front(1, 1);
        cb_reserve_back(16, 2);
        tile_regs_wait();
        pack_tile(0, 16);
        pack_tile(1, 16);
        tile_regs_release();
        cb_push_back(16, 2);
    }
}
