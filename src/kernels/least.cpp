// SPDX-License-Identifier: Apache-2.0

// The smallest number of the FP32 tiles that a core gets, for each place in a tile

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

template <bool FIRST>
inline void take_in() {
    for (int d = 0; d < 32; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        if constexpr (!FIRST) {
            sfpi::vFloat least = sfpi::dst_reg[TILE];
            x = sfpi::min_max(least, x).first;
        }
        sfpi::dst_reg[TILE] = x;
        sfpi::dst_reg++;
    }
}
inline void take_in_first() { take_in<true>(); }
inline void take_in_next() { take_in<false>(); }

}  // namespace ckernel::sfpu
#endif

#define WB_SFPU(function) \
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, function, 0, VectorMode::None)))

void kernel_main() {
    const uint32_t tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    abs_tile_init();  // sets the vector unit up
    tile_regs_acquire();
    for (uint32_t t = 0; t < tiles; ++t) {
        cb_wait_front(0, 1);
        copy_tile(0, 0, 0);
        if (t == 0) {
            WB_SFPU(take_in_first);
        } else {
            WB_SFPU(take_in_next);
        }
        cb_pop_front(0, 1);
    }
    tile_regs_commit();
    cb_reserve_back(16, 1);
    tile_regs_wait();
    pack_tile(1, 16);
    tile_regs_release();
    cb_push_back(16, 1);
}
