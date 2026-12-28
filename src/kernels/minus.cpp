// SPDX-License-Identifier: Apache-2.0

// An FP32 matrix less a product. Circular buffers: 0 a tile of the product, then one of the matrix; 16 the result.

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

inline void take_off() {
    for (int d = 0; d < 32; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = sfpi::vFloat(sfpi::dst_reg[1 * TILE]) - x;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    const uint32_t tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    abs_tile_init();  // sets the vector unit up
    for (uint32_t t = 0; t < tiles; ++t) {
        cb_wait_front(0, 2);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        copy_tile(0, 1, 1);
        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, take_off, 0, VectorMode::None)));
        tile_regs_commit();
        cb_pop_front(0, 2);
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
