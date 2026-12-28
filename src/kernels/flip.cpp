// SPDX-License-Identifier: Apache-2.0

// The transpose of an FP32 matrix, tile by tile

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"

void kernel_main() {
    const uint32_t tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    for (uint32_t t = 0; t < tiles; ++t) {
        cb_wait_front(0, 1);
        tile_regs_acquire();
        copy_init(0);
        copy_tile(0, 0, 0);
        transpose_dest_init<true>();
        transpose_dest<true>(0);
        tile_regs_commit();
        cb_pop_front(0, 1);
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
