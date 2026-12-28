// SPDX-License-Identifier: Apache-2.0

// The transpose of an FP64 matrix, tile by tile. Circular buffers: 0 the two tiles that come in, 16 the two that go out
// (bits.h).

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// The words in DST 0 and 1 to shuffled tiles: high ones to DST 2, low ones to DST 3; or with BACK the other way
template <bool BACK, int R = 0>
inline void part() {
    if constexpr (R < 8) {
        for (int i = 0; i < 4; i++) {
            if constexpr (BACK) {
                sfpi::vUInt high = sfpi::dst_reg[at(2, shuffled(R), R)].mode<sfpi::DataLayout::U32>();
                sfpi::vUInt low = sfpi::dst_reg[at(3, shuffled(R), R)].mode<sfpi::DataLayout::U32>();
                sfpi::dst_reg[at(0, raw_high(R), R)].mode<sfpi::DataLayout::U32>() = high;
                sfpi::dst_reg[at(0, raw_low(R), R)].mode<sfpi::DataLayout::U32>() = low;
            } else {
                sfpi::vUInt high = sfpi::dst_reg[at(0, raw_high(R), R)].mode<sfpi::DataLayout::U32>();
                sfpi::vUInt low = sfpi::dst_reg[at(0, raw_low(R), R)].mode<sfpi::DataLayout::U32>();
                sfpi::dst_reg[at(2, shuffled(R), R)].mode<sfpi::DataLayout::U32>() = high;
                sfpi::dst_reg[at(3, shuffled(R), R)].mode<sfpi::DataLayout::U32>() = low;
            }
            sfpi::dst_reg += 2;
        }
        part<BACK, R + 1>();
    }
}

inline void split() { part<false>(); }
inline void merge() { part<true>(); }
inline void order_high() { reorder<2, false>(); }
inline void order_low() { reorder<3, false>(); }
inline void shuffle_high() { reorder<2, true>(); }
inline void shuffle_low() { reorder<3, true>(); }

}  // namespace ckernel::sfpu
#endif

#define WB_SFPU(function) \
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, function, 0, VectorMode::None)))

void kernel_main() {
    const uint32_t tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    for (uint32_t t = 0; t < tiles; ++t) {
        cb_wait_front(0, 2);
        tile_regs_acquire();
        copy_init(0);
        copy_tile(0, 0, 0);
        copy_tile(0, 1, 1);
        abs_tile_init();  // sets the vector unit up
        WB_SFPU(split);
        WB_SFPU(order_high);
        WB_SFPU(order_low);
        MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
        transpose_dest_init<true>();
        transpose_dest<true>(2);
        transpose_dest<true>(3);
        abs_tile_init();
        WB_SFPU(shuffle_high);
        WB_SFPU(shuffle_low);
        WB_SFPU(merge);
        tile_regs_commit();
        cb_pop_front(0, 2);
        cb_reserve_back(16, 2);
        tile_regs_wait();
        pack_tile(0, 16);
        pack_tile(1, 16);
        tile_regs_release();
        cb_push_back(16, 2);
    }
}
