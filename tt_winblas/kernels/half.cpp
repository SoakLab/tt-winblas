// SPDX-License-Identifier: Apache-2.0

// FP16. A tile of FP16 numbers comes and goes as UINT16, which leaves their bits alone. On the card they are FP32 numbers
// that FP16 has too.
//
// WB_HALF 1: from the bits of FP16 to FP32. 2: from FP32, rounded to the nearest, a half to the even neighbor, to the bits
// of FP16. 3: the same rounding, but the result stays FP32. 4: of FP32
// numbers that FP16 has too, the last of their 11 bits, which direct.cpp needs.

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

inline void change() {
    for (int d = 0; d < 32; d++) {
#if WB_HALF == 1
        sfpi::vUInt x = sfpi::dst_reg[0].mode<sfpi::DataLayout::U32>();  // the upper half may be anything
        sfpi::vUInt sign = (x >> 15) << 31;
        x = x & 0x7FFF;
        sfpi::vUInt y = (x << 13) + (112u << 23);
        v_if(x >= 0x7C00) { y = y | 0x7F800000; }  // infinite or NaN
        v_elseif(x < 0x400) {                      // x times 2^-24: the last bits of a number from 0.5 to 1 count that much
            y = sfpi::as<sfpi::vUInt>(sfpi::as<sfpi::vFloat>(x + 0x3F400000) - 0.75f);
        }
        v_endif;
        sfpi::dst_reg[0].mode<sfpi::DataLayout::U32>() = y | sign;
#elif WB_HALF == 4
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = x - sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(x) & 0xFFFFC000);
#else
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat y = to_half(x);
#if WB_HALF == 2
        sfpi::vUInt sign = (sfpi::as<sfpi::vUInt>(x) >> 31) << 15;
        sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(magnitude(y));
        sfpi::vUInt out = (bits >> 13) - (112u << 10);
        v_if(bits >= 0x7F800000) {
            out = 0x7C00;
            v_if(bits != 0x7F800000) { out = 0x7E00; }
            v_endif;
        }
        v_elseif(bits < 0x38800000) { out = sfpi::as<sfpi::vUInt>(sfpi::abs(y) + 0.75f) - 0x3F400000; }
        v_endif;
        sfpi::dst_reg[0].mode<sfpi::DataLayout::LO16>() = out | sign;
#else
        sfpi::dst_reg[0] = y;
#endif
#endif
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
        cb_wait_front(0, 1);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, change, 0, VectorMode::None)));
        tile_regs_commit();
        cb_pop_front(0, 1);
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
