// SPDX-License-Identifier: Apache-2.0

// FP32 numbers to FP64, or with WB_NARROW back, rounded to the nearest, a half to the even neighbor. Numbers too small for
// the full precision of FP32 become 0. With WB_HALF they are rounded to numbers that FP16 has: rounded to FP32 first, some
// would end up on the wrong side of a half, so what is cut off only sets the last bit.
//
// Circular buffers: 0 the tiles that come in, 16 those that go out: one of FP32 and two of UINT32 (bits.h).

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// The shuffled FP32 tile in DST 0 to the UINT32 tiles in DST 1 and 2
template <int R = 0>
inline void widen() {
    if constexpr (R < 8) {
        for (int i = 0; i < 4; i++) {
            sfpi::vUInt x = sfpi::dst_reg[at(0, shuffled(R), R)].mode<sfpi::DataLayout::U32>();
            sfpi::vUInt low = x << 29;
            sfpi::vUInt high = (x >> 31) << 31;
            x = x & 0x7FFFFFFF;
            sfpi::vInt e = sfpi::as<sfpi::vInt>(x >> 23);
            x = x >> 3;
            v_if(e == 0) { low = 0; }
            v_elseif(e == 255) { high = high | x | 0x7FF00000; }
            v_else { high = high | (x + ((1023 - 127) << 20)); }
            v_endif;
            sfpi::dst_reg[at(1, raw_high(R), R)].mode<sfpi::DataLayout::U32>() = high;
            sfpi::dst_reg[at(1, raw_low(R), R)].mode<sfpi::DataLayout::U32>() = low;
            sfpi::dst_reg += 2;
        }
        widen<R + 1>();
    }
}

// The UINT32 tiles in DST 1 and 2 to a shuffled FP32 tile in DST 0
template <int R = 0>
inline void narrow() {
    if constexpr (R < 8) {
        for (int i = 0; i < 4; i++) {
            sfpi::vUInt high = sfpi::dst_reg[at(1, raw_high(R), R)].mode<sfpi::DataLayout::U32>();
            sfpi::vUInt low = sfpi::dst_reg[at(1, raw_low(R), R)].mode<sfpi::DataLayout::U32>();
            sfpi::vUInt x = ((high & 0xFFFFF) << 3) | (low >> 29);
            low = low & 0x1FFFFFFF;
            sfpi::vInt e = sfpi::as<sfpi::vInt>((high >> 20) & 0x7FF);
            v_if(e == 0x7FF) {  // stays infinite or NaN
                x = x | 0x7F800000;
                v_if(low != 0) { x = x | 1; }
                v_endif;
            }
            v_else {
                e = e - (1023 - 127);
#ifdef WB_HALF
                x = x | (sfpi::as<sfpi::vUInt>(e) << 23);
                v_if(low != 0) { x = x | 1; }
                v_endif;
#else
                low = (low + 0x0FFFFFFF + (x & 1)) >> 29;
                x = (x | (sfpi::as<sfpi::vUInt>(e) << 23)) + low;  // a carry goes to the exponent
#endif
                v_if(e <= 0) { x = 0; }
                v_elseif(e >= 255) { x = 0x7F800000; }
                v_endif;
            }
            v_endif;
            x = x | ((high >> 31) << 31);
#ifdef WB_HALF
            x = sfpi::as<sfpi::vUInt>(to_half(sfpi::as<sfpi::vFloat>(x)));
#endif
            sfpi::dst_reg[at(0, shuffled(R), R)].mode<sfpi::DataLayout::U32>() = x;
            sfpi::dst_reg += 2;
        }
        narrow<R + 1>();
    }
}

inline void to_shuffled() { reorder<0, true>(); }
inline void from_shuffled() { reorder<0, false>(); }
inline void widen_all() { widen(); }
inline void narrow_all() { narrow(); }

}  // namespace ckernel::sfpu
#endif

#define WB_SFPU(function) \
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, function, 0, VectorMode::None)))

#ifdef WB_NARROW
constexpr uint32_t IN = 2, OUT = 1;
#else
constexpr uint32_t IN = 1, OUT = 2;
#endif

void kernel_main() {
    const uint32_t tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    abs_tile_init();  // sets the vector unit up
    for (uint32_t t = 0; t < tiles; ++t) {
        cb_wait_front(0, IN);
        tile_regs_acquire();
        for (uint32_t i = 0; i < IN; ++i) {
            copy_tile(0, i, IN - 1 + i);
        }
#ifdef WB_NARROW
        WB_SFPU(narrow_all);
        WB_SFPU(from_shuffled);
#else
        WB_SFPU(to_shuffled);
        WB_SFPU(widen_all);
#endif
        tile_regs_commit();
        cb_pop_front(0, IN);
        cb_reserve_back(16, OUT);
        tile_regs_wait();
        for (uint32_t i = 0; i < OUT; ++i) {
            pack_tile(OUT - 1 + i, 16);
        }
        tile_regs_release();
        cb_push_back(16, OUT);
    }
}
