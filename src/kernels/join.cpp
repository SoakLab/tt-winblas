// SPDX-License-Identifier: Apache-2.0

// Adds up the three FP32 matrices h, m and l that a product of FP64 slices gave, or with WB_COUNT 6 those of two products,
// and writes the bits of the sum as FP64, rounded to its 53 bits, or with WB_MERGE again as three FP32 matrices. With WB_FROM
// the sum is taken off a matrix of FP64 numbers, whose tiles come after the three. Circular buffers: 0 the tiles, columns
// shuffled (bits.h); 16 the result, two tiles a tile with the words of FP64 (bits.h).

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// a + b exactly: a takes the rounded sum, b what it is off by (D. E. Knuth, The Art of Computer Programming 2, 4.2.2)
sfpi_inline void add(sfpi::vFloat& a, sfpi::vFloat& b) {
    sfpi::vFloat sum = a + b;
    sfpi::vFloat part = sum - a;
    b = b - part;
    part = sum - part;
    a = a - part;
    b = a + b;
    a = sum;
}

// Adds DST 0 to h, m and l in DST 1, 2 and 3, or takes it off
inline void add_more() {
    for (int d = 0; d < 32; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
#ifdef WB_FROM
        x = -x;
#endif
        sfpi::vFloat sum = sfpi::dst_reg[1 * TILE];
        add(sum, x);
        sfpi::dst_reg[1 * TILE] = sum;
        sum = sfpi::dst_reg[2 * TILE];
        add(sum, x);
        sfpi::dst_reg[2 * TILE] = sum;
        sum = sfpi::dst_reg[3 * TILE];
        sfpi::dst_reg[3 * TILE] = sum + x;
        sfpi::dst_reg++;
    }
}

// DST 1, 2 and 3: each of the three no larger than what the one before it is rounded to
inline void settle() {
    for (int d = 0; d < 32; d++) {
        sfpi::vFloat h = sfpi::dst_reg[1 * TILE];
        sfpi::vFloat m = sfpi::dst_reg[2 * TILE];
        sfpi::vFloat l = sfpi::dst_reg[3 * TILE];
        add(h, m);
        add(m, l);
        add(h, m);
        sfpi::dst_reg[1 * TILE] = h;
        sfpi::dst_reg[2 * TILE] = m;
        sfpi::dst_reg[3 * TILE] = l;
        sfpi::dst_reg++;
    }
}

// The bits of number I of the three (h: 0), with 2^(exponent of h - 61) as the last bit, are added to the words in DST 7
// (high) and 0 (low).
template <int I>
inline void gather() {
    for (int d = 0; d < 32; d++) {
        sfpi::vFloat x = sfpi::dst_reg[(1 + I) * TILE];
        sfpi::vInt n = sfpi::exexp(x);
        n = n - sfpi::exexp(sfpi::vFloat(sfpi::dst_reg[1 * TILE]));
        n = n + (61 - 23);
        sfpi::vUInt low = sfpi::as<sfpi::vUInt>(sfpi::exman(x, sfpi::MantissaMode::WithUnitBit));
        sfpi::vUInt high = 0;
        v_if(x == 0.0f) {
            low = 0;
            n = 0;
        }
        v_endif;
        v_if(n >= 32) {
            high = low << sfpi::as<sfpi::vUInt>(n - 32);
            low = 0;
        }
        v_elseif(n >= 0) {
            high = (low >> 1) >> sfpi::as<sfpi::vUInt>(31 - n);
            low = low << sfpi::as<sfpi::vUInt>(n);
        }
        v_elseif(n >= -31) { low = low >> sfpi::as<sfpi::vUInt>(-n); }
        v_else { low = 0; }
        v_endif;
        v_if(x < 0.0f) {
            high = ~high;
            low = ~low + 1;
            v_if(low == 0) { high = high + 1; }
            v_endif;
        }
        v_endif;
        if constexpr (I > 0) {
            sfpi::vUInt before = sfpi::dst_reg[0].mode<sfpi::DataLayout::U32>();
            sfpi::vUInt sum = low + before;
            high = high + carry(low, before, sum);
            low = sum;
            before = sfpi::dst_reg[7 * TILE].mode<sfpi::DataLayout::U32>();
            high = high + before;
        }
        sfpi::dst_reg[7 * TILE].mode<sfpi::DataLayout::U32>() = high;
        sfpi::dst_reg[0].mode<sfpi::DataLayout::U32>() = low;
        sfpi::dst_reg++;
    }
}

inline void write_all() { write(); }
inline void split_all() { split<5, 1>(); }

}  // namespace ckernel::sfpu
#endif

#define WB_SFPU(function, ...) \
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, function, (__VA_ARGS__), 0, VectorMode::None)))
#define WB_SFPU_PLAIN(function) \
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, function, 0, VectorMode::None)))

#ifdef WB_MERGE
constexpr uint32_t OUT = 3, FIRST = 1;
#else
constexpr uint32_t OUT = 2, FIRST = 5;
#endif

#ifdef WB_FROM
constexpr uint32_t IN = 5;
#else
constexpr uint32_t IN = WB_COUNT;
#endif

void kernel_main() {
    const uint32_t tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    abs_tile_init();  // sets the vector unit up
    for (uint32_t t = 0; t < tiles; ++t) {
        cb_wait_front(0, IN);
        tile_regs_acquire();
#ifdef WB_FROM
        copy_tile(0, 3, 5);
        copy_tile(0, 4, 6);
        WB_SFPU_PLAIN(split_all);
        for (uint32_t i = 0; i < 3; ++i) {
#else
        for (uint32_t i = 0; i < 3; ++i) {
            copy_tile(0, i, 1 + i);
        }
        for (uint32_t i = 3; i < WB_COUNT; ++i) {
#endif
            copy_tile(0, i, 0);
            WB_SFPU_PLAIN(add_more);
        }
        WB_SFPU_PLAIN(settle);
#ifndef WB_MERGE
        WB_SFPU(gather, 0);
        WB_SFPU(gather, 1);
        WB_SFPU(gather, 2);
        WB_SFPU(normalize, ckernel::sfpu::From::NUMBER);
        WB_SFPU_PLAIN(write_all);
#endif
        tile_regs_commit();
        cb_pop_front(0, IN);
        cb_reserve_back(16, OUT);
        tile_regs_wait();
        for (uint32_t i = 0; i < OUT; ++i) {
            pack_tile(FIRST + i, 16);
        }
        tile_regs_release();
        cb_push_back(16, OUT);
    }
}
