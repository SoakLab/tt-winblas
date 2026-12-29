// SPDX-License-Identifier: Apache-2.0

// Multiplies FP16 numbers, as FP32 tiles, without slices, and rounds the sums to FP16. The multiplier takes a number of the
// left matrix (circular buffer 0) in parts of 7 and 4 bits and one of the right matrix (1) in two parts of 5 bits, and
// ignores the last of its 11 bits. Three passes (HiFi3) multiply these parts, all but the two last ones with each other,
// whose product is less than 2^-10 of the whole. The bits that are ignored come as a matrix of their own (4), and a fourth
// pass multiplies them with the first 7 bits of the left matrix.
//
// Circular buffer 24 gets the sums, 16 the tiles of the product. The common args are those of multiply.cpp.

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void round_to_half() {
    for (int d = 0; d < 32; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = to_half(x);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu

// Like matmul_block() of tt-metal, but with a number of passes that can change. The firmware can ask for a slower pace.
uint32_t slowly;

template <MathFidelity PASSES>
void prepare(uint32_t right, uint32_t turned, uint32_t wide, uint32_t high) {
    slowly = *throttle_ptr % 2;
    if (slowly) {
        llk_math_matmul_init<PASSES, MM_THROTTLE_MAX>(0, right, turned, wide, high);
    } else {
        llk_math_matmul_init<PASSES>(0, right, turned, wide, high);
    }
}

template <MathFidelity PASSES>
FORCE_INLINE void multiply(uint32_t right, uint32_t turned, uint32_t wide, uint32_t high) {
    if (*throttle_ptr % 2 != slowly) {
        prepare<PASSES>(right, turned, wide, high);
    }
    if (slowly) {
        llk_math_matmul<PASSES, MM_THROTTLE_MAX>(0, wide, high);
    } else {
        llk_math_matmul<PASSES>(0, wide, high);
    }
}
#endif

ALWI uint32_t least(uint32_t a, uint32_t b) { return a < b ? a : b; }
ALWI uint32_t parts(uint32_t n, uint32_t size) { return (n + size - 1) / size; }

ALWI void drop(uint32_t cb, uint32_t tiles, uint32_t times) {
    for (uint32_t i = 0; i < times; ++i) {
        cb_wait_front(cb, tiles);
        cb_pop_front(cb, tiles);
    }
}

// Adds the products of a block of the left matrix and one of the right matrix, in circular buffer `right`, to the sums
template <MathFidelity PASSES>
FORCE_INLINE void add_products(uint32_t right, uint32_t high, uint32_t wide, uint32_t deep, uint32_t block_columns, uint32_t block_inner, bool tall) {
    const uint32_t along = tall ? high : wide, across = tall ? wide : high;
    uint32_t now = 0;
    cb_wait_front(right, block_inner * block_columns);
    for (uint32_t i = 0; i < along; i += now) {
        if (const uint32_t size = least(4, along - i); size != now) {
            now = size;
            UNPACK((llk_unpack_AB_matmul_init(0, right, 0, tall ? 1 : now, tall ? now : 1, block_inner)));
            MATH((prepare<PASSES>(right, 0, tall ? 1 : now, tall ? now : 1)));
        }
        for (uint32_t j = 0; j < across; ++j) {
            const uint32_t r = tall ? i : j, c = tall ? j : i;
            uint32_t a = r * block_inner, b = c;
            tile_regs_acquire();
            for (uint32_t d = 0; d < deep; ++d) {
                UNPACK((llk_unpack_AB_matmul(0, right, a, b, tall ? 1 : now, tall ? now : 1, block_inner)));
                MATH((multiply<PASSES>(right, 0, tall ? 1 : now, tall ? now : 1)));
                a += 1;
                b += block_columns;
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < now; ++t) {
                pack_tile<true>(t, 24, r * block_columns + c + t * (tall ? block_columns : 1));
            }
            tile_regs_release();
        }
    }
    cb_pop_front(right, block_inner * block_columns);
}

void kernel_main() {
    const uint32_t most_rows = get_common_arg_val<uint32_t>(2), most_columns = get_common_arg_val<uint32_t>(3);
    const uint32_t rows = least(most_rows, get_common_arg_val<uint32_t>(0) - get_absolute_logical_y() * most_rows);
    const uint32_t columns = least(most_columns, get_common_arg_val<uint32_t>(1) - get_absolute_logical_x() * most_columns);
    const uint32_t block_rows = get_common_arg_val<uint32_t>(4), block_columns = get_common_arg_val<uint32_t>(5);
    const uint32_t block_inner = get_common_arg_val<uint32_t>(6);
    const uint32_t inner = get_common_arg_val<uint32_t>(7), deeps = parts(inner, block_inner);
    const bool tall = get_common_arg_val<uint32_t>(8);
    const uint32_t LEFT = block_rows * block_inner, RIGHT = block_inner * block_columns, SUMS = block_rows * block_columns;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 24);
    for (uint32_t row = 0; row < rows; row += block_rows) {
        for (uint32_t column = 0; column < columns; column += block_columns) {
            const uint32_t high = least(block_rows, rows - row), wide = least(block_columns, columns - column);
            cb_reserve_back(24, SUMS);
            for (uint32_t k = 0; k < inner; k += block_inner) {
                const uint32_t deep = least(block_inner, inner - k);
                cb_wait_front(0, LEFT);
                reconfig_data_format_srca(1);
                pack_reconfig_l1_acc(k != 0);
                add_products<MathFidelity::HiFi3>(1, high, wide, deep, block_columns, block_inner, tall);
                reconfig_data_format_srca(4);
                pack_reconfig_l1_acc(1);
                add_products<MathFidelity::LoFi>(4, high, wide, deep, block_columns, block_inner, tall);
                cb_pop_front(0, LEFT);
            }
            pack_reconfig_l1_acc(0);
            cb_push_back(24, SUMS);

            cb_wait_front(24, SUMS);
            reconfig_data_format_srca(24);
            copy_init(24);
            abs_tile_init();  // sets the vector unit up
            for (uint32_t r = 0; r < high; ++r) {
                for (uint32_t c = 0; c < wide; ++c) {
                    tile_regs_acquire();
                    copy_tile(24, r * block_columns + c, 0);
                    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                        DST_SYNC_MODE, DST_ACCUM_MODE, round_to_half, 0, VectorMode::None)));
                    tile_regs_commit();
                    cb_reserve_back(16, 1);
                    tile_regs_wait();
                    pack_tile(0, 16);
                    tile_regs_release();
                    cb_push_back(16, 1);
                }
            }
            cb_pop_front(24, SUMS);
        }
        drop(0, LEFT, (parts(most_columns, block_columns) - parts(columns, block_columns)) * deeps);
    }
    for (uint32_t i = (parts(most_rows, block_rows) - parts(rows, block_rows)) * parts(columns, block_columns) * deeps; i; --i) {
        drop(1, RIGHT, 1);
        drop(4, RIGHT, 1);
    }
}
