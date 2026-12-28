// SPDX-License-Identifier: Apache-2.0

// Multiplies the pairs of slices WB_PAIRS and adds the products up in FP32, those of a group in one sum: circular buffer 0
// has the slices of the left matrix, 1 those of the right one, 24 gets the sums. Then the tiles go to buffer 16, with
// WB_POWERS each number multiplied with the powers of two of its row (2) and its column (3).
//
// With WB_PLACES there are several groups, and sum i has the factor 2^WB_PLACES[i]. They are added up to three FP32
// numbers h, m and l: three tiles for a tile of the product.
//
// At once go up to 4 tiles of the sums, as many as there is room for, side by side or with WB_TALL one below the other.

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"

#ifdef WB_PLACES
constexpr int places[] = {WB_PLACES};
constexpr float power(int e) { return e == 0 ? 1.0f : e > 0 ? 2.0f * power(e - 1) : 0.5f * power(e + 1); }
#endif

#ifdef TRISC_MATH
namespace ckernel::sfpu {

#ifdef WB_PLACES
// DST 0 is sum I; 1, 2 and 3 are h, m and l. Dekker's exact addition of two numbers in three steps is right if the first
// is a multiple of the last bit of the second (T. J. Dekker, Numerische Mathematik 18 (1971), 224-242). It is: the sums
// before are multiples of 2^6 units of this one or have the same unit, and a sum has at most 4 bits more than fit.
template <int I>
inline void add_sum() {
    for (int d = 0; d < 32; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        x = x * power(places[I]);
        if constexpr (I == 0) {
            sfpi::dst_reg[1 * TILE] = x;
            sfpi::dst_reg[2 * TILE] = 0.0f;
            sfpi::dst_reg[3 * TILE] = 0.0f;
        } else {
            sfpi::vFloat h = sfpi::dst_reg[1 * TILE];
            sfpi::vFloat sum = h + x;
            sfpi::dst_reg[1 * TILE] = sum;
            h = sum - h;
            x = x - h;
            sfpi::vFloat m = sfpi::dst_reg[2 * TILE];
            sum = m + x;
            sfpi::dst_reg[2 * TILE] = sum;
            if constexpr (places[0] - places[I] > 18) {  // before that h and m have room for all bits
                m = sum - m;
                x = x - m;
                sfpi::vFloat l = sfpi::dst_reg[3 * TILE];
                sfpi::dst_reg[3 * TILE] = l + x;
            }
        }
        sfpi::dst_reg++;
    }
}
#endif

#ifdef WB_POWERS
inline void put_back() {
    for (int d = 0; d < 32; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vInt e = sfpi::exexp(sfpi::vFloat(sfpi::dst_reg[TILE]));
        e = e + sfpi::exexp(sfpi::vFloat(sfpi::dst_reg[2 * TILE]));
        e = e + sfpi::exexp(x) + 127;
        sfpi::vFloat y = sfpi::setexp(x, e);
        v_if(e >= 255) { y = sfpi::copysgn(sfpi::vFloat(std::numeric_limits<float>::infinity()), x); }
        v_endif;
        v_if(e <= 0) { y = 0.0f; }
        v_endif;
        v_if(x == 0.0f) { y = 0.0f; }
        v_endif;
#ifdef WB_HALF
        y = to_half(y);
#endif
        sfpi::dst_reg[0] = y;
        sfpi::dst_reg++;
    }
}
#endif

}  // namespace ckernel::sfpu
#endif

#define WB_SFPU(function) \
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, function, 0, VectorMode::None)))

struct Pair {
    uint8_t left, right;
    bool last;  // of its group
};
constexpr Pair pairs[] = {WB_PAIRS};
constexpr uint32_t LEFT = WB_ROWS * WB_INNER, RIGHT = WB_INNER * WB_COLUMNS, SUMS = WB_ROWS * WB_COLUMNS;

// Takes slices that other cores needed
ALWI void drop(uint32_t cb, uint32_t tiles, uint32_t times) {
    for (uint32_t i = 0; i < times; ++i) {
        cb_wait_front(cb, tiles);
        cb_pop_front(cb, tiles);
    }
}

#ifdef WB_PLACES
constexpr uint32_t GROUPS = std::size(places), RESULTS = 3;

// Adds up the sums of tile `tile`
template <uint32_t I = 0>
FORCE_INLINE void add_sums(uint32_t tile) {
    if constexpr (I < GROUPS) {
        copy_tile(24, I * SUMS + tile, 0);
        MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, add_sum, (I), 0, VectorMode::None)));
        add_sums<I + 1>(tile);
    }
}
#else
constexpr uint32_t GROUPS = 1, RESULTS = 1;
#endif

#ifdef WB_TALL
constexpr bool TALL = true;
#else
constexpr bool TALL = false;
#endif
#ifdef WB_TURNED
constexpr bool TURNED = true;  // the tiles of the right matrix, which the unpacker turns back
#else
constexpr bool TURNED = false;
#endif

ALWI uint32_t least(uint32_t a, uint32_t b) { return a < b ? a : b; }
constexpr uint32_t parts(uint32_t n, uint32_t size) { return (n + size - 1) / size; }

void kernel_main() {
    const uint32_t rows = get_arg_val<uint32_t>(0);
    const uint32_t columns = get_arg_val<uint32_t>(1);
    constexpr uint32_t inner = get_compile_time_arg_val(0), deeps = parts(inner, WB_INNER);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 24);
    for (uint32_t row = 0; row < rows; row += WB_ROWS) {
        for (uint32_t column = 0; column < columns; column += WB_COLUMNS) {
            const uint32_t high = least(WB_ROWS, rows - row), wide = least(WB_COLUMNS, columns - column);
            const uint32_t along = TALL ? high : wide, across = TALL ? wide : high;
            uint32_t now = least(4, along);
            unpack_slices(0, 1);
            matmul_block_init(0, 1, TURNED, TALL ? 1 : now, TALL ? now : 1, WB_INNER);
            cb_reserve_back(24, GROUPS * SUMS);
            for (uint32_t k = 0; k < inner; k += WB_INNER) {
                const uint32_t deep = least(WB_INNER, inner - k);
                cb_wait_front(0, WB_LEFTS * LEFT);
                cb_wait_front(1, WB_RIGHTS * RIGHT);
                if (k <= WB_INNER) {
                    pack_reconfig_l1_acc(k != 0);
                }
                for (uint32_t i = 0; i < along; i += now) {
                    if (const uint32_t size = least(4, along - i); size != now) {
                        now = size;
                        matmul_block_init(0, 1, TURNED, TALL ? 1 : now, TALL ? now : 1, WB_INNER);
                    }
                    for (uint32_t j = 0; j < across; ++j) {
                        const uint32_t r = TALL ? i : j, c = TALL ? j : i;
                        uint32_t sum = r * WB_COLUMNS + c;
                        tile_regs_acquire();
                        for (const Pair& p : pairs) {
                            uint32_t a = p.left * LEFT + r * WB_INNER, b = p.right * RIGHT + c;
                            for (uint32_t d = 0; d < deep; ++d) {
                                matmul_block(0, 1, a, b, 0, TURNED, TALL ? 1 : now, TALL ? now : 1, WB_INNER);
                                a += 1;
                                b += WB_COLUMNS;
                            }
                            if (p.last) {
                                tile_regs_commit();
                                tile_regs_wait();
                                for (uint32_t t = 0; t < now; ++t) {
                                    pack_tile<true>(t, 24, sum + t * (TALL ? WB_COLUMNS : 1));
                                }
                                tile_regs_release();
                                sum += SUMS;
                                if (&p != &pairs[std::size(pairs) - 1]) {
                                    tile_regs_acquire();
                                }
                            }
                        }
                    }
                }
                cb_pop_front(0, WB_LEFTS * LEFT);
                cb_pop_front(1, WB_RIGHTS * RIGHT);
            }
            pack_reconfig_l1_acc(0);
            cb_push_back(24, GROUPS * SUMS);

            cb_wait_front(24, GROUPS * SUMS);
#ifdef WB_POWERS
            cb_wait_front(2, WB_ROWS);
            cb_wait_front(3, WB_COLUMNS);
#endif
            reconfig_data_format_srca(24);
            copy_init(24);
            abs_tile_init();  // sets the vector unit up
            for (uint32_t r = 0; r < high; ++r) {
                for (uint32_t c = 0; c < wide; ++c) {
                    tile_regs_acquire();
#ifdef WB_PLACES
                    add_sums(r * WB_COLUMNS + c);
#else
                    copy_tile(24, r * WB_COLUMNS + c, 0);
#endif
#ifdef WB_POWERS
                    copy_tile(2, r, 1);
                    copy_tile(3, c, 2);
                    WB_SFPU(put_back);
#endif
                    tile_regs_commit();
                    cb_reserve_back(16, RESULTS);
                    tile_regs_wait();
                    for (uint32_t t = 0; t < RESULTS; ++t) {
                        pack_tile(RESULTS == 1 ? 0 : 1 + t, 16);
                    }
                    tile_regs_release();
                    cb_push_back(16, RESULTS);
                }
            }
            cb_pop_front(24, GROUPS * SUMS);
#ifdef WB_POWERS
            cb_pop_front(2, WB_ROWS);
            cb_pop_front(3, WB_COLUMNS);
#endif
        }
        drop(0, WB_LEFTS * LEFT, (parts(WB_MOST_COLUMNS, WB_COLUMNS) - parts(columns, WB_COLUMNS)) * deeps);
    }
    drop(1, WB_RIGHTS * RIGHT, (parts(WB_MOST_ROWS, WB_ROWS) - parts(rows, WB_ROWS)) * parts(columns, WB_COLUMNS) * deeps);
}
