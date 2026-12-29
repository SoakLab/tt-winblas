// SPDX-License-Identifier: Apache-2.0

// Multiplies the pairs of slices WB_PAIRS and adds the products up in FP32, those of a group in one sum: circular buffer 0
// has the slices of the left matrix, 1 those of the right one, 24 gets the sums. Then the tiles go to buffer 16, with
// WB_POWERS each number multiplied with the powers of two of its row (2) and its column (3).
//
// With WB_PLACES there are several groups, and sum i has the factor 2^WB_PLACES[i]. They are added up to three FP32
// numbers h, m and l: three tiles for a tile of the product.
//
// With WB_INTEGERS the tiles are not slices but whole numbers from 0 to 255, and the sums are 32-bit whole numbers. Then the
// multiplier takes 3 or 5 bits of a number of the right matrix and 4 bits of one of the left matrix at a time, in four steps.
// Slices are then 8 bits each of longer numbers, the places are 0, 1, 2 and so on, and sum i counts 256^i times. All of them
// become one long number: WB_RESULTS parts of 32 bits, the lowest one first.
//
// At once go up to 4 tiles of the sums, as many as there is room for, side by side or if `tall` one below the other.
//
// With WB_CHECK the last pair is a group of its own: the sizes of the numbers. Their products are not part of the result. The
// smallest number among them goes to all of the first 64 places of a tile (17) in the end.
//
// Common args: the rows and columns of the product, the most of them that a core has, those of a block and its part of the inner
// size, the inner size, all in tiles, and `tall`. They are no constants, so that one kernel serves all sizes.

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

#if defined(WB_PLACES) && defined(WB_INTEGERS)
// DST 0 is sum I, and from 1 on there are the parts of the result. 8 bits of a sum are in their place; the rest belongs to the
// next sum, and until then it waits where the last part will be. A sum is at most 32768 * 255^2 and with the rest of the one
// before still below 2^31.
template <int I>
inline void add_sum() {
    constexpr int LAST = std::size(places) - 1, PART = 1 + I / 4, SHIFT = 8 * (I % 4);
    static_assert(places[I] == I && WB_RESULTS == (LAST < 5 ? 2 : 3));
    for (int d = 0; d < 32; d++) {
        sfpi::vUInt x = sfpi::dst_reg[0];
        if constexpr (I > 0) {
            sfpi::vUInt rest = sfpi::dst_reg[WB_RESULTS * TILE];
            x = x + rest;
        }
        sfpi::vUInt bits = x;
        if constexpr (I < LAST) {
            bits = x & 0xFF;
        }
        if constexpr (SHIFT > 0) {
            sfpi::vUInt part = sfpi::dst_reg[PART * TILE];
            bits = part + (bits << SHIFT);
        }
        sfpi::dst_reg[PART * TILE] = bits;
        if constexpr (I < LAST) {
            sfpi::dst_reg[WB_RESULTS * TILE] = x >> 8;
        } else if constexpr (SHIFT > 0) {
            sfpi::dst_reg[(PART + 1) * TILE] = x >> (32 - SHIFT);
        }
        sfpi::dst_reg++;
    }
}
#elif defined(WB_PLACES)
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

#ifdef WB_CHECK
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
inline void join_places() {
    sfpi::vFloat least = sfpi::dst_reg[TILE];
    for (int d = 1; d < 32; d++) {
        sfpi::dst_reg++;
        sfpi::vFloat x = sfpi::dst_reg[TILE];
        least = sfpi::min_max(least, x).first;
    }
    sfpi::dst_reg[TILE - 31] = least;
    sfpi::dst_reg[TILE - 30] = least;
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

// Takes slices that other cores needed
ALWI void drop(uint32_t cb, uint32_t tiles, uint32_t times) {
    for (uint32_t i = 0; i < times; ++i) {
        cb_wait_front(cb, tiles);
        cb_pop_front(cb, tiles);
    }
}

#ifdef WB_PLACES
constexpr uint32_t GROUPS = std::size(places), RESULTS = WB_RESULTS;

// Adds up the sums of tile `tile`
template <uint32_t I = 0>
FORCE_INLINE void add_sums(uint32_t tile, uint32_t sums) {
    if constexpr (I < GROUPS) {
        copy_tile(24, tile, 0);
        MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, add_sum, (I), 0, VectorMode::None)));
        add_sums<I + 1>(tile + sums, sums);
    }
}
#else
constexpr uint32_t GROUPS = 1, RESULTS = 1;
#endif
#ifdef WB_CHECK
constexpr uint32_t ALL = GROUPS + 1;
#else
constexpr uint32_t ALL = GROUPS;
#endif

#ifdef WB_TURNED
constexpr bool TURNED = true;  // the tiles of the right matrix, which the unpacker turns back
#else
constexpr bool TURNED = false;
#endif

ALWI uint32_t least(uint32_t a, uint32_t b) { return a < b ? a : b; }
ALWI uint32_t parts(uint32_t n, uint32_t size) { return (n + size - 1) / size; }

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
            const uint32_t along = tall ? high : wide, across = tall ? wide : high;
            uint32_t now = least(4, along);
#ifdef WB_INTEGERS
            reconfig_data_format(1, 0);
#else
            unpack_slices(0, 1);
#endif
            matmul_block_init(0, 1, TURNED, tall ? 1 : now, tall ? now : 1, block_inner);
            cb_reserve_back(24, ALL * SUMS);
            for (uint32_t k = 0; k < inner; k += block_inner) {
                const uint32_t deep = least(block_inner, inner - k);
                cb_wait_front(0, WB_LEFTS * LEFT);
                cb_wait_front(1, WB_RIGHTS * RIGHT);
                if (k <= block_inner) {
                    pack_reconfig_l1_acc(k != 0);
                }
                for (uint32_t i = 0; i < along; i += now) {
                    if (const uint32_t size = least(4, along - i); size != now) {
                        now = size;
                        matmul_block_init(0, 1, TURNED, tall ? 1 : now, tall ? now : 1, block_inner);
                    }
                    for (uint32_t j = 0; j < across; ++j) {
                        const uint32_t r = tall ? i : j, c = tall ? j : i;
                        uint32_t sum = r * block_columns + c;
                        tile_regs_acquire();
                        for (const Pair& p : pairs) {
                            uint32_t a = p.left * LEFT + r * block_inner, b = p.right * RIGHT + c;
                            for (uint32_t d = 0; d < deep; ++d) {
                                matmul_block(0, 1, a, b, 0, TURNED, tall ? 1 : now, tall ? now : 1, block_inner);
                                a += 1;
                                b += block_columns;
                            }
                            if (p.last) {
                                tile_regs_commit();
                                tile_regs_wait();
                                for (uint32_t t = 0; t < now; ++t) {
                                    pack_tile<true>(t, 24, sum + t * (tall ? block_columns : 1));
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
            cb_push_back(24, ALL * SUMS);

            cb_wait_front(24, ALL * SUMS);
#ifdef WB_POWERS
            cb_wait_front(2, block_rows);
            cb_wait_front(3, block_columns);
#endif
            reconfig_data_format_srca(24);
            copy_init(24);
            abs_tile_init();  // sets the vector unit up
            for (uint32_t r = 0; r < high; ++r) {
                for (uint32_t c = 0; c < wide; ++c) {
                    tile_regs_acquire();
#ifdef WB_PLACES
                    add_sums(r * block_columns + c, SUMS);
#else
                    copy_tile(24, r * block_columns + c, 0);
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
#ifdef WB_CHECK
            const bool first = row == 0 && column == 0, last = row + block_rows >= rows && column + block_columns >= columns;
            tile_regs_acquire();
            if (!first) {
                cb_wait_front(25, 1);
                copy_tile(25, 0, 1);
                cb_pop_front(25, 1);
            }
            for (uint32_t r = 0; r < high; ++r) {
                for (uint32_t c = 0; c < wide; ++c) {
                    copy_tile(24, GROUPS * SUMS + r * block_columns + c, 0);
                    if (first && r + c == 0) {
                        WB_SFPU(take_in_first);
                    } else {
                        WB_SFPU(take_in_next);
                    }
                }
            }
            if (last) {
                WB_SFPU(join_places);
            }
            tile_regs_commit();
            const uint32_t to = last ? 17 : 25;
            cb_reserve_back(to, 1);
            tile_regs_wait();
            pack_tile(1, to);
            tile_regs_release();
            cb_push_back(to, 1);
#endif
            cb_pop_front(24, ALL * SUMS);
#ifdef WB_POWERS
            cb_pop_front(2, block_rows);
            cb_pop_front(3, block_columns);
#endif
        }
        drop(0, WB_LEFTS * LEFT, (parts(most_columns, block_columns) - parts(columns, block_columns)) * deeps);
    }
    drop(1, WB_RIGHTS * RIGHT, (parts(most_rows, block_rows) - parts(rows, block_rows)) * parts(columns, block_columns) * deeps);
}
