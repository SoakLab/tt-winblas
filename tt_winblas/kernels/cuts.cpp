// SPDX-License-Identifier: Apache-2.0

// Cuts the lines of an FP32 matrix, its rows or with WB_RIGHT its columns, into BFP8a slices of 6 bits:
// x = slice 0 + slice 1 + ... A few cores, a team, share each line of tiles. Every one looks for the largest magnitudes in its
// part, all of them exchange what they found (team_write.cpp), and then each one cuts its part, which is still in SRAM.
//
// First the line gets a scale: the power of two that brings the largest magnitude of a row (column) of numbers into
// [2^14, 2^15). Its inverse, by which the result has to be multiplied, goes to circular buffer 27. Magnitudes below 2^-112
// count as 2^-112. If there are only zeros, the scale is 2^127; if a number is infinite or NaN, it is 2^-114.
//
// Of the right matrix, 16 columns are cut with one unit. If their sizes are about the same, a scale for each would only make that
// unit coarser for some of them: columns with 3.9 and 4.1 as their largest numbers would get scales that differ by a factor of 2.
// So a column takes the scale of the largest one of the 16 if it has at least half its size.
//
// The multiplier adds 16 products at a time and keeps 11 bits below the largest exponent among them, so these 16 must be whole
// multiples of one unit: a slice is a number from -32 to 32 times a power of two that is the same for the 16 numbers in a row
// of a face, or with WB_RIGHT, where a column of the face meets such a row, for the whole face. Then every product is at most
// 2^10 units and nothing is cut off. The unit of the next slice is 2^6 times smaller. The exponents of the numbers carry the
// slices' places: nothing has to be put back after a product.
//
// FP16, which the slices become in the multiplier, is exact from 2^-14 on; so the unit of the last of 4 slices is never smaller,
// and a number loses nothing above 2^-15, or 2^-29 of the largest one. WB_SLICES: how many. After them comes a tile with the
// sizes of the numbers: their magnitudes, divided by 2^14. It is 1 in rows (columns) of zeros, where nothing can go wrong, and
// 0 in those with an infinite number or NaN, which can't be cut.
//
// Common args, after those for Member (team.h): how many tiles come at once, and if they come once or twice (team_read.cpp).

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

static_assert(WB_SLICES <= 4, "there is no room for more, neither in FP16 nor in DST");

#ifdef TRISC_MATH
namespace ckernel::sfpu {

constexpr int LARGEST = 2 * TILE, GRID = 7 * TILE, SIZE = WB_SLICES * TILE;

// The largest of the 8 numbers in each row of a vector, in all of its columns
sfpi_inline sfpi::vFloat largest_of_row(sfpi::vFloat a) {
    for (int step = 1; step < 8; step *= 2) {  // compare with the neighbor 1, then 2, then 4 columns away
        sfpi::vFloat b = a;
        for (int i = 0; i < step; i++) {
            b = sfpi::subvec_shflror1(b);
        }
        a = sfpi::min_max(b, a).second;
    }
    return a;
}

#ifdef WB_RIGHT
// Vector i of the 8 that hold a group of columns: the even (group 0, 2) or odd ones of the left or right (2, 3) faces
constexpr int GROUPS = 4, EACH = 8;
constexpr int place(int group, int i) { return 8 * (group / 2) + group % 2 + 2 * (i % 4) + 16 * (i / 4); }

// The largest of the 4 numbers in each column of a vector, in all of its rows
sfpi_inline sfpi::vFloat largest_of_line(sfpi::vFloat a) {
    sfpi::vFloat b = 0.0f, c = 0.0f, d = 0.0f, e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);  // its four rows, each to the first row of a vector
    a = sfpi::min_max(b, a).second;
    c = sfpi::min_max(d, c).second;
    a = sfpi::min_max(c, a).second;
    b = a, c = a, d = a;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    return a;
}
#else
// Vector i of the 4 that hold a group of 4 rows: the even or odd columns of the left or right face
constexpr int GROUPS = 8, EACH = 4;
constexpr int place(int group, int i) { return 2 * (group % 4) + 16 * (group / 4) + i % 2 + 8 * (i / 2); }

sfpi_inline sfpi::vFloat largest_of_line(sfpi::vFloat a) { return largest_of_row(a); }
#endif

template <int G, int I = 0>
sfpi_inline void raise(sfpi::vFloat& largest) {
    if constexpr (I < EACH) {
        sfpi::vFloat x = magnitude(sfpi::dst_reg[place(G, I)]);
        largest = sfpi::min_max(x, largest).second;
        raise<G, I + 1>(largest);
    }
}

template <bool FIRST, int G = 0>
inline void take_in() {
    if constexpr (G < GROUPS) {
        sfpi::vFloat largest = 0.0f;
        if constexpr (!FIRST) {
            largest = sfpi::dst_reg[LARGEST + G];
        }
        raise<G>(largest);
        sfpi::dst_reg[LARGEST + G] = largest;
        take_in<FIRST, G + 1>();
    }
}

#ifdef WB_RIGHT
// Columns of at least half the size of the largest one among the 16 of a face are taken to be as large as that
template <int G = 0>
inline void even_out() {
    if constexpr (G < GROUPS) {
        for (int i = 0; i < 2; i++) {  // finding the largest of a line takes all registers
            sfpi::dst_reg[LARGEST + G + i] = largest_of_line(sfpi::vFloat(sfpi::dst_reg[LARGEST + G + i]));
        }
        sfpi::vFloat a = sfpi::dst_reg[LARGEST + G];
        sfpi::vFloat b = sfpi::dst_reg[LARGEST + G + 1];
        a = sfpi::min_max(b, a).second;
        sfpi::vFloat all = largest_of_row(a);
        for (int i = 0; i < 2; i++) {
            sfpi::vFloat own = sfpi::dst_reg[LARGEST + G + i];
            v_if(own >= all * 0.5f) { own = all; }
            v_endif;
            sfpi::dst_reg[LARGEST + G + i] = own;
        }
        even_out<G + 2>();
    }
}
#endif

// The same for what the cores of a team found: that of core i is in face i % 4 of tile i / 4.
template <bool FIRST, int G = 0>
inline void take_in_parts() {
    if constexpr (G < GROUPS) {
        sfpi::vFloat largest = 0.0f;
        if constexpr (!FIRST) {
            largest = sfpi::dst_reg[LARGEST + G];
        }
#pragma GCC unroll 4
        for (int face = 0; face < 4; face++) {
            largest = sfpi::min_max(sfpi::vFloat(sfpi::dst_reg[8 * face + G]), largest).second;
        }
        sfpi::dst_reg[LARGEST + G] = largest;
        take_in_parts<FIRST, G + 1>();
    }
}

template <int G = 0>
inline void finish() {
    if constexpr (G < GROUPS) {
        sfpi::vFloat a = sfpi::dst_reg[LARGEST + G];
#ifndef WB_RIGHT
        a = largest_of_line(a);
#endif
        sfpi::vInt power = sfpi::exexp(a);
        v_if(power < -112) { power = -112; }
        v_endif;
        sfpi::vFloat up = sfpi::setexp(sfpi::vFloat(1.0f), 127 + 14 - power);
        sfpi::vFloat down = sfpi::setexp(sfpi::vFloat(1.0f), power + 127 - 14);
        v_if(a == 0.0f) { up = 0x1p127f; }
        v_endif;
        for (int i = 0; i < EACH; i++) {
            sfpi::dst_reg[place(G, i)] = up;
            sfpi::dst_reg[place(G, i) + TILE] = down;
        }
        finish<G + 1>();
    }
}

inline void take_in_first() { take_in<true>(); }
inline void take_in_next() { take_in<false>(); }
inline void take_in_first_parts() { take_in_parts<true>(); }
inline void take_in_next_parts() { take_in_parts<false>(); }
inline void finish_all() {
#ifdef WB_RIGHT
    even_out();
#endif
    finish();
}

// 1.5 * 2^23 units, for the largest magnitude of 16 numbers: added to a number, it leaves no room for less than a unit.
sfpi_inline sfpi::vFloat grid_of(sfpi::vFloat largest) {
    sfpi::vInt e = sfpi::exexp(largest);
    v_if(e < 8) { e = 8; }  // unit 2^4, and 2^-14 three slices later
    v_endif;
    return sfpi::setexp(sfpi::vFloat(1.5f), e + (127 + 23 - 4));
}

inline void find_grids() {
#ifdef WB_RIGHT
    for (int face = 0; face < 4; face++) {
        sfpi::vFloat a = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[0]));
#pragma GCC unroll 8
        for (int i = 1; i < 8; i++) {
            sfpi::vFloat b = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[i]));
            a = sfpi::min_max(b, a).second;
        }
        a = largest_of_row(a);
        sfpi::vFloat b = 0.0f, c = 0.0f, d = 0.0f, e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);  // its four rows, each to the first row of a vector
        a = sfpi::min_max(b, a).second;
        c = sfpi::min_max(d, c).second;
        a = sfpi::min_max(c, a).second;
        b = a, c = a, d = a;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        a = grid_of(a);
#pragma GCC unroll 8
        for (int i = 0; i < 8; i++) {
            sfpi::dst_reg[GRID + i] = a;
        }
        sfpi::dst_reg += 3;  // 3 at most
        sfpi::dst_reg += 3;
        sfpi::dst_reg += 2;
    }
#else
    for (int row = 0; row < 16; row++) {
        sfpi::vFloat a = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[0]));
        sfpi::vFloat b = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[1]));
        a = sfpi::min_max(b, a).second;
        a = grid_of(largest_of_row(a));
        sfpi::dst_reg[GRID] = a;
        sfpi::dst_reg[GRID + 1] = a;
        sfpi::dst_reg += 2;
    }
#endif
}

template <int S = 0>
sfpi_inline void take(sfpi::vFloat x, sfpi::vFloat grid) {
    if constexpr (S < WB_SLICES) {
        sfpi::vFloat slice = x + grid;
        slice = slice - grid;
        sfpi::dst_reg[S * TILE] = slice;
        if constexpr (S + 1 < WB_SLICES) {
            take<S + 1>(x - slice, sfpi::addexp(grid, -6));
        }
    }
}

inline void scale() {
    for (int d = 0; d < 32; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat power = sfpi::dst_reg[TILE];
        sfpi::dst_reg[0] = x * power;
        sfpi::dst_reg++;
    }
}

inline void cut() {
    for (int d = 0; d < 32; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat size = sfpi::abs(x) * 0x1p-14f;
        sfpi::vFloat power = sfpi::dst_reg[TILE];
        v_if(power == 0x1p127f) { size = 1.0f; }
        v_elseif(power == 0x1p-114f) { size = 0.0f; }
        v_endif;
        sfpi::dst_reg[SIZE] = size;
        sfpi::vFloat grid = sfpi::dst_reg[GRID];
        take(x, grid);
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

#define WB_SFPU(function) \
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, function, 0, VectorMode::None)))

void kernel_main() {
    const Member member;
    const uint32_t lines = member.lines().count, count = member.part().count, team = member.team, parts = (team + 3) / 4;
    const bool leads = member.me == 0;
    const uint32_t batch = get_common_arg_val<uint32_t>(MEMBER);
    const bool twice = get_common_arg_val<uint32_t>(MEMBER + 1) == 2;
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    abs_tile_init();  // sets the vector unit up
    for (uint32_t line = 0; line < lines; ++line) {
        pack_reconfig_data_format(24);
        tile_regs_acquire();
        for (uint32_t k = 0; k < count; k += batch) {
            cb_wait_front(0, batch);
            for (uint32_t t = 0; t < batch && k + t < count; ++t) {
                copy_tile(0, t, 0);
                if (k + t == 0) {
                    WB_SFPU(take_in_first);
                } else {
                    WB_SFPU(take_in_next);
                }
            }
            if (twice) {
                cb_pop_front(0, batch);
            }
        }
        if (team > 1) {
            tile_regs_commit();
            cb_reserve_back(24, 1);
            tile_regs_wait();
            pack_tile(2, 24);
            tile_regs_release();
            cb_push_back(24, 1);
            tile_regs_acquire();
            cb_wait_front(25, parts);
            for (uint32_t i = 0; i < parts; ++i) {
                copy_tile(25, i, 0);
                if (i == 0) {
                    WB_SFPU(take_in_first_parts);
                } else {
                    WB_SFPU(take_in_next_parts);
                }
            }
            cb_pop_front(25, parts);
        }
        WB_SFPU(finish_all);
        tile_regs_commit();
        cb_reserve_back(26, 1);
        tile_regs_wait();
        pack_tile(0, 26);
        if (leads) {
            cb_reserve_back(27, 1);
            pack_tile(1, 27);
            cb_push_back(27, 1);
        }
        tile_regs_release();
        cb_push_back(26, 1);

        pack_slices(16);
        cb_wait_front(26, 1);
        for (uint32_t k = 0; k < count; k += batch) {
            cb_wait_front(0, batch);
            for (uint32_t t = 0; t < batch && k + t < count; ++t) {
                tile_regs_acquire();
                copy_tile(0, t, 0);
                copy_tile(26, 0, 1);
                WB_SFPU(scale);
                WB_SFPU(find_grids);
                WB_SFPU(cut);
                tile_regs_commit();
                cb_reserve_back(16, WB_SLICES + 1);
                tile_regs_wait();
                for (uint32_t i = 0; i < WB_SLICES + 1; ++i) {
                    pack_tile(i, 16);
                }
                tile_regs_release();
                cb_push_back(16, WB_SLICES + 1);
            }
            cb_pop_front(0, batch);
        }
        cb_pop_front(26, 1);
    }
}
