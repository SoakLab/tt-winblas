// SPDX-License-Identifier: Apache-2.0

// For each row (or with WB_RIGHT each column) of tiles of an FP32 matrix two tiles, along each row (column) the same
// value: the power of two that brings its largest magnitude into [2^14, 2^15), and its inverse. Magnitudes below 2^-112
// count as 2^-112. If there are only zeros, the first one is 2^127; if a number is infinite or NaN, it is 2^-114.
//
// Of the right matrix, 16 columns are cut with one unit (slices.cpp). If their sizes are about the same, a scale for each
// would only make that unit coarser for some of them: columns with 3.9 and 4.1 as their largest numbers would get scales
// that differ by a factor of 2. So a column takes the scale of the largest one of the 16 if it has at least half its size.

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

constexpr int LARGEST = 2 * TILE;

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
inline void finish_all() {
#ifdef WB_RIGHT
    even_out();
#endif
    finish();
}

}  // namespace ckernel::sfpu
#endif

#define WB_SFPU(function) \
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, function, 0, VectorMode::None)))

void kernel_main() {
    const uint32_t lines = get_arg_val<uint32_t>(0);
    const uint32_t length = get_arg_val<uint32_t>(1);
    const uint32_t extra = get_arg_val<uint32_t>(2);  // tiles that only fill the reader's last batch
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    abs_tile_init();  // sets the vector unit up
    for (uint32_t line = 0; line < lines; ++line) {
        tile_regs_acquire();
        for (uint32_t t = 0; t < length; ++t) {
            cb_wait_front(0, 1);
            copy_tile(0, 0, 0);
            if (t == 0) {
                WB_SFPU(take_in_first);
            } else {
                WB_SFPU(take_in_next);
            }
            cb_pop_front(0, 1);
        }
        cb_wait_front(0, extra);
        cb_pop_front(0, extra);
        WB_SFPU(finish_all);
        tile_regs_commit();
        cb_reserve_back(16, 2);
        tile_regs_wait();
        pack_tile(0, 16);
        pack_tile(1, 16);
        tile_regs_release();
        cb_push_back(16, 2);
    }
}
