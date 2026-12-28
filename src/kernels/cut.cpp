// SPDX-License-Identifier: Apache-2.0

// Cuts FP64 numbers into WB_SLICES slices of 6 bits with FP32 additions: x = slice 0 + slice 1 + ... The card has no FP64,
// so a number is first written as p + q + r, three floating-point numbers with 24, 23 and 6 of its 53 bits: this is exact.
//
// A slice is a multiple of a unit, from -32 to 32 times. The first unit comes from the largest magnitude of the row (or
// column) the number is in: it is the power of two of which that magnitude is 16 to 32 times. The next one is 2^6 times
// smaller, and so on. Adding 1.5 * 2^23 units leaves no room for less than a unit, so doing this and taking it off again
// rounds to a multiple. What is left is carried on in two numbers: Dekker's exact sum of two numbers puts them in order
// after each slice (T. J. Dekker, Numerische Mathematik 18 (1971), 224-242).
//
// Slices are kept as BFP8a (formats.h): the 16 numbers that share an exponent have the same unit, so nothing is lost. For
// that the tiles of a right matrix are turned, with WB_TURN: its columns become rows. The exponents have 5 bits, which is
// room for the size of the row. Only what is the same for all matrices is taken out: slice i is stored 2^(6 i + WB_SHIFT)
// times as large. So largest magnitudes from 2^(-10 - WB_SHIFT) to below 2^(15 - WB_SHIFT) are right; to smaller ones the
// first of these applies.
//
// After the slices comes one tile with the sizes of the numbers: |x| / 2^e, where 2^e is the power of two of the
// largest magnitude of the row (column), or 1 if there are only zeros: nothing can go wrong there. Then, with WB_WIDE,
// the wide slices 0 to WB_WIDE - 1: wide slice i is all that is left after slice i - 1, with 2 bits more than slice i.
//
// Circular buffers: 0 the UINT32 tiles, two a tile; 1 the largest magnitudes, as largest.cpp writes them; 2 room for p,
// q and r; 5 what is left after some slices; 16 the slices. The columns stay shuffled (bits.h), or with WB_UNSHUFFLE go
// back to their places: a matrix product with the tile in circular buffer 3, by way of buffer 4.

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"

#ifndef WB_WIDE
#define WB_WIDE 0
#endif
constexpr int SLICES = WB_SLICES, WIDE = WB_WIDE;
constexpr int ALL = WIDE > SLICES ? WIDE : SLICES;  // steps of the cutting
constexpr int OUTPUTS = SLICES + 1 + WIDE;
constexpr int FIRST = WIDE ? 2 : ALL > 10 ? 4 : 5;  // steps before what is left is put aside, the first time
constexpr int NEXT = WIDE ? 3 : 5;                  // and later
// The last bits are taken up as soon as there is room for them beside the others. In a number so small that nothing was
// taken off before, what is rounded off is below the last slice.
constexpr int LATE = WIDE ? 1 : ALL > 10 ? 3 : 2;
// After this step the first of the two numbers has all the bits that are still needed
constexpr int TIDY = WIDE ? ALL - 4 : ALL - 5;

constexpr int next(int first) {
    const int end = first + (first == 0 ? FIRST : NEXT);
    // A wide slice that would be left alone goes along with the ones before
    return end >= (WIDE ? ALL - 1 : ALL) ? ALL : end;
}

// Where in DST the outputs of a run that starts with step `first` go. In the first run DST 0 to 3 are x, the rest, the last
// bits and the largest magnitudes, later 0 to 2 are x, the rest and the largest magnitudes.
constexpr int slot(int first, int i, bool wide) {
    const int n = WIDE ? 2 * (i - first) + wide : i - first;
    if (first == 0) {
        return n < 4 ? 4 + n : 2;
    }
    if (i >= SLICES) {
        return 0;  // the last one: x is not needed any more
    }
    return n < 5 ? 3 + n : 2;
}
constexpr float power(int e) { return e == 0 ? 1.0f : e > 0 ? 2.0f * power(e - 1) : 0.5f * power(e + 1); }

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// The UINT32 tiles in DST 2 and 3; p, q and r to DST 5, 6 and 7. The bits of q and r are put behind a leading 1, which is
// taken off again. Below 2^-74 only p is needed: no unit is small enough for the rest.
template <int R = 0>
inline void split() {
    if constexpr (R < 8) {
        for (int i = 0; i < 4; i++) {
            sfpi::vUInt high = sfpi::dst_reg[at(2, raw_high(R), R)].mode<sfpi::DataLayout::U32>();
            sfpi::vInt e = sfpi::as<sfpi::vInt>((high >> 20) & 0x7FFu) - (1023 - 127);
            sfpi::vUInt one = (high >> 31) << 31;
            one = one | (sfpi::as<sfpi::vUInt>(e) << 23);  // 1.0 with the exponent and the sign of the number
            sfpi::vUInt low = sfpi::dst_reg[at(2, raw_low(R), R)].mode<sfpi::DataLayout::U32>();
            sfpi::vUInt bits = one | ((high & 0xFFFFFu) << 3) | (low >> 29);
            v_if(e <= 0) { bits = 0; }
            v_endif;
            sfpi::dst_reg[at(5, shuffled(R), R)].mode<sfpi::DataLayout::U32>() = bits;
            one = one - (23u << 23);
            bits = one | ((low >> 6) & 0x7FFFFFu);
            sfpi::vFloat q = sfpi::as<sfpi::vFloat>(bits) - sfpi::as<sfpi::vFloat>(one);
            one = one - (23u << 23);
            bits = one | ((low & 0x3Fu) << 17);
            sfpi::vFloat r = sfpi::as<sfpi::vFloat>(bits) - sfpi::as<sfpi::vFloat>(one);
            v_if(e < 53) {
                q = 0.0f;
                r = 0.0f;
            }
            v_endif;
            sfpi::dst_reg[at(6, shuffled(R), R)] = q;
            sfpi::dst_reg[at(7, shuffled(R), R)] = r;
            sfpi::dst_reg += 2;
        }
        split<R + 1>();
    }
}
inline void split_all() { split(); }

template <int BEGIN, int I, int END>
sfpi_inline void take(sfpi::vFloat& x, sfpi::vFloat& rest, sfpi::vFloat grid) {
    if constexpr (I < END) {
        if constexpr (I < WIDE) {
            sfpi::vFloat fine = sfpi::addexp(grid, -2);
            sfpi::vFloat wide = x + fine;
            wide = wide - fine;
            sfpi::dst_reg[slot(BEGIN, I, true) * TILE] = wide * power(6 * I + WB_SHIFT);
        }
        if constexpr (I < SLICES) {
            sfpi::vFloat slice = x + grid;
            slice = slice - grid;
            x = x - slice;
            sfpi::dst_reg[slot(BEGIN, I, false) * TILE] = slice * power(6 * I + WB_SHIFT);
            if constexpr (I == LATE) {
                rest = rest + sfpi::vFloat(sfpi::dst_reg[2 * TILE]);
            }
            if constexpr (I <= TIDY) {
                sfpi::vFloat sum = x + rest;
                sfpi::vFloat gone = sum - x;
                rest = rest - gone;
                x = sum;
            }
            take<BEGIN, I + 1, END>(x, rest, sfpi::addexp(grid, -6));
        }
    }
}

// The number is DST 0 + DST 1 (+ DST 2 in the first run), and what is left goes back to DST 0 and 1; the largest
// magnitudes are in DST 3, later in DST 2.
template <int BEGIN>
inline void take_some() {
    constexpr int END = next(BEGIN);
    for (int d = 0; d < 32; d++) {
        sfpi::vInt top = sfpi::dst_reg[(BEGIN == 0 ? 3 : 2) * TILE].mode<sfpi::DataLayout::I32>();
        sfpi::vInt e = (top >> 20) - 1023;
        v_if(e < -10 - WB_SHIFT) { e = -10 - WB_SHIFT; }
        v_endif;
        sfpi::vFloat x = sfpi::dst_reg[0];
        if constexpr (BEGIN == 0) {
            sfpi::vFloat size = sfpi::setexp(sfpi::vFloat(1.0f), 127 - e);
            size = size * sfpi::abs(x);
            v_if(top == 0) { size = 1.0f; }
            v_endif;
            sfpi::dst_reg[3 * TILE] = size;
        }
        sfpi::vFloat grid = sfpi::setexp(sfpi::vFloat(1.5f), e + (127 + 23 - 4 - 6 * BEGIN));
        sfpi::vFloat rest = sfpi::dst_reg[TILE];
        take<BEGIN, BEGIN, END>(x, rest, grid);
        if constexpr (END < ALL) {
            sfpi::dst_reg[0] = x;
            sfpi::dst_reg[TILE] = rest;
        }
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

#define WB_SFPU(function) \
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, function, 0, VectorMode::None)))

#ifdef WB_UNSHUFFLE
constexpr uint32_t OUT = 4;
#else
constexpr uint32_t OUT = 16;
#endif

template <int BEGIN>
ALWI void pack_some() {
    pack_slices(OUT);
    if constexpr (BEGIN == 0) {
        pack_tile<true>(3, OUT, SLICES);
    }
    for (int i = BEGIN; i < next(BEGIN); ++i) {
        if (i < SLICES) {
            pack_tile<true>(slot(BEGIN, i, false), OUT, i);
        }
        if (i < WIDE) {
            pack_tile<true>(slot(BEGIN, i, true), OUT, SLICES + 1 + i);
        }
    }
}

// The runs after the first one
template <int BEGIN>
ALWI void go_on() {
    if constexpr (BEGIN < ALL) {
        constexpr bool more = next(BEGIN) < ALL;
        cb_wait_front(5, 2);
        tile_regs_acquire();
        copy_tile(5, 0, 0);
        copy_tile(5, 1, 1);
        copy_tile(1, 0, 2);
        cb_pop_front(5, 2);
        MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, take_some, (BEGIN), 0, VectorMode::None)));
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (more) {
            cb_reserve_back(5, 2);
            pack_reconfig_data_format(5);
            pack_tile(0, 5);
            pack_tile(1, 5);
        }
        pack_some<BEGIN>();
        tile_regs_release();
        if constexpr (more) {
            cb_push_back(5, 2);
        }
        go_on<next(BEGIN)>();
    }
}

void kernel_main() {
    const uint32_t tiles = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 2);
#ifdef WB_UNSHUFFLE
    cb_wait_front(3, 1);
#endif
    for (uint32_t t = 0; t < tiles; ++t) {
        cb_wait_front(0, 2);
        copy_init(0);
        abs_tile_init();  // sets the vector unit up
        pack_reconfig_data_format(2);
        tile_regs_acquire();
        copy_tile(0, 0, 2);
        copy_tile(0, 1, 3);
        WB_SFPU(split_all);
#ifdef WB_TURN
        transpose_dest_init<true>();
        for (uint32_t i = 5; i < 8; ++i) {
            transpose_dest<true>(i);
        }
        abs_tile_init();
#endif
        tile_regs_commit();
        cb_reserve_back(2, 3);
        tile_regs_wait();
        pack_tile(5, 2);
        pack_tile(6, 2);
        pack_tile(7, 2);
        tile_regs_release();
        cb_push_back(2, 3);
        cb_pop_front(0, 2);

        cb_wait_front(2, 3);
        cb_wait_front(1, 1);
        cb_reserve_back(OUT, OUTPUTS);
        reconfig_data_format_srca(0, 2);
        copy_init(2);
        tile_regs_acquire();
        copy_tile(2, 0, 0);
        copy_tile(2, 1, 1);
        copy_tile(2, 2, 2);
        copy_tile(1, 0, 3);
        MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, take_some, (0), 0, VectorMode::None)));
        tile_regs_commit();
        cb_reserve_back(5, 2);
        tile_regs_wait();
        pack_reconfig_data_format(5);
        pack_tile(0, 5);
        pack_tile(1, 5);
        pack_some<0>();
        tile_regs_release();
        cb_push_back(5, 2);
        cb_pop_front(2, 3);

        go_on<next(0)>();
        cb_push_back(OUT, OUTPUTS);
        cb_pop_front(1, 1);
#ifdef WB_UNSHUFFLE
        cb_wait_front(4, OUTPUTS);
        unpack_slices(4, 3);
        matmul_init(4, 3);
        cb_reserve_back(16, OUTPUTS);
        for (uint32_t i = 0; i < OUTPUTS; ++i) {
            tile_regs_acquire();
            matmul_tiles(4, 3, i, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, 16);
            tile_regs_release();
        }
        cb_push_back(16, OUTPUTS);
        cb_pop_front(4, OUTPUTS);
        reconfig_data_format_srca(3, 0);
#else
        reconfig_data_format_srca(2, 0);
#endif
    }
}
