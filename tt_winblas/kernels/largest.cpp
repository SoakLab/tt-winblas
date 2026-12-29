// SPDX-License-Identifier: Apache-2.0

// The largest magnitude in every row of an FP64 matrix, or in every column with WB_COLUMNS, as the high word of an FP64
// number: a tile for each row (column) of tiles, with the word all along its row. For columns that is the row in which
// cut.cpp has them, with the columns of a shuffled tile (bits.h) turned into rows. The last bit of the word is 1 if there
// is a low word that is not 0: so the word is 0 only if the whole row is.

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_dest.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

constexpr int LARGEST = 2 * TILE;

#ifdef WB_COLUMNS
constexpr int GROUPS = 2;  // the halves of a face; the two faces side by side come from two UINT32 tiles
constexpr int RESULTS = 4;  // of both faces
constexpr int V = 8;
constexpr int source(int g, int i) { return 8 * g + 2 * (i % 4) + 16 * (i / 4) + 1; }
#else
constexpr int GROUPS = 8;  // 4 rows each
constexpr int RESULTS = GROUPS;
constexpr int V = 2;
constexpr int source(int g, int i) { return 16 * (g / 4) + 2 * (g % 4) + 8 * i + 1; }
#endif

sfpi_inline sfpi::vInt larger(sfpi::vInt a, sfpi::vInt b) {
    v_if(b > a) { a = b; }
    v_endif;
    return a;
}

template <int G, int I = 0>
sfpi_inline void raise(sfpi::vInt& largest) {
    if constexpr (I < V) {
        sfpi::vInt x = sfpi::dst_reg[source(G, I)].mode<sfpi::DataLayout::I32>();
        x = x & 0x7FFFFFFF;  // the high words of positive numbers compare as the numbers do
        sfpi::vInt low = sfpi::dst_reg[source(G, I) - 1].mode<sfpi::DataLayout::I32>();
        v_if(low != 0) { x = x | 1; }
        v_endif;
        largest = larger(largest, x);
        raise<G, I + 1>(largest);
    }
}

// Face is the half of the shuffled tile that the UINT32 tile in DST 0 belongs to
template <bool FIRST, int FACE, int G = 0>
sfpi_inline void take_in() {
    if constexpr (G < GROUPS) {
        sfpi::vInt largest = 0;
        if constexpr (!FIRST) {
            largest = sfpi::dst_reg[LARGEST + GROUPS * FACE + G].mode<sfpi::DataLayout::I32>();
        }
        raise<G>(largest);
        sfpi::dst_reg[LARGEST + GROUPS * FACE + G].mode<sfpi::DataLayout::I32>() = largest;
        take_in<FIRST, FACE, G + 1>();
    }
}

// As floating-point numbers, the words compare in the same way. All others are larger than infinite ones.
sfpi_inline sfpi::vFloat larger(sfpi::vFloat a, sfpi::vFloat b) { return sfpi::min_max(b, a).second; }

#ifdef WB_COLUMNS
template <int G = 0>
inline void finish() {
    if constexpr (G < RESULTS) {
        // The four rows of the vector become four vectors with the value in their first row, and back.
        sfpi::vFloat a = sfpi::as<sfpi::vFloat>(sfpi::vInt(sfpi::dst_reg[LARGEST + G].mode<sfpi::DataLayout::I32>()));
        sfpi::vFloat b = 0.0f, c = 0.0f, d = 0.0f, e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        a = larger(a, b);
        c = larger(c, d);
        a = larger(a, c);
        b = a, c = a, d = a;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        for (int i = 0; i < 4; i++) {
            sfpi::dst_reg[8 * (G / 2) + G % 2 + 2 * i].mode<sfpi::DataLayout::I32>() = sfpi::as<sfpi::vInt>(a);
            sfpi::dst_reg[8 * (G / 2) + G % 2 + 2 * i + 16].mode<sfpi::DataLayout::I32>() = sfpi::as<sfpi::vInt>(a);
        }
        finish<G + 1>();
    }
}
#else
template <int G = 0>
inline void finish() {
    if constexpr (G < RESULTS) {
        sfpi::vFloat largest = sfpi::as<sfpi::vFloat>(sfpi::vInt(sfpi::dst_reg[LARGEST + G].mode<sfpi::DataLayout::I32>()));
        for (int step = 1; step < 8; step *= 2) {  // compare with the neighbor 1, then 2, then 4 columns away
            sfpi::vFloat other = largest;
            for (int i = 0; i < step; i++) {
                other = sfpi::subvec_shflror1(other);
            }
            largest = larger(largest, other);
        }
        for (int i = 0; i < 4; i++) {
            sfpi::dst_reg[16 * (G / 4) + 2 * (G % 4) + i % 2 + 8 * (i / 2)].mode<sfpi::DataLayout::I32>() =
                sfpi::as<sfpi::vInt>(largest);
        }
        finish<G + 1>();
    }
}
#endif

inline void take_in_first_0() { take_in<true, 0>(); }
inline void take_in_first_1() { take_in<true, 1>(); }
inline void take_in_next_0() { take_in<false, 0>(); }
inline void take_in_next_1() { take_in<false, 1>(); }
inline void finish_all() { finish(); }

}  // namespace ckernel::sfpu
#endif

#define WB_SFPU(function) \
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, function, 0, VectorMode::None)))

void kernel_main() {
    const uint32_t lines = own_share().count;
    const uint32_t length = get_common_arg_val<uint32_t>(OWN);     // UINT32 tiles in a line
    const uint32_t extra = get_common_arg_val<uint32_t>(OWN + 1);   // tiles that only fill the reader's last batch
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    abs_tile_init();  // sets the vector unit up
    for (uint32_t line = 0; line < lines; ++line) {
        tile_regs_acquire();
        for (uint32_t t = 0; t < length; ++t) {
            cb_wait_front(0, 1);
            copy_tile(0, 0, 0);
#ifdef WB_COLUMNS
            if (t == 0) {
                WB_SFPU(take_in_first_0);
            } else if (t == 1) {
                WB_SFPU(take_in_first_1);
            } else if (t % 2 == 0) {
                WB_SFPU(take_in_next_0);
            } else {
                WB_SFPU(take_in_next_1);
            }
#else
            if (t == 0) {
                WB_SFPU(take_in_first_0);
            } else {
                WB_SFPU(take_in_next_0);
            }
#endif
            cb_pop_front(0, 1);
        }
        cb_wait_front(0, extra);
        cb_pop_front(0, extra);
        WB_SFPU(finish_all);
#ifdef WB_COLUMNS
        transpose_dest_init<true>();
        transpose_dest<true>(0);
        copy_init(0);
        abs_tile_init();
#endif
        tile_regs_commit();
        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
