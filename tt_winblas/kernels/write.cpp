// SPDX-License-Identifier: Apache-2.0

// Writes the tiles of circular buffer 16, `count` for each result: to the same page of `count` tensors, with WB_PAIRS to
// neighboring pages of one tensor, or with WB_BELOW to `count` matrices in one tensor that lie one below the other. With
// WB_UNSHUFFLE it first puts the tile that brings shuffled columns (bits.h) back to their places in circular buffer 3.
// Common args: the columns and rows of the matrix in tiles, then the addresses.

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t count = get_compile_time_arg_val(0);
constexpr uint32_t batch = get_compile_time_arg_val(1);
constexpr auto args = TensorAccessorArgs<2>();

void kernel_main() {
#ifdef WB_UNSHUFFLE
    cb_reserve_back(3, 1);
    // BFP8a: first the exponents of the 64 rows of 16 numbers, then the numbers
    volatile tt_l1_ptr uint8_t* tile = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(get_write_ptr(3));
    for (uint32_t i = 0; i < 64 + 1024; ++i) {
        tile[i] = i < 64 ? 15 : 0;
    }
    for (uint32_t face = 0; face < 4; face += 3) {
        for (uint32_t from = 0; from < 16; ++from) {
            tile[64 + 256 * face + 16 * from + 8 * (from % 2) + from / 2] = 0x40;  // 1.0
        }
    }
    cb_push_back(3, 1);
#endif
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    [[maybe_unused]] const uint32_t columns = get_common_arg_val<uint32_t>(0);
    [[maybe_unused]] const uint32_t rows = get_common_arg_val<uint32_t>(1);
    const uint32_t size = get_tile_size(16);
    for (uint32_t k = 0; k < n; k += batch) {
        const uint32_t now = n - k < batch ? n - k : batch;
        for (uint32_t i = 0; i < now; ++i) {
            cb_wait_front(16, (i + 1) * count);
            const uint32_t from = get_read_ptr(16) + i * count * size;
            const uint32_t page = start + k + i;
            for (uint32_t j = 0; j < count; ++j) {
#if defined(WB_PAIRS) || defined(WB_BELOW)
                const auto to = TensorAccessor(args, get_common_arg_val<uint32_t>(2));
#ifdef WB_PAIRS
                noc_async_write_page(page * count + j, to, from + j * size);
#else
                noc_async_write_page(j * rows * columns + page, to, from + j * size);
#endif
#else
                const auto to = TensorAccessor(args, get_common_arg_val<uint32_t>(2 + j));
                noc_async_write_page(page, to, from + j * size);
#endif
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(16, now * count);
    }
    noc_async_write_barrier();
}
