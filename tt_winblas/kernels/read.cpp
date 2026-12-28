// SPDX-License-Identifier: Apache-2.0

// Brings tiles from interleaved tensors into circular buffers, for results (or lines) [start, start + n). A result has
// WB_TILES tiles in the matrix: 2 of UINT32 for a tile of FP64, 1 of FP32.
// WB_READ 0: whole rows of tiles of the matrix; 1: whole columns; 2: the tiles of each result and the tile of its row in
// the second tensor; 3: the same with the tile of its column; 4: the tile of each of WB_COUNT matrices, of which three
// lie one below the other in a tensor; 5: only the tiles of each result.
// Common args: the columns and rows of the result in tiles, then the addresses.

#include "api/dataflow/dataflow_api.h"

constexpr auto data_args = TensorAccessorArgs<1>();
constexpr uint32_t batch = get_compile_time_arg_val(0);
#ifndef WB_TILES
#define WB_TILES 2
#endif
#if WB_READ == 2 || WB_READ == 3
constexpr auto line_args = TensorAccessorArgs<data_args.next_compile_time_args_offset()>();
#endif

void kernel_main() {
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t columns = get_common_arg_val<uint32_t>(0);
    const uint32_t rows = get_common_arg_val<uint32_t>(1);
    const uint32_t size = get_tile_size(0);
#if WB_READ <= 1
    const auto data = TensorAccessor(data_args, get_common_arg_val<uint32_t>(2));
    const uint32_t length = WB_TILES * (WB_READ == 0 ? columns : rows);
    for (uint32_t line = start; line < start + n; ++line) {
        for (uint32_t k = 0; k < length; k += batch) {
            const uint32_t now = length - k < batch ? length - k : batch;
            cb_reserve_back(0, batch);
            const uint32_t to = get_write_ptr(0);
            for (uint32_t i = 0; i < now; ++i) {
                const uint32_t t = k + i;
                const uint32_t page = WB_READ == 0 ? line * length + t
                                                   : t / WB_TILES * WB_TILES * columns + WB_TILES * line + t % WB_TILES;
                noc_async_read_page(page, data, to + i * size);
            }
            noc_async_read_barrier();
            cb_push_back(0, batch);
        }
    }
#else
#if WB_READ == 5
    const auto data = TensorAccessor(data_args, get_common_arg_val<uint32_t>(2));
#elif WB_READ <= 3
    const uint32_t line_size = get_tile_size(1);
    const auto data = TensorAccessor(data_args, get_common_arg_val<uint32_t>(2));
    const auto lines_of = TensorAccessor(line_args, get_common_arg_val<uint32_t>(3));
#endif
    for (uint32_t k = 0; k < n; k += batch) {
        const uint32_t now = n - k < batch ? n - k : batch;
#if WB_READ == 4
        constexpr uint32_t each = WB_COUNT;
#else
        constexpr uint32_t each = WB_TILES;
#endif
        cb_reserve_back(0, batch * each);
        const uint32_t to = get_write_ptr(0);
#if WB_READ <= 3
        cb_reserve_back(1, batch);
        const uint32_t also = get_write_ptr(1);
#endif
        for (uint32_t i = 0; i < now; ++i) {
            const uint32_t result = start + k + i;
            [[maybe_unused]] const uint32_t row = result / columns;
            [[maybe_unused]] const uint32_t column = result % columns;
            const uint32_t page = result;
#if WB_READ == 4
            for (uint32_t j = 0; j < WB_COUNT; ++j) {
                const auto data = TensorAccessor(data_args, get_common_arg_val<uint32_t>(2 + j / 3));
                noc_async_read_page(j % 3 * rows * columns + page, data, to + (i * each + j) * size);
            }
#else
            for (uint32_t j = 0; j < WB_TILES; ++j) {
                noc_async_read_page(WB_TILES * page + j, data, to + (WB_TILES * i + j) * size);
            }
#if WB_READ <= 3
            noc_async_read_page(WB_READ == 2 ? row : column, lines_of, also + i * line_size);
#endif
#endif
        }
        noc_async_read_barrier();
        cb_push_back(0, batch * each);
#if WB_READ <= 3
        cb_push_back(1, batch);
#endif
    }
#endif
}
