// SPDX-License-Identifier: Apache-2.0

// Brings tiles of matrices into circular buffers, for results (or lines) [start, start + n). A number has WB_TILES tiles in
// its matrix: 2 of 32-bit words for FP64, 1 for FP32.
// WB_READ 0: whole rows of tiles of the matrix; 1: whole columns; 2: the tiles of each result and the tile of its row in
// the lines; 3: the same with the tile of its column; 4: the tile of each of WB_COUNT matrices, of which three lie one below
// the other in a buffer; 5: only the tiles of each result; 6: the ones that a result has in the transposed matrix; 7: the tile
// of each of WB_COUNT matrices, which lie one below the other in a buffer, and then the tiles of each result in a second matrix.
// Common args: the columns and rows of the result in tiles; for each matrix its address, its first tile and how many tiles
// further its next row begins; the address of the lines.

#include "api/dataflow/dataflow_api.h"

constexpr auto data_args = TensorAccessorArgs<1>();
constexpr uint32_t batch = get_compile_time_arg_val(0);
#ifndef WB_TILES
#define WB_TILES 2
#endif
#if WB_READ == 2 || WB_READ == 3
constexpr auto line_args = TensorAccessorArgs<data_args.next_compile_time_args_offset()>();
#endif

struct Matrix {
    uint32_t address, first, stride;
    explicit Matrix(uint32_t i) :
        address(get_common_arg_val<uint32_t>(2 + 3 * i)),
        first(get_common_arg_val<uint32_t>(3 + 3 * i)),
        stride(get_common_arg_val<uint32_t>(4 + 3 * i)) {}
    uint32_t page(uint32_t row, uint32_t column) const { return WB_TILES * (first + row * stride + column); }
};

void kernel_main() {
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t columns = get_common_arg_val<uint32_t>(0);
    const uint32_t rows = get_common_arg_val<uint32_t>(1);
    const uint32_t size = get_tile_size(0);
#if WB_READ != 4
    const Matrix matrix(WB_READ == 7);
    const auto data = TensorAccessor(data_args, matrix.address);
#endif
#if WB_READ <= 1
    const uint32_t length = WB_TILES * (WB_READ == 0 ? columns : rows);
    for (uint32_t line = start; line < start + n; ++line) {
        for (uint32_t k = 0; k < length; k += batch) {
            const uint32_t now = length - k < batch ? length - k : batch;
            cb_reserve_back(0, batch);
            const uint32_t to = get_write_ptr(0);
            for (uint32_t i = 0; i < now; ++i) {
                const uint32_t t = (k + i) / WB_TILES;
                const uint32_t page = WB_READ == 0 ? matrix.page(line, t) : matrix.page(t, line);
                noc_async_read_page(page + (k + i) % WB_TILES, data, to + i * size);
            }
            noc_async_read_barrier();
            cb_push_back(0, batch);
        }
    }
#else
#if WB_READ <= 3
    const uint32_t line_size = get_tile_size(1);
    const auto lines_of = TensorAccessor(line_args, get_common_arg_val<uint32_t>(5));
#endif
    for (uint32_t k = 0; k < n; k += batch) {
        const uint32_t now = n - k < batch ? n - k : batch;
#if WB_READ == 4
        constexpr uint32_t each = WB_COUNT;
#elif WB_READ == 7
        constexpr uint32_t each = WB_COUNT + WB_TILES;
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
#if WB_READ == 4 || WB_READ == 7
            for (uint32_t j = 0; j < WB_COUNT; ++j) {
                const auto data = TensorAccessor(data_args, get_common_arg_val<uint32_t>(2 + 3 * (j / 3)));
                noc_async_read_page(j % 3 * rows * columns + result, data, to + (i * each + j) * size);
            }
#endif
#if WB_READ != 4
            for (uint32_t j = 0; j < WB_TILES; ++j) {
                const uint32_t page = WB_READ == 6 ? matrix.page(column, row) : matrix.page(row, column);
                noc_async_read_page(page + j, data, to + (i * each + (each - WB_TILES) + j) * size);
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
