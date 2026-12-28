// SPDX-License-Identifier: Apache-2.0

// Brings the slices of the left matrix (circular buffer 0) or with WB_RIGHT of the right one (1) to a grid of cores. The
// first core of a row or column reads them from DRAM and sends them to the others: WB_SLICES of them, those that WB_WHICH
// names. With WB_RIGHT it also brings, if there are any (WB_POWERS), the powers of two for the product (2: rows, 3: columns)
// and writes the tiles of the product from buffer 16, whenever some are ready, so that the multiplier never waits for its
// next slices because of a result. The product can be WB_RESULTS matrices, which lie one below the other.
// With WB_LAST a second matrix goes the same way, one tile of it for each tile of the first: from circular buffer 4 on.
//
// A core makes `rows` by `columns` tiles of the product, in blocks of at most WB_ROWS by WB_COLUMNS tiles; for each block
// it gets the slices of its rows or columns, WB_INNER tiles of the inner size at a time. The last cores can have fewer
// blocks than the others (WB_MOST_ROWS, WB_MOST_COLUMNS: the most tiles that a core has). They take part in all transfers
// nevertheless: what is sent has to arrive at the same address everywhere. The multiplier drops what it doesn't need.

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t inner = get_compile_time_arg_val(0);  // tiles of the inner size
constexpr auto slice_args = TensorAccessorArgs<1>();
#ifdef WB_RIGHT
constexpr auto product_args = TensorAccessorArgs<slice_args.next_compile_time_args_offset()>();
#ifdef WB_LAST
constexpr auto last_args = TensorAccessorArgs<product_args.next_compile_time_args_offset()>();
#endif
#ifdef WB_POWERS
constexpr auto power_args = TensorAccessorArgs<product_args.next_compile_time_args_offset()>();
#endif
constexpr uint32_t BUFFER = 1, LINES = WB_COLUMNS, SEMAPHORES = 2;
#else
constexpr uint32_t BUFFER = 0, LINES = WB_ROWS, SEMAPHORES = 0;
#endif
constexpr uint32_t TILES = WB_SLICES * LINES * WB_INNER;
constexpr uint8_t which[WB_SLICES] = {WB_WHICH};

uint32_t rows, columns, first_row, first_column, all_rows, all_columns;

#ifdef WB_RIGHT
struct Results {
    uint32_t row, column, r, c, matrix, left;  // all start as 0

    void write() {
        const auto product = TensorAccessor(product_args, get_common_arg_val<uint32_t>(5));
        const uint32_t page = (matrix * all_rows + first_row + row + r) * all_columns + first_column + column + c;
        noc_async_write_page(page, product, get_read_ptr(16));
        noc_async_writes_flushed();
        cb_pop_front(16, 1);
        --left;
        if (++matrix < WB_RESULTS) {
            return;
        }
        matrix = 0;
        const uint32_t high = rows - row < WB_ROWS ? rows - row : WB_ROWS;
        const uint32_t wide = columns - column < WB_COLUMNS ? columns - column : WB_COLUMNS;
        if (++c == wide) {
            c = 0;
            if (++r == high) {
                r = 0;
                column += WB_COLUMNS;
                if (column >= columns) {
                    column = 0;
                    row += WB_ROWS;
                }
            }
        }
    }
    void look() {
        if (left && cb_pages_available_at_front(16, 1)) {
            write();
        }
    }
} results;
#define WB_LOOK() results.look()
#else
#define WB_LOOK()
#endif

void kernel_main() {
    first_row = get_arg_val<uint32_t>(0);
    rows = get_arg_val<uint32_t>(1);
    first_column = get_arg_val<uint32_t>(2);
    columns = get_arg_val<uint32_t>(3);
    const bool sends = get_arg_val<uint32_t>(4);
    const uint32_t others = get_arg_val<uint32_t>(5);  // the cores that the first one sends to
    const uint32_t x0 = get_arg_val<uint32_t>(6), y0 = get_arg_val<uint32_t>(7);  // for the first one: its targets
    const uint32_t x1 = get_arg_val<uint32_t>(8), y1 = get_arg_val<uint32_t>(9);  // for the others: x0, y0 is the first
    all_rows = get_common_arg_val<uint32_t>(0);
    all_columns = get_common_arg_val<uint32_t>(1);
    const uint32_t length = get_common_arg_val<uint32_t>(2);  // the inner size of the matrices
    const uint32_t start = get_common_arg_val<uint32_t>(3);   // where the part of it begins that this product takes
    const auto slices = TensorAccessor(slice_args, get_common_arg_val<uint32_t>(4));
    const uint32_t ready_at = get_semaphore(SEMAPHORES), sent_at = get_semaphore(SEMAPHORES + 1);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_at);
    volatile tt_l1_ptr uint32_t* sent = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sent_at);
    const uint64_t first_ready = sends ? 0 : get_noc_addr(x0, y0, ready_at);
    if (sends) {
        *sent = VALID;
    }
#ifdef WB_LAST
    const auto last = TensorAccessor(last_args, get_common_arg_val<uint32_t>(6));
#endif
#ifdef WB_POWERS
    const auto row_powers = TensorAccessor(power_args, get_common_arg_val<uint32_t>(6));
    const auto column_powers = TensorAccessor(power_args, get_common_arg_val<uint32_t>(7));
    const uint32_t power_size = get_tile_size(2);
#endif
#ifdef WB_RIGHT
    results.left = WB_RESULTS * rows * columns;
    const uint32_t down = WB_MOST_ROWS, across = columns;
#else
    const uint32_t down = rows, across = WB_MOST_COLUMNS;
#endif
    for (uint32_t row = 0; row < down; row += WB_ROWS) {
        for (uint32_t column = 0; column < across; column += WB_COLUMNS) {
#ifndef WB_RIGHT
            const uint32_t high = rows - row < WB_ROWS ? rows - row : WB_ROWS;
#else
            const uint32_t wide = columns - column < WB_COLUMNS ? columns - column : WB_COLUMNS;
#endif
#ifdef WB_POWERS
            if (row < rows) {
                const uint32_t high = rows - row < WB_ROWS ? rows - row : WB_ROWS;
                while (!cb_pages_reservable_at_back(2, WB_ROWS) || !cb_pages_reservable_at_back(3, WB_COLUMNS)) {
                    WB_LOOK();
                }
                cb_reserve_back(2, WB_ROWS);
                cb_reserve_back(3, WB_COLUMNS);
                for (uint32_t i = 0; i < high; ++i) {
                    noc_async_read_page(first_row + row + i, row_powers, get_write_ptr(2) + i * power_size);
                }
                for (uint32_t i = 0; i < wide; ++i) {
                    noc_async_read_page(first_column + column + i, column_powers, get_write_ptr(3) + i * power_size);
                }
                noc_async_read_barrier();
                cb_push_back(2, WB_ROWS);
                cb_push_back(3, WB_COLUMNS);
            }
#endif
            for (uint32_t k = 0; k < inner; k += WB_INNER) {
                const uint32_t deep = inner - k < WB_INNER ? inner - k : WB_INNER;
                // Brings a block of the matrix behind `pages` to circular buffer `buffer`
                const auto bring = [&](const auto& pages, uint32_t buffer) {
                    const uint32_t size = get_tile_size(buffer);
                    while (!cb_pages_reservable_at_back(buffer, TILES)) {
                        WB_LOOK();
                    }
                    cb_reserve_back(buffer, TILES);
                    const uint32_t to = get_write_ptr(buffer);
                    if (sends) {
                        for (uint32_t s = 0; s < WB_SLICES; ++s) {
#ifdef WB_RIGHT
                            for (uint32_t d = 0; d < deep; ++d) {
                                const uint32_t page = (which[s] * length + start + k + d) * all_columns + first_column + column;
                                for (uint32_t i = 0; i < wide; ++i) {
                                    noc_async_read_page(page + i, pages, to + ((s * WB_INNER + d) * LINES + i) * size);
                                }
                            }
#else
                            for (uint32_t i = 0; i < high; ++i) {
                                const uint32_t page = (which[s] * all_rows + first_row + row + i) * length + start + k;
                                for (uint32_t d = 0; d < deep; ++d) {
                                    noc_async_read_page(page + d, pages, to + ((s * LINES + i) * WB_INNER + d) * size);
                                }
                            }
#endif
                        }
                        noc_async_read_barrier();
                        if (others) {
                            while (*ready != others) {
                                invalidate_l1_cache();
                                WB_LOOK();
                            }
                            *ready = 0;
                            noc_async_write_multicast(to, get_noc_multicast_addr(x0, y0, x1, y1, to), TILES * size, others, true);
                            noc_async_writes_flushed();
                            noc_semaphore_set_multicast(sent_at, get_noc_multicast_addr(x0, y0, x1, y1, sent_at), others);
                        }
                    } else {
                        *sent = INVALID;
                        noc_semaphore_inc(first_ready, 1);
                        while (*sent != VALID) {
                            invalidate_l1_cache();
                            WB_LOOK();
                        }
                    }
                    cb_push_back(buffer, TILES);
                };
                bring(slices, BUFFER);
#ifdef WB_LAST
                bring(last, 4);
#endif
            }
        }
    }
#ifdef WB_RIGHT
    while (results.left) {
        cb_wait_front(16, 1);
        results.write();
    }
    noc_async_write_barrier();
#endif
    noc_async_atomic_barrier();
}
