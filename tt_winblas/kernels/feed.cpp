// SPDX-License-Identifier: Apache-2.0

// Brings the slices of the left matrix (circular buffer 0) or with WB_RIGHT of the right one (1) to a grid of cores. The
// first core of a row or column reads them from DRAM and sends them to the others: WB_SLICES of them, those that WB_WHICH
// names. With WB_RIGHT it also brings, if there are any (WB_POWERS), the powers of two for the product (2: rows, 3: columns)
// and writes the tiles of the product from buffer 16, whenever some are ready, so that the multiplier never waits for its
// next slices because of a result. The product can be WB_RESULTS matrices, which lie one below the other, or with WB_BESIDE the
// tiles of all of them side by side.
//
// A core makes `rows` by `columns` tiles of the product, in blocks of at most `block_rows` by `block_columns` tiles; for each
// block it gets the slices of its rows or columns, `block_inner` tiles of the inner size at a time. The last cores can have
// fewer blocks than the others (`most_rows`, `most_columns`: the most tiles that a core has). They take part in all transfers
// nevertheless: what is sent has to arrive at the same address everywhere. The multiplier drops what it doesn't need.
//
// With WB_LAST a second matrix goes the same way, one tile of it for each tile of the first: from circular buffer 4 on. With
// WB_CHECK the multiplier has one more tile in the end (17): its first 64 numbers go to 256 bytes of a buffer, core after core.
//
// Common args: what follows here in `Arg`; then where the columns and the rows of the grid are for the network.

enum Arg : uint32_t {
    // Of the matrix whose slices these are: the address, its inner size, where the part of it begins that this product takes, its
    // rows or if it is the right one its columns, and the first one of them for this product
    ADDRESS, LENGTH, START, LINES, FIRST,
    FIRST_OF_LEFT,                            // the first row of the left matrix for this product
    PRODUCT, PRODUCT_FIRST, PRODUCT_STRIDE,   // the product: the address, its first tile, and how many further the next row begins
    MORE, MORE_TOO,                           // the addresses of the powers of the rows and the columns, or that of the last bits
    LEAST,                                    // the address for the tile of WB_CHECK
    ALL_ROWS, ALL_COLUMNS, INNER,             // tiles of the product, and of the inner size for it
    BLOCK_ROWS, BLOCK_COLUMNS, BLOCK_INNER,
    MOST_ROWS, MOST_COLUMNS,
    ACROSS, DOWN,                             // the grid
    PLACES
};
FORCE_INLINE uint32_t arg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

constexpr auto slice_args = TensorAccessorArgs<0>();
#ifdef WB_RIGHT
constexpr auto product_args = TensorAccessorArgs<slice_args.next_compile_time_args_offset()>();
constexpr auto more_args = TensorAccessorArgs<product_args.next_compile_time_args_offset()>();
constexpr uint32_t BUFFER = 1, SEMAPHORES = 2;
#else
constexpr uint32_t BUFFER = 0, SEMAPHORES = 0;
#endif
constexpr uint8_t which[WB_SLICES] = {WB_WHICH};

uint32_t rows, columns, first_row, first_column, all_rows;  // of the product
uint32_t block_rows, block_columns, block_inner;

FORCE_INLINE uint32_t least(uint32_t a, uint32_t b) { return a < b ? a : b; }

#ifdef WB_RIGHT
struct Results {
    uint32_t row, column, r, c, matrix, left;  // all start as 0

    void write() {
        const auto product = TensorAccessor(product_args, arg(PRODUCT));
#ifdef WB_BESIDE
        const uint32_t line = (first_row + row + r) * arg(PRODUCT_STRIDE);
        const uint32_t page = (arg(PRODUCT_FIRST) + line + first_column + column + c) * WB_RESULTS + matrix;
#else
        const uint32_t line = (matrix * all_rows + first_row + row + r) * arg(PRODUCT_STRIDE);
        const uint32_t page = arg(PRODUCT_FIRST) + line + first_column + column + c;
#endif
        noc_async_write_page(page, product, get_read_ptr(16));
        noc_async_writes_flushed();
        cb_pop_front(16, 1);
        --left;
        if (++matrix < WB_RESULTS) {
            return;
        }
        matrix = 0;
        const uint32_t high = least(block_rows, rows - row);
        const uint32_t wide = least(block_columns, columns - column);
        if (++c == wide) {
            c = 0;
            if (++r == high) {
                r = 0;
                column += block_columns;
                if (column >= columns) {
                    column = 0;
                    row += block_rows;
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
    const uint32_t x = get_absolute_logical_x(), y = get_absolute_logical_y(), wide_grid = arg(ACROSS), high_grid = arg(DOWN);
    const uint32_t most_rows = arg(MOST_ROWS), most_columns = arg(MOST_COLUMNS);
    all_rows = arg(ALL_ROWS);
    first_row = y * most_rows;
    first_column = x * most_columns;
    rows = least(most_rows, all_rows - first_row);
    columns = least(most_columns, arg(ALL_COLUMNS) - first_column);
    block_rows = arg(BLOCK_ROWS);
    block_columns = arg(BLOCK_COLUMNS);
    block_inner = arg(BLOCK_INNER);
    const auto slices = TensorAccessor(slice_args, arg(ADDRESS));
    const uint32_t inner = arg(INNER), length = arg(LENGTH), start = arg(START), lines = arg(LINES), first = arg(FIRST);
    // The first core of the row (column) sends to the others. Reader kernels do that on the network that goes right and down, and
    // writer kernels, which have the right matrix, on the one that goes the other way: the last core comes first there.
    const auto to_core = [&](uint32_t column, uint32_t row, uint32_t address) {
        return get_noc_addr(arg(PLACES + column), arg(PLACES + wide_grid + row), address);
    };
#ifdef WB_RIGHT
    const uint32_t block_lines = block_columns;
    const bool sends = y == 0;
    const uint32_t others = high_grid - 1;
    const auto to_first = [&](uint32_t address) { return to_core(x, 0, address); };
    const uint32_t x0 = arg(PLACES + x), x1 = x0, y0 = arg(PLACES + wide_grid + others), y1 = arg(PLACES + wide_grid + least(1, others));
#else
    const uint32_t block_lines = block_rows;
    const bool sends = x == 0;
    const uint32_t others = wide_grid - 1;
    const auto to_first = [&](uint32_t address) { return to_core(0, y, address); };
    const uint32_t y0 = arg(PLACES + wide_grid + y), y1 = y0, x0 = arg(PLACES + least(1, others)), x1 = arg(PLACES + others);
#endif
    const uint32_t ready_at = get_semaphore(SEMAPHORES), sent_at = get_semaphore(SEMAPHORES + 1);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_at);
    volatile tt_l1_ptr uint32_t* sent = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sent_at);
    const uint64_t first_ready = sends ? 0 : to_first(ready_at);
    if (sends) {
        *sent = VALID;
    }
#ifdef WB_POWERS
    const auto row_powers = TensorAccessor(more_args, arg(MORE));
    const auto column_powers = TensorAccessor(more_args, arg(MORE_TOO));
    const uint32_t first_of_left = arg(FIRST_OF_LEFT);
    const uint32_t power_size = get_tile_size(2);
#endif
#ifdef WB_LAST
    const auto last = TensorAccessor(more_args, arg(MORE));
#endif
#ifdef WB_RIGHT
    results.left = WB_RESULTS * rows * columns;
    const uint32_t down = most_rows, across = columns;
#else
    const uint32_t down = rows, across = most_columns;
#endif
    for (uint32_t row = 0; row < down; row += block_rows) {
        for (uint32_t column = 0; column < across; column += block_columns) {
#ifndef WB_RIGHT
            const uint32_t high = least(block_rows, rows - row);
#else
            const uint32_t wide = least(block_columns, columns - column);
#endif
#ifdef WB_POWERS
            if (row < rows) {
                const uint32_t high = least(block_rows, rows - row);
                while (!cb_pages_reservable_at_back(2, block_rows) || !cb_pages_reservable_at_back(3, block_columns)) {
                    WB_LOOK();
                }
                cb_reserve_back(2, block_rows);
                cb_reserve_back(3, block_columns);
                for (uint32_t i = 0; i < high; ++i) {
                    noc_async_read_page(first_of_left + first_row + row + i, row_powers, get_write_ptr(2) + i * power_size);
                }
                for (uint32_t i = 0; i < wide; ++i) {
                    noc_async_read_page(first + first_column + column + i, column_powers, get_write_ptr(3) + i * power_size);
                }
                noc_async_read_barrier();
                cb_push_back(2, block_rows);
                cb_push_back(3, block_columns);
            }
#endif
            for (uint32_t k = 0; k < inner; k += block_inner) {
                const uint32_t deep = least(block_inner, inner - k);
                // Brings a block of the matrix behind `pages` to circular buffer `buffer`
                const auto bring = [&](const auto& pages, uint32_t buffer) {
                    const uint32_t tiles = WB_SLICES * block_lines * block_inner;
                    const uint32_t size = get_tile_size(buffer);
                    while (!cb_pages_reservable_at_back(buffer, tiles)) {
                        WB_LOOK();
                    }
                    cb_reserve_back(buffer, tiles);
                    const uint32_t to = get_write_ptr(buffer);
                    if (sends) {
                        for (uint32_t s = 0; s < WB_SLICES; ++s) {
#ifdef WB_RIGHT
                            for (uint32_t d = 0; d < deep; ++d) {
                                const uint32_t page = (which[s] * length + start + k + d) * lines + first + first_column + column;
                                for (uint32_t i = 0; i < wide; ++i) {
                                    noc_async_read_page(page + i, pages, to + ((s * block_inner + d) * block_lines + i) * size);
                                }
                            }
#else
                            for (uint32_t i = 0; i < high; ++i) {
                                const uint32_t page = (which[s] * lines + first + first_row + row + i) * length + start + k;
                                for (uint32_t d = 0; d < deep; ++d) {
                                    noc_async_read_page(page + d, pages, to + ((s * block_lines + i) * block_inner + d) * size);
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
                            noc_async_write_multicast(to, get_noc_multicast_addr(x0, y0, x1, y1, to), tiles * size, others, true);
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
                    cb_push_back(buffer, tiles);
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
#ifdef WB_CHECK
    cb_wait_front(17, 1);
    const uint32_t core = core_number(wide_grid);
    noc_async_write(get_read_ptr(17), TensorAccessor(product_args, arg(LEAST)).get_noc_addr(core / 16, core % 16 * 256), 256);
#endif
    noc_async_write_barrier();
#endif
    noc_async_atomic_barrier();
}
