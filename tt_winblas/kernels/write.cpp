// SPDX-License-Identifier: Apache-2.0

// Writes the tiles of circular buffer 16, `count` for each result: to a matrix, `count` tiles a number (FP64 has two); with
// WB_BELOW to `count` matrices in one buffer that lie one below the other; or with WB_LINES to page i of `count` buffers for
// result i. With WB_UNSHUFFLE it first puts the tile that brings shuffled columns (bits.h) back to their places in circular
// buffer 3. With WB_COLLECT each core has one result for all its units: core i writes page i.
// Common args, after those for own_share(): the columns and rows of the matrix in tiles; for each buffer its address, the first tile and how many tiles
// further the next row begins.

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
#ifdef WB_COLLECT
    const uint32_t start = core_number(get_common_arg_val<uint32_t>(2)), n = 1;
#else
    const auto [start, n] = own_share();
#endif
    [[maybe_unused]] const uint32_t columns = get_common_arg_val<uint32_t>(OWN);
    [[maybe_unused]] const uint32_t rows = get_common_arg_val<uint32_t>(OWN + 1);
    const uint32_t size = get_tile_size(16);
    for (uint32_t k = 0; k < n; k += batch) {
        const uint32_t now = n - k < batch ? n - k : batch;
        for (uint32_t i = 0; i < now; ++i) {
            cb_wait_front(16, (i + 1) * count);
            const uint32_t from = get_read_ptr(16) + i * count * size;
            const uint32_t result = start + k + i;
            for (uint32_t j = 0; j < count; ++j) {
#ifdef WB_LINES
                const auto to = TensorAccessor(args, get_common_arg_val<uint32_t>(OWN + 2 + 3 * j));
                const uint32_t page = result;
#else
                const auto to = TensorAccessor(args, get_common_arg_val<uint32_t>(OWN + 2));
#ifdef WB_BELOW
                const uint32_t page = j * rows * columns + result;
#else
                const uint32_t tile = get_common_arg_val<uint32_t>(OWN + 3) + result / columns * get_common_arg_val<uint32_t>(OWN + 4);
                const uint32_t page = (tile + result % columns) * count + j;
#endif
#endif
                noc_async_write_page(page, to, from + j * size);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(16, now * count);
    }
    noc_async_write_barrier();
}
