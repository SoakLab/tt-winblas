// SPDX-License-Identifier: Apache-2.0

// Brings lines of an FP32 matrix, its rows of tiles or with WB_RIGHT its columns, to circular buffer 0: of those that this core's
// team has (team.h), the part of the core. If it all fits (`passes` 1), it comes at once, else `batch` tiles at a time and twice:
// cuts.cpp needs them twice.
// Common args, after those for Member: `batch`, `passes`; the matrix: its address, its first tile and how many tiles further its next
// row begins.

constexpr auto matrix_args = TensorAccessorArgs<0>();

void kernel_main() {
    const Member member;
    const auto [start, n] = member.lines();
    const auto [from, count] = member.part();
    const uint32_t batch = get_common_arg_val<uint32_t>(MEMBER), passes = get_common_arg_val<uint32_t>(MEMBER + 1);
    const auto matrix = TensorAccessor(matrix_args, get_common_arg_val<uint32_t>(MEMBER + 2));
    const uint32_t first = get_common_arg_val<uint32_t>(MEMBER + 3), stride = get_common_arg_val<uint32_t>(MEMBER + 4);
    const uint32_t size = get_tile_size(0);
    for (uint32_t line = start; line < start + n; ++line) {
        for (uint32_t pass = 0; pass < passes; ++pass) {
            for (uint32_t k = 0; k < count; k += batch) {
                const uint32_t now = count - k < batch ? count - k : batch;
                cb_reserve_back(0, batch);
                const uint32_t to = get_write_ptr(0);
                for (uint32_t i = 0; i < now; ++i) {
                    const uint32_t tile = from + k + i;
#ifdef WB_RIGHT
                    const uint32_t page = first + tile * stride + line;
#else
                    const uint32_t page = first + line * stride + tile;
#endif
                    noc_async_read_page(page, matrix, to + i * size);
                }
                noc_async_read_barrier();
                cb_push_back(0, batch);
            }
        }
    }
}
