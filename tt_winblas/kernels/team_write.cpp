// SPDX-License-Identifier: Apache-2.0

// For cuts.cpp: a team of cores (team.h) shares each line of a matrix. This kernel gives the largest numbers of the core's part
// (circular buffer 24) to the others of its team and theirs to the core (25), and writes the slices of the part (16) and the sizes
// of its numbers, WB_SLICES + 1 tiles for each one, as matrices that lie one below the other. The first core of a team also writes
// what the lines of a product have to be multiplied with in the end (27).
//
// A core sends its numbers for a line when it has those of all others for the line before. So these never write over numbers that
// somebody still needs, if there is room for two lines, and there is a semaphore for each sender.
//
// Common args, after those for Member: the rows and columns of the matrix in tiles; the addresses of the slices and of the powers;
// then where the columns and the rows of the grid are for the network.

constexpr auto slice_args = TensorAccessorArgs<0>();
constexpr auto power_args = TensorAccessorArgs<slice_args.next_compile_time_args_offset()>();
constexpr uint32_t EACH = WB_SLICES + 1;
constexpr uint32_t PART = 1024;  // bytes: the largest numbers are in the first face of a tile of FP32

void kernel_main() {
    const Member member;
    const auto [start, n] = member.lines();
    const auto [from, count] = member.part();
    const uint32_t team = member.team, me = member.me, parts = (team + 3) / 4;
    const uint32_t rows = get_common_arg_val<uint32_t>(MEMBER), columns = get_common_arg_val<uint32_t>(MEMBER + 1);
    const auto slices = TensorAccessor(slice_args, get_common_arg_val<uint32_t>(MEMBER + 2));
    const auto powers = TensorAccessor(power_args, get_common_arg_val<uint32_t>(MEMBER + 3));
    const uint32_t size = get_tile_size(16);
    uint32_t xs[16], ys[16];  // of the team
    for (uint32_t i = 0; i < team; ++i) {
        const uint32_t core = member.core - me + i;
        xs[i] = get_common_arg_val<uint32_t>(MEMBER + 4 + core % member.width);
        ys[i] = get_common_arg_val<uint32_t>(MEMBER + 4 + member.width + core / member.width);
    }
    const auto at = [&](uint32_t i, uint32_t address) { return get_noc_addr(xs[i], ys[i], address); };
    if (team > 1) {  // the tiles for both lines have more room than there are cores
        const uint32_t base = get_write_ptr(25);
        for (uint32_t half = 0; half < 2; ++half) {
            volatile tt_l1_ptr uint32_t* tiles = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + half * parts * 4 * PART);
            for (uint32_t i = team * PART / 4; i < parts * PART; ++i) {
                tiles[i] = 0;
            }
        }
    }
    for (uint32_t l = 0; l < n; ++l) {
        if (team > 1) {
            cb_reserve_back(25, parts);
            cb_wait_front(24, 1);
            const uint32_t mine = get_read_ptr(24), to = get_write_ptr(25) + me * PART;
            for (uint32_t i = 0; i < team; ++i) {
                noc_async_write(mine, at(i, to), PART);
            }
            noc_async_writes_flushed();
            for (uint32_t i = 0; i < team; ++i) {
                noc_semaphore_inc(at(i, get_semaphore(me)), 1);
            }
            for (uint32_t i = 0; i < team; ++i) {
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(i)), l + 1);
            }
            cb_pop_front(24, 1);
            cb_push_back(25, parts);
        }
        const uint32_t line = start + l;
        if (me == 0) {
            cb_wait_front(27, 1);
            noc_async_write_page(line, powers, get_read_ptr(27));
            noc_async_writes_flushed();
            cb_pop_front(27, 1);
        }
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t k = from + i;
            cb_wait_front(16, EACH);
            const uint32_t tiles = get_read_ptr(16);
            for (uint32_t s = 0; s < EACH; ++s) {
#ifdef WB_RIGHT
                const uint32_t page = (s * rows + k) * columns + line;
#else
                const uint32_t page = (s * rows + line) * columns + k;
#endif
                noc_async_write_page(page, slices, tiles + s * size);
            }
            noc_async_writes_flushed();
            cb_pop_front(16, EACH);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
