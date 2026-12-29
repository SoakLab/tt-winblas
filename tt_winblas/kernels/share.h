#pragma once
// SPDX-License-Identifier: Apache-2.0

// What part of the work is a core's own. It finds that out from its place in the grid: with arguments that differ from core to core
// a program for 110 cores takes about 40 us longer to start, while those that are the same for all cores cost nothing.

struct Share {
    uint32_t first, count;
};

// Part i of n things that are divided among `parts`, the first ones getting one more if they don't come out even
inline Share share(uint32_t n, uint32_t parts, uint32_t i) {
    const uint32_t each = n / parts, more = n % parts;
    return {i * each + (i < more ? i : more), each + (i < more)};
}

// The number of this core in a grid with `width` columns, counted row by row
inline uint32_t core_number(uint32_t width) { return get_absolute_logical_y() * width + get_absolute_logical_x(); }

// For the kernels that run() starts: the first common arguments are the number of units, that of the cores among which they are
// divided, and the columns of the grid. OWN: how many arguments these are
constexpr uint32_t OWN = 3;
inline Share own_share() {
    return share(get_common_arg_val<uint32_t>(0), get_common_arg_val<uint32_t>(1), core_number(get_common_arg_val<uint32_t>(2)));
}
