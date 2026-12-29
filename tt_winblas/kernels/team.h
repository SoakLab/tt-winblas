#pragma once
// SPDX-License-Identifier: Apache-2.0

// Lines of tiles, the rows or the columns of a matrix, are divided among teams of cores, and each line among the cores of its team.
// They are the cores from number `before` on, counted row by row. For this core, from the first common arguments: `lines`, how many
// tiles each has, how many teams there are, the cores in each, `before`, and the columns of the grid. MEMBER: how many arguments these are
constexpr uint32_t MEMBER = 6;
struct Member {
    uint32_t team = get_common_arg_val<uint32_t>(3), width = get_common_arg_val<uint32_t>(5);
    uint32_t core = core_number(width), number = core - get_common_arg_val<uint32_t>(4);
    uint32_t me = number % team;  // which one of its team this core is

    Share lines() const { return share(get_common_arg_val<uint32_t>(0), get_common_arg_val<uint32_t>(2), number / team); }
    Share part() const { return share(get_common_arg_val<uint32_t>(1), team, me); }
};
