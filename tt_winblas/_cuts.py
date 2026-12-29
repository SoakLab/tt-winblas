# SPDX-License-Identifier: Apache-2.0
"""Cuts FP32 matrices into slices. A few cores, a team, share each row of tiles of a left matrix and each column of a right one:
every core reads its part of the line once, the team exchanges the largest numbers that its cores found, and each one cuts the
part that it still has in SRAM. The two matrices of a product are cut at the same time, each by some of the teams."""

import ttnn

from . import _grid
from ._card import empty, source

_programs = {}
_MOST = 14  # cores in a team: each has a semaphore, and there are 16
_LINE = 2.0, 0.25  # what a line takes besides its tiles, and for each core of the team, in the time that a tile takes


def _parts(n, count):
    return -(-n // count)


def choose(lines, length, cores):
    """(the cores in a team, how many teams for each matrix) for matrices with so many `lines` of `length` tiles"""
    best = None
    for team in range(1, min(_MOST, length, cores) + 1):
        teams = cores // team
        if teams < len(lines):
            break
        own = [teams]
        if len(lines) == 2:
            first = max(1, min(teams - 1, round(teams * lines[0] / sum(lines))))
            own = min(([n, teams - n] for n in {max(1, first - 1), first, min(teams - 1, first + 1)}), key=lambda t: max(map(_parts, lines, t)))
        own = [min(n, t) for n, t in zip(lines, own)]
        cost = max(map(_parts, lines, own)) * (_parts(length, team) + _LINE[0] + (_LINE[1] * team if team > 1 else 0))
        if best is None or cost < best[0]:
            best = cost, team, own
    return best[1:]


def cut(matrices, count, team=None):
    """For each (tensor, "row" or "column") in `matrices`, whose lines have the same length, two tensors: its `count` slices and
    the sizes of its numbers, one below the other, and what the lines of a product have to be multiplied with"""
    device = matrices[0][0].device()
    shapes = [(x.padded_shape[-2] // 32, x.padded_shape[-1] // 32) for x, _ in matrices]
    outs, tensors = [], [x for x, _ in matrices]
    for (_, side), (rows, columns) in zip(matrices, shapes):
        slices = empty((32 * rows * (count + 1), 32 * columns), _grid.BFP8, device)
        powers = empty((32 * rows, 32) if side == "row" else (32, 32 * columns), ttnn.float32, device)
        outs.append((slices, powers))
        tensors += slices, powers
    key = device.id(), count, team, tuple((side, shape) for (_, side), shape in zip(matrices, shapes))
    if key not in _programs:
        _programs[key] = _program(device, matrices, shapes, outs, count, team, key)
    mesh_program, program, fixed = _programs[key]
    for i, ((x, _), (slices, powers), shape, (members, come)) in enumerate(zip(matrices, outs, shapes, fixed)):
        xs, ys = _grid.places(device)
        program.set_common_runtime_args(3 * i, [*members, *come, x.buffer_address(), 0, shape[1]])
        program.set_common_runtime_args(3 * i + 1, [*members, *shape, slices.buffer_address(), powers.buffer_address(), *xs, *ys])
    ttnn.generic_op(tensors, mesh_program)
    return outs


def _program(device, matrices, shapes, outs, count, team, key):
    grid = device.compute_with_storage_grid_size()
    lefts = [side == "row" for _, side in matrices]
    lines = [shape[0] if left else shape[1] for shape, left in zip(shapes, lefts)]
    length = shapes[0][1] if lefts[0] else shapes[0][0]
    if team is None:
        team, teams = choose(lines, length, grid.x * grid.y)
    else:
        team, teams = team
    most, parts, each = _parts(length, team), _parts(team, 4), count + 1
    room = _grid.room(device) - 4096 * (1 + 2 * parts + 1 + 2) - 4 * each * 1088
    ahead = min(2, room // (4096 * most))  # lines that a core has room for
    come = (most, 1) if ahead else (16, 2)  # tiles at once; not even one: they come twice
    everywhere = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])

    def buffer(index, dtype, tiles):
        page = ttnn.tile_size(dtype)
        kind = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)
        return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=everywhere, format_descriptors=[kind])

    cbs = [buffer(0, ttnn.float32, (ahead or 2) * come[0]), buffer(16, _grid.BFP8, 4 * each)]
    cbs += [buffer(24, ttnn.float32, 1), buffer(25, ttnn.float32, 2 * parts), buffer(26, ttnn.float32, 1), buffer(27, ttnn.float32, 2)]
    config = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, dst_full_sync_en=True)
    # Unpacked to DST, 32-bit values stay whole; by way of the source registers they would lose their last bits.
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for index in (0, 25, 26):
        modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config.unpack_to_dest_mode = modes
    kernels, fixed, before = [], [], 0  # cores that other teams have
    for (x, _), left, (slices, powers), n, own in zip(matrices, lefts, outs, lines, teams):
        members = [n, length, own, team, before, grid.x]  # kernels/team.h
        fixed.append((members, come))
        cores = _range(before, before + own * team - 1, grid.x)
        before += own * team
        defines = tuple(({} if left else {"WB_RIGHT": 1}).items())
        more = (("WB_SLICES", count), *defines)

        def kernel(name, defines, **rest):
            kind = ttnn.KernelDescriptor.SourceType.SOURCE_CODE
            return ttnn.KernelDescriptor(kernel_source=source(name, defines), source_type=kind, core_ranges=cores, **rest)

        args = [a for t in (slices, powers) for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        kernels += [
            kernel(
                "team_read",
                defines,
                compile_time_args=list(ttnn.TensorAccessorArgs(x).get_compile_time_args()),
                common_runtime_args=[0] * (len(members) + 5),
                config=ttnn.ReaderConfigDescriptor(),
            ),
            kernel(
                "team_write",
                more,
                compile_time_args=args,
                common_runtime_args=[0] * (len(members) + 4 + grid.x + grid.y),
                config=ttnn.WriterConfigDescriptor(),
            ),
            kernel("cuts", more, common_runtime_args=[*members, *come], config=config),
        ]
    semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=everywhere, initial_value=0) for i in range(team if team > 1 else 0)]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)
    program.custom_program_hash = hash(("tt_winblas cuts", key)) & (2**64 - 1)
    mesh_program = ttnn.MeshProgramDescriptor({ttnn.MeshCoordinateRange(device.shape): program})
    ((_, program),) = mesh_program
    return mesh_program, program, fixed


def _range(first, last, width):
    """The cores from number `first` to `last`, counted row by row"""
    ranges = []
    while first <= last:
        x, y = first % width, first // width
        if x == 0 and last - first + 1 >= width:
            rows = (last - first + 1) // width
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(width - 1, y + rows - 1)))
            first += rows * width
        else:
            end = min(width - 1, x + last - first)
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(end, y)))
            first += end - x + 1
    return ttnn.CoreRangeSet(ranges)
