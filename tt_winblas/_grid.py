# SPDX-License-Identifier: Apache-2.0
"""The products of two matrices cut into slices: every core of a grid gets the slices of its rows and its columns, multiplies
all pairs of them that matter and adds them up where they are, so a slice is stored and read once, however many pairs it
is in."""

import functools

import ttnn

from ._card import source

_programs = {}
# The names that tensors and buffers of BFP8a and FP16 go by, and the real ones: see kernels/formats.h
BFP8, FP16 = ttnn.bfloat8_b, ttnn.bfloat16
FORMATS = {BFP8: "Bfp8", FP16: "Float16"}
_AHEAD = 2  # blocks of slices that a core has room for


@functools.cache
def _room(device):
    """Bytes of SRAM for the buffers of a core"""
    free = ttnn.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
    return free - 32 * 1024


def _parts(n, count):
    return -(-n // count)


# Clock cycles, measured on a p150a with firmware 19.18
_CALL = 65  # to multiply up to 4 tiles at once: setting that up takes as long as 4 of them
_SUMS = 200  # to add up to 4 tiles of products to the sums in SRAM
_CHANGE = 400  # to change how many tiles are multiplied at once
_LEFT, _RIGHT = 120, 160  # to read a tile of a slice in BFP8a from DRAM and send it to the other cores


def choose(rows, columns, inner, bytes_, groups, room):
    """((rows, columns, inner size) in tiles of the blocks that a core with `rows` by `columns` tiles of the product works
    in, and if the tiles that it multiplies at once are one below the other). `bytes_`: what has to be brought for a tile of the left matrix
    and for one of the right; `groups`: how many pairs of slices in each"""
    best = None
    left_cost, right_cost = (c * n / ttnn.tile_size(BFP8) for c, n in zip((_LEFT, _RIGHT), bytes_))
    for high in sorted({_parts(rows, i) for i in range(1, rows + 1)}):
        for wide in sorted({_parts(columns, i) for i in range(1, columns + 1)}):
            left = room - 4096 * (len(groups) * high * wide + high + wide + 4)
            deep = min(inner, left // (_AHEAD * (bytes_[0] * high + bytes_[1] * wide)))
            if deep < 1:
                continue
            feeds = left_cost * high, right_cost * wide
            feed = max(feeds[0] * rows * _parts(columns, wide) // high, feeds[1] * columns * _parts(rows, high) // wide)
            feed *= inner
            for tall in (False, True):
                along, across, size = (rows, columns, high) if tall else (columns, rows, wide)
                full, rest = divmod(along, size)
                calls = across * (full * _parts(size, 4) + _parts(rest, 4))
                changes = sum(n > 4 and n % 4 > 0 for n in [size] * full + [rest]) * _parts(across, wide if tall else high)
                work = sum(groups) * inner * calls * _CALL
                work += _parts(inner, deep) * (len(groups) * calls * _SUMS + 2 * changes * _CHANGE)
                # Feeding goes on beside multiplying, but slows it down.
                cost = max(work + feed // 4, feed) + deep * max(feeds)
                if best is None or cost < best[0]:
                    best = cost, (high, wide, deep), tall
    if best is None:
        raise MemoryError("the matrices need more SRAM than a core has")
    return best[1:]


def multiply(left, right, powers, shape, groups, places=(), *, start=0, turned=False, half=False, last=None, block=None, tall=False):
    """`left`, `right`: tensors with the slices one below the other; `powers`: for the rows and for the columns, what a
    number of the product is multiplied with in the end, or nothing; `shape`: rows, inner size and columns in tiles;
    `groups`: the pairs of slices to multiply. The products of a group are added up in one FP32 number. If there are
    several groups, the sum of group i counts 2^places[i] times, the first ones the most, and the result is three FP32
    matrices to be added, one below the other. `start`: where the inner size of this product begins in that of the
    matrices, in tiles. `turned`: if columns are rows in the tiles of the right one. `half`: if the result, which
    needs `powers`, is rounded to FP16. `block` and `tall`: what choose() would return.

    `last`: for FP32 tensors with FP16 numbers, which are multiplied as they are (direct.cpp): a tensor with what the
    multiplier ignores of the right one. The result is rounded to FP16."""
    device, dtype, results = left.device(), left.dtype, 3 if places else 1
    rows, inner, columns = shape
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape((32 * rows * results, 32 * columns)),
        ttnn.float32,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    more = powers if last is None else [last]
    tensors = [left, right, *more, out]
    key = (device.id(), shape, tuple(map(tuple, groups)), tuple(places), dtype, len(powers), last is None, turned, half, block, tall)
    common = [rows, columns, left.padded_shape[-1] // 32, start]
    common = [[*common, *(t.buffer_address() for t in own)] for own in ((left,), (right, out, *more))]
    if key in _programs:
        mesh_program, program = _programs[key]
        for i, args in enumerate(common):
            program.set_common_runtime_args(i, args)
        ttnn.generic_op(tensors, mesh_program)
        return out

    which = [sorted({p[side] for pairs in groups for p in pairs}) for side in range(2)]
    slices = [len(w) for w in which]
    grid = device.compute_with_storage_grid_size()
    high, wide = _parts(rows, grid.y), _parts(columns, grid.x)
    down, across = _parts(rows, high), _parts(columns, wide)  # the cores that are used
    if block is None:
        needs = [n * ttnn.tile_size(dtype) for n in slices]
        work = [len(p) for p in groups]
        if last is not None:
            needs[1] += ttnn.tile_size(last.dtype)
            work = [4]  # times through the multiplier
        block, tall = choose(high, wide, inner, needs, work, _room(device))
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(across - 1, down - 1))])

    def at(x, y):
        c = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        return c.x, c.y

    feeds, compute = (ttnn.RuntimeArgs(), ttnn.RuntimeArgs()), ttnn.RuntimeArgs()
    for y in range(down):
        for x in range(across):
            mine = [y * high, min(high, rows - y * high), x * wide, min(wide, columns - x * wide)]
            # Reader kernels send on the network that goes right and down, writer kernels on the one that goes the other way
            for args, first, others, ends in (
                (feeds[0], (0, y), across - 1, ((min(1, across - 1), y), (across - 1, y))),
                (feeds[1], (x, 0), down - 1, ((x, down - 1), (x, min(1, down - 1)))),
            ):
                sends = (x, y) == first
                args[x][y] = [*mine, int(sends), others, *(at(*ends[0]) + at(*ends[1]) if sends else at(*first) + (0, 0))]
            compute[x][y] = [mine[1], mine[3]]

    def buffer(index, dtype, tiles):
        page = ttnn.tile_size(dtype)
        kind = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)
        return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=cores, format_descriptors=[kind])

    def kernel(name, defines, **rest):
        return ttnn.KernelDescriptor(
            kernel_source=source(name, tuple(defines.items())),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores,
            **rest,
        )

    def accessors(*wanted):
        return [a for t in wanted for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]

    defines = {"WB_ROWS": block[0], "WB_COLUMNS": block[1], "WB_INNER": block[2]}
    defines |= {"WB_MOST_ROWS": high, "WB_MOST_COLUMNS": wide, "WB_RESULTS": results}
    fed = [{"WB_SLICES": n, "WB_WHICH": ", ".join(map(str, w))} for n, w in zip(slices, which)]
    scaled = {"WB_POWERS": 1} if powers else {"WB_LAST": 1} if last is not None else {}
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for index in (2, 3, 24):
        modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True)
    config.unpack_to_dest_mode = modes
    ends = [(*p, int(p is pairs[-1])) for pairs in groups for p in pairs]
    places_of = ", ".join(f"{{{which[0].index(i)}, {which[1].index(j)}, {end}}}" for i, j, end in ends)
    pieces = {"WB_PAIRS": places_of, "WB_LEFTS": slices[0], "WB_RIGHTS": slices[1], "WB_FORMAT": FORMATS.get(dtype, "Float32")}
    pieces |= {"WB_TURNED": 1} if turned else {}
    pieces |= scaled | ({"WB_TALL": 1} if tall else {}) | ({"WB_HALF": 1} if half else {})
    pieces |= {"WB_PLACES": ", ".join(map(str, places))} if places else {}
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "feed",
                defines | fed[0],
                compile_time_args=[inner, *accessors(left)],
                runtime_args=feeds[0],
                common_runtime_args=common[0],
                config=ttnn.ReaderConfigDescriptor(),
            ),
            kernel(
                "feed",
                defines | fed[1] | scaled | {"WB_RIGHT": 1},
                compile_time_args=[inner, *accessors(right, out, *more[:1])],
                runtime_args=feeds[1],
                common_runtime_args=common[1],
                config=ttnn.WriterConfigDescriptor(),
            ),
            kernel("multiply" if last is None else "direct", defines | pieces, compile_time_args=[inner], runtime_args=compute, config=config),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(4)],
        cbs=[
            buffer(0, dtype, _AHEAD * slices[0] * block[0] * block[2]),
            buffer(1, dtype, _AHEAD * slices[1] * block[1] * block[2]),
            *(buffer(2 + i, ttnn.float32, block[i]) for i in range(len(powers))),
            *([] if last is None else [buffer(4, last.dtype, _AHEAD * block[1] * block[2])]),
            buffer(16, ttnn.float32, 4 * results),
            buffer(24, ttnn.float32, len(groups) * block[0] * block[1]),
        ],
    )
    program.custom_program_hash = hash(("tt_winblas grid", key)) & (2**64 - 1)
    mesh_program = ttnn.MeshProgramDescriptor({ttnn.MeshCoordinateRange(device.shape): program})
    ((_, program),) = mesh_program
    _programs[key] = mesh_program, program
    ttnn.generic_op(tensors, mesh_program)
    return out
