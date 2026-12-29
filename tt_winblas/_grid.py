# SPDX-License-Identifier: Apache-2.0
"""The products of two matrices cut into slices: every core of a grid gets the slices of its rows and its columns, multiplies
all pairs of them that matter and adds them up where they are, so a slice is stored and read once, however many pairs it
is in."""

import dataclasses
import functools

import ttnn

from ._card import source

_programs = {}
# The names that tensors and buffers of BFP8a and FP16 go by, and the real ones: see kernels/formats.h
BFP8, FP16 = ttnn.bfloat8_b, ttnn.bfloat16
FORMATS = {BFP8: "Bfp8", FP16: "Float16"}
_AHEAD = 2  # blocks of slices that a core has room for


@functools.cache
def room(device):
    """Bytes of SRAM for the buffers of a core"""
    free = ttnn.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
    return free - 32 * 1024


@functools.cache
def places(device):
    """Where the columns of the grid are for the network, and then its rows"""
    grid = device.compute_with_storage_grid_size()
    at = lambda x, y: device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
    return [at(x, 0).x for x in range(grid.x)], [at(0, y).y for y in range(grid.y)]


def _parts(n, count):
    return -(-n // count)


@dataclasses.dataclass
class Least:
    """The smallest number of |A||B| for enough(), still on the card: it is that of the first `count` numbers"""

    tensor: ttnn.Tensor
    count: int

    def get(self):
        return float(self.tensor.cpu().to_numpy().reshape(-1)[: self.count].min())


# Clock cycles, measured on a p150a with firmware 19.18
_CALL = 60  # to multiply up to 4 tiles at once: setting that up takes as long as 4 of them
_SUMS = 150  # to add up to 4 tiles of products to the sums in SRAM
_CHANGE = 600  # to change how many tiles are multiplied at once
_LEFT, _RIGHT = 160, 200  # to read a tile of a slice in BFP8a from DRAM and send it to the other cores


def choose(rows, columns, inner, bytes_, groups, free):
    """((rows, columns, inner size) in tiles of the blocks that a core with `rows` by `columns` tiles of the product works
    in, and if the tiles that it multiplies at once are one below the other). `bytes_`: what has to be brought for a tile of the left matrix
    and for one of the right; `groups`: how many pairs of slices in each; `free`: bytes for the buffers"""
    best = None
    left_cost, right_cost = (c * n / ttnn.tile_size(BFP8) for c, n in zip((_LEFT, _RIGHT), bytes_))
    for high in sorted({_parts(rows, i) for i in range(1, rows + 1)}):
        for wide in sorted({_parts(columns, i) for i in range(1, columns + 1)}):
            left = free - 4096 * (len(groups) * high * wide + high + wide + 6)
            deep = min(inner, left // (_AHEAD * (bytes_[0] * high + bytes_[1] * wide)))
            if deep < 1:
                continue
            blocks = _parts(rows, high) * _parts(columns, wide)
            feed = max(left_cost * high, right_cost * wide) * blocks * inner
            for tall in (False, True):
                along, across, size = (rows, columns, high) if tall else (columns, rows, wide)
                full, rest = divmod(along, size)
                calls = across * (full * _parts(size, 4) + _parts(rest, 4))
                changes = sum(n > 4 and n % 4 > 0 for n in [size] * full + [rest]) * _parts(across, wide if tall else high)
                work = sum(groups) * inner * calls * _CALL
                work += _parts(inner, deep) * (len(groups) * calls * _SUMS + 2 * changes * _CHANGE)
                # Feeding goes on beside multiplying, but slows it down, and one of them waits for the other's first block.
                cost = max(work + feed / 10, feed) + min(work, feed) / (blocks * _parts(inner, deep))
                if best is None or cost < best[0]:
                    best = cost, (high, wide, deep), tall
    if best is None:
        raise MemoryError("the matrices need more SRAM than a core has")
    return best[1:]


def multiply(left, right, powers, shape, groups, factors=(), *, start=0, turned=False, half=False, last=None, check=None, block=None, tall=False):
    """`left`, `right`: tensors with the slices one below the other; `powers`: for the rows and for the columns, what a
    number of the product is multiplied with in the end, or nothing; `shape`: rows, inner size and columns in tiles;
    `groups`: the pairs of slices to multiply. The products of a group are added up in one FP32 number. If there are
    several groups, the sum of group i counts 2^factors[i] times, the first ones the most, and the result is three FP32
    matrices to be added, one below the other. `start`: where the inner size of this product begins in that of the
    matrices, in tiles. `turned`: if columns are rows in the tiles of the right one. `half`: if the result, which
    needs `powers`, is rounded to FP16. `check`: the pair of tiles with the sizes of the numbers; then a Least is returned too.
    `block` and `tall`: what choose() would return.

    `last`: for FP32 tensors with FP16 numbers, which are multiplied as they are (direct.cpp): a tensor with what the
    multiplier ignores of the right one. The result is rounded to FP16."""
    device, dtype, results = left.device(), left.dtype, 3 if factors else 1
    rows, inner, columns = shape
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape((32 * rows * results, 32 * columns)),
        ttnn.float32,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    xs, ys = places(device)
    high, wide = _parts(rows, len(ys)), _parts(columns, len(xs))
    down, across = _parts(rows, high), _parts(columns, wide)  # the cores that are used
    more = powers if last is None else [last]
    tensors, least = [left, right, *more, out], None
    if check:
        lines = ttnn.Shape((_parts(down * across, 16), 1024))
        least = ttnn.allocate_tensor_on_device(lines, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
        tensors.insert(2, least)
        least = Least(least, 64 * down * across)
    key = (device.id(), shape, tuple(map(tuple, groups)), tuple(factors), dtype, len(powers), last is None, turned, half, check, block, tall)
    # What the kernels need in the order of kernels/feed.cpp; the matrices are whole tensors
    length, others = left.padded_shape[-1] // 32, [t.buffer_address() for t in more]
    own = [out.buffer_address(), 0, columns, *others, *[0] * (2 - len(others)), least.tensor.buffer_address() if check else 0]
    common = [[t.buffer_address(), length, start, n, 0, 0, *own] for t, n in ((left, rows), (right, columns))]
    if key in _programs:
        mesh_program, program, fixed = _programs[key]
        for i, args in enumerate(common):
            program.set_common_runtime_args(i, args + fixed)
        ttnn.generic_op(tensors, mesh_program)
        return (out, least) if check else out

    ends = [(*p, int(p is pairs[-1])) for pairs in groups for p in pairs] + ([(*check, 1)] if check else [])
    which = [sorted({p[side] for p in ends}) for side in range(2)]
    slices = [len(w) for w in which]
    if block is None:
        needs = [n * ttnn.tile_size(dtype) for n in slices]
        work = [len(p) for p in groups] + ([1] if check else [])
        if last is not None:
            needs[1] += ttnn.tile_size(last.dtype)
            work = [4]  # times through the multiplier
        block, tall = choose(high, wide, inner, needs, work, room(device))
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(across - 1, down - 1))])
    fixed = [rows, columns, inner, *block, high, wide, across, down, *xs[:across], *ys[:down]]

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

    fed = [{"WB_SLICES": n, "WB_WHICH": ", ".join(map(str, w)), "WB_RESULTS": results} for n, w in zip(slices, which)]
    scaled = {"WB_POWERS": 1} if powers else {"WB_LAST": 1} if last is not None else {}
    scaled |= {"WB_CHECK": 1} if check else {}
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for index in (2, 3, 24, 25):
        modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True)
    config.unpack_to_dest_mode = modes
    pairs = ", ".join(f"{{{which[0].index(i)}, {which[1].index(j)}, {end}}}" for i, j, end in ends)
    pieces = {"WB_PAIRS": pairs, "WB_LEFTS": slices[0], "WB_RIGHTS": slices[1], "WB_FORMAT": FORMATS.get(dtype, "Float32")}
    pieces |= {"WB_TURNED": 1} if turned else {}
    pieces |= scaled | ({"WB_HALF": 1} if half else {})
    pieces |= {"WB_PLACES": ", ".join(map(str, factors)), "WB_RESULTS": results} if factors else {}
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "feed",
                fed[0],
                compile_time_args=accessors(left),
                common_runtime_args=common[0] + fixed,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            kernel(
                "feed",
                fed[1] | scaled | {"WB_RIGHT": 1},
                compile_time_args=accessors(right, out, more[0] if more else out),
                common_runtime_args=common[1] + fixed,
                config=ttnn.WriterConfigDescriptor(),
            ),
            kernel(
                "multiply" if last is None else "direct",
                pieces,
                common_runtime_args=[rows, columns, high, wide, *block, inner, int(tall)],
                config=config,
            ),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(4)],
        cbs=[
            buffer(0, dtype, _AHEAD * slices[0] * block[0] * block[2]),
            buffer(1, dtype, _AHEAD * slices[1] * block[1] * block[2]),
            *(buffer(2 + i, ttnn.float32, block[i]) for i in range(len(powers))),
            *([] if last is None else [buffer(4, last.dtype, _AHEAD * block[1] * block[2])]),
            buffer(16, ttnn.float32, 4 * results),
            buffer(24, ttnn.float32, (len(groups) + bool(check)) * block[0] * block[1]),
            *(buffer(i, ttnn.float32, 1) for i in ((17, 25) if check else ())),
        ],
    )
    program.custom_program_hash = hash(("tt_winblas grid", key)) & (2**64 - 1)
    mesh_program = ttnn.MeshProgramDescriptor({ttnn.MeshCoordinateRange(device.shape): program})
    ((_, program),) = mesh_program
    _programs[key] = mesh_program, program, fixed
    ttnn.generic_op(tensors, mesh_program)
    return (out, least) if check else out
