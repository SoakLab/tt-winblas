# SPDX-License-Identifier: Apache-2.0
"""Runs the kernels of this package over the pages of interleaved tensors, split over all cores of a card."""

import functools
import pathlib

import ttnn

_KERNELS = pathlib.Path(__file__).parent / "kernels"
_HEADERS = "bits.h", "order.h", "fp64.h", "formats.h", "round.h"
_BUFFERS = 640 * 1024  # bytes of SRAM for the tiles that come in and go out, in every core
_programs = {}


@functools.cache
def source(name, defines):
    """A kernel's text with its constants and the headers in front"""
    text = "".join(f"#define {k} {v}\n" for k, v in defines)
    if name not in ("read", "write", "feed", "rows"):
        text += '#include "api/compute/compute_kernel_api.h"\n#include "api/compute/tile_move_copy.h"\n'
        text += "".join((_KERNELS / h).read_text("utf-8").replace("#pragma once\n", "") for h in _HEADERS)
    return text + (_KERNELS / f"{name}.cpp").read_text("utf-8")


def empty(shape, dtype, device):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )


def run(name, defines, inputs, outputs, size, units, *, each=(1, 0, 1), length=0, scratch=()):
    """Runs kernel `name` for units [0, units), spread over the cores.

    `inputs`: the tensors of circular buffer 0, all of one kind, then the ones of buffer 1. `size`: the columns and rows
    of the result in tiles. `each`: tiles in buffer 0, 1 and 16 for a unit. `length`: tiles of buffer 0 in a line, if
    the units are lines. `scratch`: (buffer, dtype, tiles) of the kernel's own buffers.
    """
    data, lines = inputs
    device = outputs[0].device()
    common = [*size, *(t.buffer_address() for t in (*data, *lines))]
    targets = [*size, *(t.buffer_address() for t in outputs)]
    tensors = [*data, *lines, *outputs]
    # Making a descriptor takes the host far longer than starting its program, so it is kept for tensors of the same kind.
    key = (name, tuple(defines.items()), device.id(), size, units, length, len(data), len(outputs))
    key += tuple((t.dtype, t.memory_config().buffer_type) for t in tensors)
    if key in _programs:
        mesh_program, program = _programs[key]
        program.set_common_runtime_args(0, common)
        program.set_common_runtime_args(1, targets)
        ttnn.generic_op(tensors, mesh_program)
        return outputs
    grid = device.compute_with_storage_grid_size()
    used = min(units, grid.x * grid.y)
    cores = ttnn.num_cores_to_corerangeset(used, grid, True)
    banks = device.dram_grid_size().x
    into, also, out = each
    bytes_in = into * ttnn.tile_size(data[0].dtype)
    bytes_out = out * ttnn.tile_size(outputs[0].dtype)
    if length:
        batch, write_batch = banks, 1
    else:
        batch = write_batch = max(1, min(banks, _BUFFERS // (2 * (bytes_in + bytes_out + also * 4096))))
    reader, writer, compute = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    start = 0
    for i in range(used):
        n = units // used + (i < units % used)
        x, y = i % grid.x, i // grid.x
        reader[x][y] = [start, n]
        writer[x][y] = [start, n]
        compute[x][y] = [n, length, -length % batch]
        start += n

    def buffer(index, dtype, tiles):
        page = ttnn.tile_size(dtype)
        return ttnn.CBDescriptor(
            total_size=tiles * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
        )

    cbs = [
        buffer(0, data[0].dtype, 2 * batch * into),
        buffer(16, outputs[0].dtype, 2 * write_batch * out),
        *(buffer(*s) for s in scratch),
    ]
    whole = {0: data[0].dtype, **{index: dtype for index, dtype, _ in scratch}}
    read_args = [batch, *ttnn.TensorAccessorArgs(data[0]).get_compile_time_args()]
    if lines:
        cbs.append(buffer(1, lines[0].dtype, 2 * batch * also))
        whole[1] = lines[0].dtype
        read_args += ttnn.TensorAccessorArgs(lines[0]).get_compile_time_args()
    write_args = [out, write_batch, *ttnn.TensorAccessorArgs(outputs[0]).get_compile_time_args()]
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, dst_full_sync_en=True
    )
    # Unpacked to DST, 32-bit values stay whole; by way of the source registers they would lose their last bits.
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for index, dtype in whole.items():
        if dtype in (ttnn.uint32, ttnn.float32):
            modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
    config.unpack_to_dest_mode = modes

    def kernel(name, wanted, **rest):
        chosen = tuple((k, v) for k, v in defines.items() if wanted is None or k in wanted)
        return ttnn.KernelDescriptor(
            kernel_source=source(name, chosen),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores,
            **rest,
        )

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "read",
                ("WB_READ", "WB_TILES", "WB_COUNT"),
                compile_time_args=read_args,
                runtime_args=reader,
                common_runtime_args=common,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            kernel(
                "write",
                ("WB_PAIRS", "WB_BELOW", "WB_UNSHUFFLE"),
                compile_time_args=write_args,
                runtime_args=writer,
                common_runtime_args=targets,
                config=ttnn.WriterConfigDescriptor(),
            ),
            kernel(name, None, runtime_args=compute, config=config),
        ],
        semaphores=[],
        cbs=cbs,
    )
    program.custom_program_hash = hash(("tt_winblas", key)) & (2**64 - 1)
    mesh_program = ttnn.MeshProgramDescriptor({ttnn.MeshCoordinateRange(device.shape): program})
    ((_, program),) = mesh_program
    _programs[key] = mesh_program, program
    ttnn.generic_op(tensors, mesh_program)
    return outputs
