# SPDX-License-Identifier: Apache-2.0
"""Matrices on their way between the PC and the card"""

import concurrent.futures

import numpy as np

import ttnn

pool = concurrent.futures.ThreadPoolExecutor(3)


def send(x, device):
    """The 32-bit words of an array on the card, in tiles. They go there as FP32, whatever they are: ttnn copies arrays of
    integers once more before it sends them, and no bit changes on the way."""
    x = np.require(x, None, ["C", "W"]).view(np.float32)
    return ttnn.to_layout(ttnn.Tensor(x, ttnn.float32, device=device, layout=ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)


_NONE = -(2**20)  # as an exponent: there is no number but 0


def _parts(n, count=4):
    step = -(-n // count)
    return [slice(i, i + step) for i in range(0, n, step)]


def _blocks(x):
    """Parts of the rows of x that fit into the cache of a processor core"""
    return _parts(len(x), max(1, -(-x.size * x.itemsize // 2**21)))


def _tops(x, axis):
    """The largest magnitude in each column (axis 0) or row (1) of x, infinite or NaN if there is such a number"""
    tops = [np.maximum(x[p].max(axis=axis), -x[p].min(axis=axis)) for p in _blocks(x)]
    return np.maximum.reduce(tops) if axis == 0 else np.concatenate(tops)


def exponents(tops):
    """0 where a number is infinite or NaN"""
    return np.where(tops == 0, _NONE, np.where(np.isfinite(tops), np.frexp(tops)[1], 0))


def _over(threads, function, x, axis, *more):
    """What `function` finds for each column (axis 0) or row (1) of x"""
    jobs = [threads.submit(function, x[p], axis, *(m if m.shape[0] == 1 else m[p] for m in more)) for p in _parts(len(x))]
    found = [job.result() for job in jobs]
    return np.maximum.reduce(found) if axis == 0 else np.concatenate(found)


def _relative(x, axis, outside):
    """Like _tops(), but exponents, less those in `outside` for the rows (columns)"""
    out = []
    for p in _blocks(x):
        away = outside if outside.shape[0] == 1 else outside[p]
        e = np.where((x[p] == 0) | (away == _NONE), _NONE, np.frexp(x[p])[1] - away)
        out.append(e.max(axis=axis))
    return np.maximum.reduce(out) if axis == 0 else np.concatenate(out)


def uneven(left, right):
    """If the columns of the left and the rows of the right matrix with these exponents differ much in size"""
    both = (left != _NONE) & (right != _NONE)
    if not both.any():
        return False
    largest = left[both | (right == _NONE)].max() + right[both | (left == _NONE)].max()
    return largest - (left + right)[both].max() >= 2


def inside(left, right):
    """The exponents d for look(), from the ones of the columns and rows"""
    both = (left != _NONE) & (right != _NONE)
    # A column that only meets zeros becomes 0 too, and a row likewise.
    return np.where(both, (right - left) // 2, np.where(right == _NONE, -(2**12), 2**12)).astype(np.int32)


def look(a, b):
    """The exponents d for which a * 2^d and 2^-d * b, column k of a against row k of b, are of one size: None if that makes
    no great difference. The product stays the same. And if all numbers are finite.

    What the card drops of a number is small next to the largest one of its row in a, or of its column in b. If column k of
    a is large and row k of b small, everything else in a would be measured against that column, though it has no greater
    part in the product. This is the inside scaling of G. Ballard, A. R. Benson, A. Druinsky, B. Lipshitz, O. Schwartz,
    "Improving the numerical stability of fast matrix multiplication", SIAM J. Matrix Anal. Appl. 37 (2016), 1382-1418.
    As there, the rows of a and the columns of b are brought to one size first (only to find d). After that no row or column
    gets larger by d, so that it never makes a result worse."""
    with np.errstate(invalid="ignore"), concurrent.futures.ThreadPoolExecutor(4) as threads:
        left, right = _over(threads, _tops, a, 0), _over(threads, _tops, b, 1)
        finite = bool(np.isfinite(left).all() and np.isfinite(right).all())
        if not uneven(exponents(left), exponents(right)):
            return None, finite
        rows, columns = _over(threads, _tops, a, 1), _over(threads, _tops, b, 0)
        rows, columns = (np.where(np.isfinite(x), exponents(x), _NONE) for x in (rows, columns))
        left = _over(threads, _relative, a, 0, rows[:, None])
        right = _over(threads, _relative, b, 1, columns[None])
    if not uneven(left, right):
        return None, finite
    return inside(left, right), finite


def padded(x, dtype):
    """x with zeros added, up to whole tiles"""
    m, n = x.shape
    if m % 32 == 0 and n % 32 == 0:
        return np.require(x, dtype, ["C", "W"])
    out = np.zeros((-(-m // 32) * 32, -(-n // 32) * 32), dtype)
    out[:m, :n] = x
    return out


def fill(x, m, n):
    """What padded() adds to a matrix of m by n numbers in x"""
    x[m:], x[:, n:] = 0, 0


def product(a, b):
    """a @ b by the PC. NumPy has a fast one for FP32 and FP64 only; FP16 numbers it adds up in FP32 too."""
    if a.dtype != np.float16:
        return a @ b
    return (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float16)


def finite(x):
    """Begins to look for infinite numbers and NaN in a matrix of FP16. What it returns, called, waits for the answer: True
    if there are none"""
    jobs = [pool.submit(lambda p: int((x[p].view(np.uint16) & 0x7FFF).max()) < 0x7C00, p) for p in _blocks(x)]
    return lambda: all([job.result() for job in jobs])


def mend(out, a, b, rows, columns):
    """Puts those rows and columns of a @ b in place that have infinite numbers or NaN in a or b: the card can't cut them.
    `rows`, `columns`: which these are, or None"""
    with np.errstate(all="ignore"):
        if rows is not None and rows.any():
            out[rows] = product(a[rows], b)
        if columns is not None and columns.any():
            out[:, columns] = product(a, b[:, columns])
    return out


def free_memory(device):
    """Bytes of the card's memory that can be used: a part is left alone, for what is lost between tensors"""
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    return int(0.95 * view.num_banks * view.largest_contiguous_bytes_free_per_bank)


def _allocate(shape, device, dtype):
    dram, kind = ttnn.DRAM_MEMORY_CONFIG, ttnn.uint16 if dtype == np.float16 else ttnn.float32
    host = ttnn.allocate_tensor_on_host(ttnn.Shape(shape), kind, ttnn.ROW_MAJOR_LAYOUT, device, dram)
    return host, np.from_dlpack(host.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0)))


class Room:
    """Memory of the PC for a result from the card. Windows gives a program its memory page by page, when it is first
    used, and that takes about as long as the transfer. So this is done beside sending the matrices."""

    def __init__(self, shape, device, dtype=np.float32):
        self._shape, self._dtype = shape, dtype
        self._job = pool.submit(_allocate, shape, device, dtype)

    def fetch(self, t):
        """The 32-bit words of an FP32 tensor, or the bits of FP16 in a UINT16 one, that has the shape given before"""
        host, memory = self._job.result()
        lines = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_device_to_host_tensor(lines, host, blocking=True)
        lines.deallocate()
        return memory.view(self._dtype).reshape(self._shape)
