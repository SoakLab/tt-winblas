# SPDX-License-Identifier: Apache-2.0
"""Products of NumPy matrices of any size. What fits into the memory of the card goes there in one go. Otherwise the rows of
the left matrix and the columns of the right one are divided: each piece of the product is finished by the card, and nothing
has to be added up afterwards. The inner size is only divided if it is too long for the memory of the card; then the host
adds up the parts.

Sending takes about as long as multiplying. So one of the matrices, or as much of it as fits, stays on the card while the
other one passes by piece by piece. The host gathers the next piece and puts the last results in their places while the
card is busy, in memory that is used again and again: memory that is new to a program is slow the first time.

`kind` is _double, _single, _half or _half_exact. The mode (_modes.py) says which of them multiplies the pieces."""

import concurrent.futures
import ctypes
import dataclasses
import mmap
import sys

import numpy as np

import ttnn

from . import _double, _half, _half_exact, _host, _single
from ._modes import Again, Unsuitable, enough, smallest

_LARGEST = 8192  # rows or columns of a piece: beyond that a card doesn't get faster
_ROOM = 2**30  # bytes of a piece, of which the host keeps up to four
_THREADS = 4  # that copy on the host


@dataclasses.dataclass(frozen=True)
class Plan:
    rows: int  # of a piece of the left matrix
    columns: int  # of a piece of the right one
    keep: str  # the side that stays on the card
    together: int  # how many of its pieces do so at a time


def _tiles(rows, columns):
    return -(-rows // 32) * -(-columns // 32)


def _kind(mode):
    return _half if mode is _half.DIRECT else _double if mode.double else _single


def _sliced(mode):
    """Bytes of the slices of 32 by 32 numbers, on the left and on the right"""
    return mode.bytes("row"), mode.bytes("column")


def plan(mode, m, k, n, free, grid):
    """How to divide a product: the one that sends the least, and of those the one with the largest pieces. None if the
    inner size is too large for that."""
    best, kind = None, _kind(mode)
    size = 2 * _LARGEST
    while size > 32:
        size //= 2
        if size > 32 and 4 * kind.WORDS * size * k > _ROOM:
            continue
        # Pieces that give each row or column of cores the same number of tiles
        rows, columns = (max(32, size // (32 * g) * 32 * g) if size >= 32 * g else size for g in grid)
        rows, columns = min(rows, m), min(columns, n)
        ups, acrosses = -(-m // rows), -(-n // columns)
        # Two pieces of the matrix that passes by, one of them on arrival (as sent and in tiles), and the products
        left, right = (_tiles(size, k) * each for size, each in zip((rows, columns), _sliced(mode)))
        arrival = 2 * 4096 * kind.WORDS * _tiles(max(rows, columns), k)
        product = _tiles(rows, columns) * (kind.RESULT + 4096 * kind.WORDS)
        for keep, stays, passes, count, own, other in (
            ("left", left, right, ups, m, n),
            ("right", right, left, acrosses, n, m),
        ):
            together = min(count, (free - 2 * passes - arrival - product) // stays)
            if together < 1:
                continue
            sent = own + other * -(-count // together)
            if best is None or sent < best[0]:
                best = sent, Plan(rows, columns, keep, together)
    return best and best[1]


if sys.platform == "win32":
    _unlock = ctypes.WinDLL("kernel32").VirtualUnlock
    _unlock.argtypes = ctypes.c_void_p, ctypes.c_size_t
else:
    _unlock = None


def _let_go(x):
    """Windows keeps the pages of a mapped file in the memory of the program that touched them, and makes room by writing
    other memory to the disk. VirtualUnlock takes pages that are not locked out of it (and says that they weren't)."""
    whose = x
    while isinstance(whose, np.ndarray):
        whose = whose.base
    if _unlock and isinstance(whose, mmap.mmap) and x.size and min(x.strides) >= 0:
        _unlock(x.ctypes.data, sum((n - 1) * s for n, s in zip(x.shape, x.strides)) + x.itemsize)


class _Work:
    """Runs a function on parts of n lines, in the background"""

    def __init__(self):
        self._pool, self._jobs = concurrent.futures.ThreadPoolExecutor(_THREADS), []

    def start(self, n, function):
        step = -(-n // _THREADS)
        self._jobs += [self._pool.submit(function, slice(i, i + step)) for i in range(0, n, step)]

    def finish(self):
        """If all results are true"""
        jobs, self._jobs = self._jobs, []
        return all([job.result() for job in jobs])

    def close(self):
        self._pool.shutdown()


def _padded(n):
    return -(-n // 32) * 32


class _Pieces:
    """Sends pieces of a matrix, each gathered ahead of its turn"""

    def __init__(self, mode, matrix, places, is_left, d):
        self._mode, self._kind, self._d = mode, _kind(mode), d  # from _host.look()
        self._matrix, self._places, self._left = matrix, places, is_left
        longest = _padded(max(p.stop - p.start for p in places))
        inner = matrix.shape[1 if is_left else 0]
        # One is gathered while the other one is being sent
        self._rooms = [np.zeros(longest * _padded(inner), self._kind.DTYPE) for _ in range(min(2, len(places)))]
        self._work = _Work()

    def gather(self, i):
        place = self._places[i]
        x = self._matrix[place] if self._left else self._matrix[:, place]
        rows, columns = (_padded(n) for n in x.shape)
        self._now = self._rooms[i % 2][: rows * columns].reshape(rows, columns)
        _host.fill(self._now, *x.shape)
        to = self._now[: x.shape[0], : x.shape[1]]

        def copy(part):
            if self._d is None:
                np.copyto(to[part], x[part])
            elif self._left:
                np.ldexp(x[part], self._d, out=to[part])
            else:
                np.ldexp(x[part], -self._d[part, None], out=to[part])
            _let_go(x[part])
            return bool(np.isfinite(to[part].min()) and np.isfinite(to[part].max()))

        self._work.start(len(x), copy)

    def send(self, device):
        """The slices of the piece, and if all of its numbers are finite"""
        fine = self._work.finish()
        slices = self._kind.prepare(self._now, "row" if self._left else "column", device, self._mode)
        # What is sent has left its room once the card has done something with it.
        ttnn.synchronize_device(device)
        return slices, fine

    def close(self):
        """May be called again"""
        self._work.close()
        self._rooms = self._now = None


class _Results:
    """Fetches products and puts them where they belong, or with `adds` adds them to what is there"""

    def __init__(self, kind, out, adds):
        self._kind, self._out, self._adds = kind, out, adds
        self._rooms, self._next, self._work = {}, 0, [_Work(), _Work()]

    def fetch(self, product, left, right, rows, columns):
        lines = ttnn.to_layout(product, ttnn.ROW_MAJOR_LAYOUT)
        self._next ^= 1
        work = self._work[self._next]
        work.finish()
        key = tuple(lines.shape), self._next
        if key not in self._rooms:
            host = ttnn.allocate_tensor_on_host(lines.spec, lines.device())
            shard = host.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))
            self._rooms[key] = host, np.from_dlpack(shard).view(self._kind.DTYPE).reshape(key[0][0], -1)
        host, numbers = self._rooms[key]
        ttnn.copy_device_to_host_tensor(lines, host, blocking=True)
        to = self._out[rows, columns]
        wide = slice(to.shape[1])

        def put(part):
            part = slice(part.start, min(part.stop, len(to)))
            x = self._kind.undo(numbers[part, wide], left, right, part, wide)
            if self._adds:
                to[part] += x
            else:
                np.copyto(to[part], x)
            _let_go(to[part])
            return True

        work.start(len(to), put)
        for t in (lines, product):
            t.deallocate()

    def close(self):
        for w in self._work:
            w.finish()
            w.close()


def _piecewise(modes, a, b, p, device, out, adds, d):
    """a @ b to `out`, divided as plan `p` says. Raises Again or Unsuitable."""
    mode, kind = modes[0], _kind(modes[0])
    sliced = mode is not _half.DIRECT
    m, n = out.shape
    lefts = [slice(i, min(i + p.rows, m)) for i in range(0, m, p.rows)]
    rights = [slice(i, min(i + p.columns, n)) for i in range(0, n, p.columns)]
    left = p.keep == "left"
    staying, passing = (lefts, rights) if left else (rights, lefts)
    stay = _Pieces(mode, a if left else b, staying, left, d)
    pass_by = _Pieces(mode, b if left else a, passing, not left, d)
    results = _Results(kind, out, adds)
    here, now = [], None
    try:
        stay.gather(0)
        pass_by.gather(0)
        for start in range(0, len(staying), p.together):
            for i in range(start, min(start + p.together, len(staying))):
                here.append((staying[i], *stay.send(device)))
                if i + 1 < len(staying):
                    stay.gather(i + 1)
                else:
                    stay.close()
            for i, place in enumerate(passing):
                now, fine = pass_by.send(device)
                if i + 1 < len(passing) or start + p.together < len(staying):
                    pass_by.gather((i + 1) % len(passing))
                for where, slices, also_fine in here:
                    sides, target = ((slices, now), (where, place)) if left else ((now, slices), (place, where))
                    if fine and also_fine:
                        least = smallest(*sides) if sliced else None
                        product = kind.product(*sides)
                        if sliced and not enough(least, mode, a.shape[1]):
                            product.deallocate()
                            raise Again(modes[1:]) if modes[1:] else Unsuitable
                        results.fetch(product, *sides, *target)
                    else:  # The card can't cut infinite numbers and NaN.
                        x = _host.product(a[target[0]], b[:, target[1]])
                        out[target] = out[target] + x if adds else x
                now.deallocate()
                now = None
            for _, slices, _ in here:
                slices.deallocate()
            here = []
    finally:
        for slices in (*(h[1] for h in here), now):
            if slices:
                slices.deallocate()
        for worker in (stay, pass_by, results):
            worker.close()


def whole(kind, m, k, n):
    """Bytes that a product may take in one go"""
    return 4096 * kind.WORDS * (_tiles(m, k) + _tiles(k, n)) + kind.needed(m, k, n)


def _divided(modes, a, b, device, out, free, d):
    """a @ b to `out`, piece by piece. Raises Again or Unsuitable."""
    m, k, n = *a.shape, b.shape[1]
    grid = device.compute_with_storage_grid_size()
    inner = k
    while not (p := plan(modes[0], m, inner, n, free, (grid.y, grid.x))):
        if inner <= 32:
            raise MemoryError("the card has too little memory left")
        inner = -(-inner // 64) * 32
    sums = out
    if inner < k and out.dtype == np.float16:  # parts of the inner size are added up in FP32
        sums = np.empty(out.shape, np.float32)
        modes = _half_exact.decide(a, b) if modes[0] is _half.DIRECT else modes
    for i in range(0, k, inner):
        part = slice(i, i + inner)
        _piecewise(modes, a[:, part], b[part], p, device, sums, i > 0, None if d is None else d[part])
    if sums is not out:
        out[...] = sums


def _whole(kind, a, b, device):
    """a @ b in one go"""
    shape = a.shape[0], b.shape[1]
    way = _half if kind is _half_exact else kind  # there and back
    fine = [_host.finite(x) for x in (a, b)] if kind is _half else []
    room = way.room(shape, device)
    x, y = way.send(a, device), way.send(b, device)
    if not all([f() for f in fine]):
        kind = _half_exact
    product, rows, columns = kind.on_card(x, y, (*a.shape, b.shape[1]), own=True)
    out = way.receive(product, shape, room)
    product.deallocate()
    return _host.mend(out, a, b, rows, columns)


def _by_pc(a, b, out):
    """a @ b by the PC, to `out` if there is one"""
    result = _host.product(a, b)
    if out is None:
        return result
    out[...] = result
    return out


def matmul(kind, a, b, *, device, out=None, free=None, exact=False):
    """a @ b of two NumPy matrices, in the type of `kind`. `free`: how many bytes of the memory of the
    card to use; `exact`: for FP16, see _half.py"""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"cannot multiply matrices of shapes {a.shape} and {b.shape}")
    a, b = (x if x.dtype == kind.DTYPE else x.astype(kind.DTYPE) for x in (a, b))
    m, k, n = *a.shape, b.shape[1]
    if 0 in (m, k, n):
        out = np.empty((m, n), kind.DTYPE) if out is None else out
        out[...] = 0
        return out
    if kind is _half and exact:
        kind = _half_exact
    free = int(free or _host.free_memory(device))
    if whole(kind, m, k, n) <= free:
        try:
            result = _whole(kind, a, b, device)
        except MemoryError:
            pass  # A slower mode needs more
        except Unsuitable:
            return _by_pc(a, b, out)
        else:
            if out is None:
                return result
            out[...] = result
            return out
    if out is None:
        out = np.empty((m, n), kind.DTYPE)
    d = None if kind is _half else _host.look(a, b)[0]
    modes = kind.decide(a, b, d)
    while True:
        try:
            _divided(modes, a, b, device, out, free, d)
            return out
        except Again as again:
            modes = again.modes
        except Unsuitable:
            return _by_pc(a, b, out)
