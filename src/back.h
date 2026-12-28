// SPDX-License-Identifier: Apache-2.0
// Products of many reflections with a matrix that stays in the memory of the card: the way back from the eigenvectors of a small
// problem to the ones of the first matrix
#pragma once

#include "bands.h"
#include "keep.h"

namespace winblas {

constexpr Int CARD = 1024;  // the smallest matrix that stays in the memory of the card

// Sends columns of z: they become the rows of `kept`.
template <typename T>
bool send_columns(Int rows, Int columns, const T* z, Int ldz, Kept& kept) {
    return try_card([&] {
        const Int high = tiles(rows), wide = tiles(columns);
        if (4.5 * sizeof(T) * 1024 * high * wide > double(card::free_memory())) {
            throw Refused("there is no room for the matrix on the card");
        }
        kept.m = Real<T>::allocate(wide, high);
        host::send<T>({z, size_t(columns), size_t(rows), size_t(ldz)}, kept.m);
        return true;
    });
}
template <typename T>
bool fetch_columns(const Kept& kept, Int rows, Int columns, T* z, Int ldz) {
    return try_card([&] {
        host::fetch<T>(kept.m, {z, size_t(columns), size_t(rows), size_t(ldz)}, 1, 0);
        return true;
    });
}

// z = q z for the product q of all reflections of the sweeps, as squares that the PC makes of them. They leave the first row of
// z as it is, so it stays away: `kept` gets z^T without its first column, or has it already.
template <typename T>
bool sweeps_on_card(const Reflections<T>& q, Int columns, const T* z, Int ldz, Kept& kept) {
    const Int side = 512, rows = q.n - 1, n = q.n;
    if (!kept.m.rows && !send_columns<T>(rows, columns, z + 1, ldz, kept)) {
        return false;
    }
    const Int wide = kept.m.rows;
    // Squares in the order in which they are applied, some of them at a time: the PC makes the next ones meanwhile.
    struct Square {
        Int group, part, rows;
    };
    std::vector<Square> all;
    for (Int group = (n - 2) / side; group >= 0; --group) {
        for (Int part = 0; (group + part) * side < rows; ++part) {
            all.push_back({group, part, std::min(2 * side, rows - (group + part) * side)});
        }
    }
    const size_t together = 2 * host::threads(), size = size_t(2 * side) * (2 * side);
    const auto memory = room_for<T>(size, 2 * together);
    if (!memory) {
        return false;
    }
    const OneThread one;
    host::Work work;
    const auto begin = [&](size_t first) {
        work = host::Work(first < all.size() ? std::min(together, all.size() - first) : 0, [&, first](size_t i) {
            const Square& s = all[first + i];
            square_of<T>(q, side, s.group, s.part, s.rows, memory.get() + (first + i) % (2 * together) * size, 2 * side);
        });
    };
    begin(0);
    for (size_t first = 0; first < all.size(); first += together) {
        work.wait();
        begin(first + together);
        for (size_t i = first; i < std::min(all.size(), first + together); ++i) {
            const Square& s = all[i];
            if (!try_card([&] {
                    const Int count = tiles(s.rows);
                    const Matrix u = Real<T>::allocate(count, count);
                    const Matrix part = kept.m.part(0, (s.group + s.part) * side / 32, wide, count);
                    T* const from = memory.get() + i % (2 * together) * size;
                    host::send<T>({from, size_t(s.rows), size_t(s.rows), size_t(2 * side)}, u);
                    Real<T>::multiply(Real<T>::cut(part, Side::ROW), Real<T>::cut(u, Side::COLUMN), part);
                    return true;
                })) {
                return false;
            }
        }
    }
    return true;
}

// z = (1 - tau v v^H) ... z for `count` reflections in the columns of v0, below its diagonal: the first one begins at row
// `offset` of z. kept: z^T, which has `rows` columns
template <typename T>
bool blocks_on_card(Int rows, Int offset, Int count, const T* v0, Int lda, const T* tau, const Kept& kept) {
    const Int high = kept.m.columns, wide = kept.m.rows, step = std::max<Int>(16, (high + 7) / 8), room = 32 * high;
    const auto t = room_for<T>(WIDE, WIDE), v = room_for<T>(room, WIDE), vt = room_for<T>(room, WIDE);
    if (!t || !v || !vt) {
        return false;
    }
    return over_blocks(count, false, [&](Int first, Int k) {
        const Int row = offset + first, m = rows - row, left = high - row / 32;
        const Int size = std::min(high, (left + step - 1) / step * step), zeros = row - 32 * (high - size), length = 32 * size;
        const T* const from = at(v0, lda, first, first);
        triangle_of<T>(m, k, from, lda, tau + first, t.get(), WIDE);
        over_columns(k, [&](Int i) {
            T* const to = at(v.get(), length, 0, i);
            std::fill(to, to + zeros + i, T(0));
            to[zeros + i] = 1;
            std::copy(at(from, lda, i + 1, i), at(from, lda, m, i), to + zeros + i + 1);
            std::fill(to + zeros + m, to + length, T(0));
            std::copy_n(to, length, at(vt.get(), length, 0, i));
        });
        triangle_times<T>('R', false, 'N', zeros + m, k, T(1), t.get(), WIDE, vt.get(), length);
        return try_card([&] {
            const Matrix part = kept.m.part(0, high - size, wide, size), turned = Real<T>::allocate(tiles(k), size),
                         right = Real<T>::allocate(tiles(k), size), w = Real<T>::allocate(wide, tiles(k));
            host::send<T>({v.get(), size_t(k), size_t(length), size_t(length)}, turned);
            Real<T>::multiply(Real<T>::cut(part, Side::ROW), Real<T>::cut(Real<T>::transpose(turned), Side::COLUMN), w);
            host::send<T>({vt.get(), size_t(k), size_t(length), size_t(length)}, right);
            Real<T>::subtract(Real<T>::cut(w, Side::ROW), Real<T>::cut(right, Side::COLUMN), part);
            return true;
        });
    });
}

}  // namespace winblas
