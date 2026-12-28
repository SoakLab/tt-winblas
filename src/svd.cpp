// SPDX-License-Identifier: Apache-2.0
// Singular values and vectors: a = q1 band p1^H with products of large matrices, then band = q2 b p2^H with a real matrix b
// that has one diagonal above the main one, and b = u s v^T by divide and conquer on the PC. Then the vectors of a are q1 q2 u
// and p1 p2 v.
//
// B. Grosser, B. Lang, "Efficient parallel reduction to bidiagonal form", Parallel Computing 25 (1999), 969-986. B. Lang,
// "Parallel reduction of banded matrices to bidiagonal form", Parallel Computing 22 (1996), 1-18.
#include "back.h"
#include "bands.h"
#include "divide_svd.h"

namespace winblas {
namespace {

// The QR factorization of a with m >= n for n <= WIDE, and t for all of its reflections; work: n x n
template <typename T>
void factorize(Int m, Int n, T* a, Int lda, T* tau, T* t, Int ldt, T* work) {
    geqrf_blocks<T>(m, n, a, lda, tau, t, ldt, work, true);
}

// a = q band p^H for a square matrix. What is left of a is the band, the diagonal and `band` diagonals above it, and the
// reflections of q below the diagonal. p gets its reflections in its columns, below its band: block j / band has those for the
// rows from j + band on.
template <typename T>
bool to_band(Int n, Int band, T* a, Int lda, T* tau, T* p, Int ldp, T* tau_p) {
    const auto t = room_for<T>(band, band), work = room_for<T>(band, n);
    if (!t || !work) {
        return false;
    }
    for (Int j = 0; j < n; j += band) {
        const Int k = std::min(band, n - j), m = n - j, rest = m - k, count = std::min(k, rest);
        T* const panel = at(a, lda, j, j);
        factorize<T>(m, k, panel, lda, tau + j, t.get(), band, work.get());
        if (rest == 0) {
            break;
        }
        T *const right = at(a, lda, j, j + k), *const turned = at(p, ldp, j + k, j);
        apply<T>(true, 'C', m, rest, k, panel, lda, t.get(), band, right, lda, work.get());
        over_columns(k, [&](Int i) {
            for (Int c = 0; c < rest; ++c) *at(turned, ldp, c, i) = conjugate(*at(right, lda, i, c));
        });
        if (rest >= k) {
            factorize<T>(rest, k, turned, ldp, tau_p + j, t.get(), band, work.get());
        } else {
            Int info;
            const Int space = band * band;
            HOST("geqrf_", Size(&rest), Size(&k), turned, Size(&ldp), tau_p + j, work.get(), Size(&space), &info);
            triangle_of<T>(rest, count, turned, ldp, tau_p + j, t.get(), band);
        }
        for (Int i = 0; i < k; ++i) {
            for (Int c = 0; c < count; ++c) *at(right, lda, i, c) = c <= i ? conjugate(*at(turned, ldp, c, i)) : T(0);
        }
        apply<T>(false, 'N', m - k, rest, count, turned, ldp, t.get(), band, right + k, lda, work.get());
    }
    return true;
}

// The same with the matrix in the memory of the card: the PC only sees the columns and rows it needs. a has no singular value
// above 2^10. Returns false if the card can't do it; a is spoiled then.
template <typename T>
bool to_band_on_card(Int n, Int band, T* a, Int lda, T* tau, T* p, Int ldp, T* tau_p) {
    constexpr Int LAST = 512;  // what is left then is for the PC
    const Int all = tiles(n), wide = band / 32, step = std::max<Int>(8, (all + 11) / 12), room = 32 * all;
    if (n <= 2 * LAST) {
        return false;
    }
    const auto v = room_for<T>(room, band), x = room_for<T>(room, band), y = room_for<T>(room, band), w = room_for<T>(band, room);
    const auto t = room_for<T>(band, band), s = room_for<T>(band, band);
    if (!v || !x || !y || !w || !t || !s) {
        return false;
    }
    const T one = 1, zero = 0, minus = -1;
    Kept kept;  // a^T
    if (!try_card([&] {
            if (5.5 * sizeof(T) * room * room > double(card::free_memory())) {
                throw Refused("there is no room for the matrix on the card");
            }
            kept.m = Real<T>::allocate(all, all);
            host::send<T>({a, size_t(n), size_t(n), size_t(lda)}, kept.m);
            return true;
        })) {
        return false;
    }
    Int j = 0;
    for (;; j += band) {
        const Int m = n - j, rest = m - band, top = j / 32, left = all - top;
        const bool last = m <= LAST;
        if (j > 0 && !try_card([&] {
                const Int columns = last ? m : band;
                host::fetch<T>(kept.m.part(top, top, tiles(columns), left), {at(a, lda, j, j), size_t(columns), size_t(m), size_t(lda)}, 1,
                               0);
                return true;
            })) {
            return false;
        }
        if (last) {
            break;
        }
        // Sizes that are new to the card take time, so there are only a few: the rows before the ones that count are zeros.
        const Int size = std::min(all, (left + step - 1) / step * step), first = all - size, zeros = 32 * (size - left), rows = 32 * size;
        const Matrix part = kept.m.part(first, first, size, size);
        // The reflections of a panel for the card, which begin at row `begin` of `to`
        const auto spread = [&](Int begin, Int count, const T* from, Int ld, T* to) {
            over_columns(band, [&](Int i) {
                T* const c = at(to, rows, 0, i);
                std::fill_n(c, begin + i, zero);
                c[begin + i] = 1;
                std::copy(at(from, ld, i + 1, i), at(from, ld, count, i), c + begin + i + 1);
                std::fill(c + begin + count, c + rows, zero);
            });
        };
        T *const panel = at(a, lda, j, j), *const right = at(a, lda, j, j + band), *const turned = at(p, ldp, j + band, j);
        T *const x1 = x.get() + zeros, *const y1 = y.get() + zeros;
        // q^H a = a - v (t^H v^H a) = a - x w with x = v t^H, w = v^H a
        factorize<T>(m, band, panel, lda, tau + j, t.get(), band, s.get());
        spread(zeros, m, panel, lda, v.get());
        over_columns(band, [&](Int i) { std::copy_n(at(v.get(), rows, 0, i), rows, at(x.get(), rows, 0, i)); });
        triangle_times<T>('R', false, 'C', m, band, one, t.get(), band, x1, rows);
        Kept both;  // w^T and the reflections of p
        if (!try_card([&] {
                both.m = Real<T>::allocate(size, 2 * wide);
                const Matrix sent = Real<T>::allocate(wide, size), result = both.m.part(0, 0, size, wide);
                host::send<T>({v.get(), size_t(band), size_t(rows), size_t(rows)}, sent);
                Real<T>::multiply(Real<T>::cut(part, Side::ROW), Real<T>::cut(Real<T>::transpose(sent), Side::COLUMN), result);
                const Int begin = top + wide;
                host::fetch<T>(result.part(begin - first, 0, all - begin, wide), {w.get(), size_t(rest), size_t(band), size_t(band)}, 1, 0);
                host::fetch<T>(kept.m.part(begin, top, all - begin, wide), {right, size_t(rest), size_t(band), size_t(lda)}, 1, 0);
                return true;
            })) {
            return false;
        }
        product<T>('N', 'N', band, rest, band, minus, x1, rows, w.get(), band, one, right, lda);
        over_columns(band, [&](Int i) {
            for (Int c = 0; c < rest; ++c) *at(turned, ldp, c, i) = conjugate(*at(right, lda, i, c));
        });
        factorize<T>(rest, band, turned, ldp, tau_p + j, t.get(), band, s.get());
        for (Int i = 0; i < band; ++i) {
            for (Int c = 0; c < band; ++c) *at(right, lda, i, c) = c <= i ? conjugate(*at(turned, ldp, c, i)) : zero;
        }
        spread(zeros + band, rest, turned, ldp, v.get());
        // (a - x w) p = a - x w - z v^H with z = (a v - x w v) t
        if (!try_card([&] {
                const Matrix sent = Real<T>::allocate(wide, size), result = Real<T>::allocate(wide, size);
                host::send<T>({v.get(), size_t(band), size_t(rows), size_t(rows)}, sent);
                Real<T>::transpose(sent, both.m.part(0, wide, size, wide));
                Real<T>::multiply(Real<T>::cut(sent, Side::ROW), Real<T>::cut(part, Side::COLUMN), result);
                host::fetch<T>(result, {y.get(), size_t(band), size_t(rows), size_t(rows)}, 1, 0);
                return true;
            })) {
            return false;
        }
        product<T>('N', 'N', band, band, rest, one, w.get(), band, v.get() + zeros + band, rows, zero, s.get(), band);
        product<T>('N', 'N', rest, band, band, minus, x1 + band, rows, s.get(), band, one, y1 + band, rows);
        triangle_times<T>('R', false, 'N', rest, band, one, t.get(), band, y1 + band, rows);
        over_columns(band, [&](Int i) {
            for (T* const c : {at(x.get(), rows, 0, i), at(y.get(), rows, 0, i)}) {
                std::fill_n(c, zeros + band, zero);
                std::fill(c + zeros + m, c + rows, zero);
            }
        });
        if (!try_card([&] {
                const Matrix sent = Real<T>::allocate(2 * wide, size);
                host::send<T>({x.get(), size_t(band), size_t(rows), size_t(rows)}, sent.part(0, 0, wide, size));
                host::send<T>({y.get(), size_t(band), size_t(rows), size_t(rows)}, sent.part(wide, 0, wide, size));
                Real<T>::subtract(Real<T>::cut(both.m, Side::ROW), Real<T>::cut(sent, Side::COLUMN), part);
                return true;
            })) {
            return false;
        }
    }
    return to_band<T>(n - j, band, at(a, lda, j, j), lda, tau + j, at(p, ldp, j, j), ldp, tau_p + j);
}

// The band of a: `band` diagonals above the main one, and room for band - 1 on each side of them, which a sweep makes and
// removes step by step.
template <typename T>
struct Upper {
    Upper(Int n, Int band) : band(band), ld(3 * band - 1), memory(room_for<T>(ld, n)) {}
    T* at(Int row, Int column) const { return memory.get() + (row - column + 2 * band - 1) + size_t(column) * ld; }
    const Int band, ld;  // Next to each other in a row are numbers ld - 1 apart.
    Room<T> memory;
};

// band = q b p^H: sweep s removes all of row s but the number right of the diagonal, then all of column s + 1 below the
// diagonal, and then the numbers that this has made further down.
template <typename T>
void to_two_diagonals(Int n, Int band, const Upper<T>& a, const Reflections<T>& q, const Reflections<T>& p, RealOf<T>* d, RealOf<T>* e) {
    const OneThread one;
    const Int next_column = a.ld - 1;
    // 1 - tau v v^H from the right makes the row x (beta, 0, 0, ...).
    const auto reflect_row = [=](Int size, T* x, T* v) {
        if constexpr (IS_COMPLEX<T>) {
            for (Int i = 0; i < size; ++i) x[i * size_t(next_column)] = conjugate(x[i * size_t(next_column)]);
        }
        return Small<T>::reflect(size, x, v, next_column);
    };
    chase(n, band, std::max<Int>(1, 256 / band), [&](Int sweep, Int step) {
        thread_local std::vector<T> work;
        work.resize(2 * band);
        T* const w = work.data();
        const Int first = sweep + 1 + step * band, size = std::min(band, n - first), right = std::min(band, n - first - size);
        T *const u = q.v(sweep, step), *const v = p.v(sweep, step);
        T &tau = q.tau(sweep, step), &tau_p = p.tau(sweep, step);
        if (step == 0) {
            tau_p = reflect_row(size, a.at(sweep, first), v);
        }
        T* const block = a.at(first, first);
        if (tau_p != T(0)) {
            Small<T>::gemv('N', size, size, tau_p, block, next_column, v, w);
            Small<T>::gerc(size, size, -1, w, v, block, next_column);
        }
        tau = Small<T>::reflect(size, block, u);
        const Int columns = size + right - 1;
        if (tau != T(0) && columns > 0) {
            Small<T>::gemv('C', size, columns, 1, block + next_column, next_column, u, w);
            Small<T>::gerc(size, columns, -conjugate(tau), u, w, block + next_column, next_column);
        }
        if (right > 0) {
            T* const beside = block + size * size_t(next_column);
            T* const next = p.v(sweep, step + 1);
            const T tau_next = p.tau(sweep, step + 1) = reflect_row(right, beside, next);
            if (tau_next != T(0) && size > 1) {
                Small<T>::gemv('N', size - 1, right, tau_next, beside + 1, next_column, next, w);
                Small<T>::gerc(size - 1, right, -1, w, next, beside + 1, next_column);
            }
        }
    });
    for (Int i = 0; i < n; ++i) {
        d[i] = std::real(*a.at(i, i));
        if (i + 1 < n) e[i] = std::real(*a.at(i, i + 1));
    }
}

// to(j, i) = conj(from(i, j)) for an m by n matrix
template <typename T>
void turn(Int m, Int n, const T* from, Int ldf, T* to, Int ldt) {
    constexpr Int SIDE = 32;
    host::Work(size_t((n + SIDE - 1) / SIDE), [&](size_t block) {
        const Int first = Int(block) * SIDE, end = std::min(n, first + SIDE);
        for (Int top = 0; top < m; top += SIDE) {
            for (Int j = first; j < end; ++j) {
                for (Int i = top; i < std::min(m, top + SIDE); ++i) *at(to, ldt, j, i) = conjugate(*at(from, ldf, i, j));
            }
        }
    }).wait();
}

// What a caller wants of a = u diag(s) v^H for an m by n matrix with m >= n
template <typename T>
struct Wanted {
    Int columns = 0;      // of u: 0, n or m
    bool v = false;
    T *u = nullptr, *vh = nullptr;
    Int ldu = 1, ldvh = 1;
    bool turned = false;  // u gets u^H, and vh gets v: a is the conjugate transpose of what the caller has.
};

// s in falling order. a is spoiled. Returns false if this is one for the PC, and nothing of `wanted` was written then.
template <typename T>
bool singular(Int m, Int n, T* a, Int lda, RealOf<T>* s, const Wanted<T>& wanted, Int* info) {
    using R = RealOf<T>;
    const Int band = n >= 2048 ? 128 : 64;
    const bool vectors = wanted.columns || wanted.v, tall = m > n;
    const auto tau0 = room_for<T>(n), tau = room_for<T>(n), tau_p = room_for<T>(n);
    const auto d = room_for<R>(n), e = room_for<R>(n);
    const auto p = room_for<T>(n, n), own = room_for<T>(tall ? n : 1, n);
    if (!tau0 || !tau || !tau_p || !d || !e || !p || !own) {
        return false;
    }
    T* square = a;  // the n x n matrix with the same singular values
    Int lds = lda;
    if (tall) {
        const auto t = room_for<T>(n, n), work = room_for<T>(n, half(n) + 1);
        if (!t || !work) {
            return false;
        }
        geqrf_blocks<T>(m, n, a, lda, tau0.get(), t.get(), n, work.get(), false);
        square = own.get();
        lds = n;
        over_columns(n, [&](Int j) {
            T* const to = at(square, lds, 0, j);
            std::copy_n(at(a, lda, 0, j), j + 1, to);
            std::fill(to + j + 1, to + n, T(0));
        });
    }
    bool done = false;
    if constexpr (!IS_COMPLEX<T>) {
        if (n >= CARD && worth<T>(n, n, n)) {
            const auto copy = room_for<T>(n, n);
            if (!copy) {
                return false;
            }
            over_columns(n, [&](Int j) { std::copy_n(at(square, lds, 0, j), n, at(copy.get(), n, 0, j)); });
            done = to_band_on_card<T>(n, band, square, lds, tau.get(), p.get(), n, tau_p.get());
            if (!done) {
                over_columns(n, [&](Int j) { std::copy_n(at(copy.get(), n, 0, j), n, at(square, lds, 0, j)); });
            }
        }
    }
    if (!done && !to_band<T>(n, band, square, lds, tau.get(), p.get(), n, tau_p.get())) {
        return false;
    }
    const Reflections<T> q2(n, band), p2(n, band);
    {
        const Upper<T> narrow(n, band);
        if (!narrow.memory || !q2 || !p2) {
            return false;
        }
        over_columns(n, [&](Int j) {
            const Int first = std::max(0, j - band);
            T* const to = narrow.at(0, j) - 0;
            std::fill_n(to + j - (2 * band - 1), narrow.ld, T(0));
            std::copy(at(square, lds, first, j), at(square, lds, j + 1, j), to + first);
        });
        to_two_diagonals<T>(n, band, narrow, q2, p2, d.get(), e.get());
    }
    *info = 0;
    if (!vectors) {
        const Int no = 1;
        R nothing = 0;
        const auto numbers = room_for<Int>(8 * n);
        const auto work = room_for<R>(size_t(4) * n);
        if (!numbers || !work) {
            return false;
        }
        std::copy_n(d.get(), n, s);
        HOST_REAL("bdsdc_", Char("U"), Char("N"), Size(&n), s, e.get(), &nothing, Size(&no), &nothing, Size(&no), &nothing, numbers.get(),
                  work.get(), numbers.get(), info, Length(1), Length(1));
        return true;
    }
    const auto u = room_for<R>(n, n), v = room_for<R>(n, n), e2 = room_for<R>(n);
    if (!u || !v || !e2) {
        return false;
    }
    const auto solve = [&](Kept* kept_u, Kept* kept_v) {
        std::copy_n(d.get(), n, s);
        std::copy_n(e.get(), n, e2.get());
        return divide_and_conquer_svd<R>(n, s, e2.get(), u.get(), n, v.get(), n, kept_u, kept_v);
    };
    const Int failed = n + 1;
    const Int columns = wanted.columns;
    // Where u and v are made: in the places of the caller if they aren't turned there
    const auto extra_u = room_for<T>(columns && wanted.turned ? m : 1, columns);
    const auto extra_v = room_for<T>(wanted.v && !wanted.turned ? n : 1, n);
    if (!extra_u || !extra_v) {
        return false;
    }
    T *const zu = wanted.turned ? extra_u.get() : wanted.u, *const zv = wanted.turned ? wanted.vh : extra_v.get();
    const Int ldzu = wanted.turned ? m : wanted.ldu, ldzv = wanted.turned ? wanted.ldvh : n;
    const auto place = [&](const R* from, Int count, Int high, T* z, Int ldz) {
        over_columns(count, [&](Int j) {
            T* const to = at(z, ldz, 0, j);
            if (j < n) {
                std::copy_n(at(from, n, 0, j), n, to);
                std::fill(to + n, to + high, T(0));
            } else {
                std::fill_n(to, high, T(0));
                to[j] = 1;
            }
        });
    };
    done = false;
    if constexpr (!IS_COMPLEX<T>) {
        if (n >= CARD && worth<T>(n, n, n)) {
            Kept kept_u, kept_v;
            // The reflections for u begin at its first row, which isn't among the rows on the card.
            const auto back_u = [&] {
                return sweeps_on_card<T>(q2, n, u.get(), n, kept_u) && fetch_columns<T>(kept_u, n - 1, n, u.get() + 1, n) &&
                       send_columns<T>(n, n, u.get(), n, kept_u) && blocks_on_card<T>(n, 0, n, square, lds, tau.get(), kept_u) &&
                       fetch_columns<T>(kept_u, n, n, u.get(), n);
            };
            const auto back_v = [&] {
                return sweeps_on_card<T>(p2, n, v.get(), n, kept_v) &&
                       blocks_on_card<T>(n - 1, band - 1, n - band, at(p.get(), n, band, 0), n, tau_p.get(), kept_v) &&
                       fetch_columns<T>(kept_v, n - 1, n, v.get() + 1, n);
            };
            done = solve(&kept_u, &kept_v) && (!columns || back_u()) && (!wanted.v || back_v());
        }
    }
    const bool on_card = done;
    if (!done && !solve(nullptr, nullptr)) {
        *info = failed;
        return true;
    }
    if (columns) {
        place(u.get(), columns, m, zu, ldzu);
        if ((!on_card && !(apply_sweeps<T>(q2, n, zu, ldzu) && ormqr_blocks<T>(true, 'N', n, n, n, square, lds, tau.get(), zu, ldzu))) ||
            (tall && !ormqr_blocks<T>(true, 'N', m, columns, n, a, lda, tau0.get(), zu, ldzu))) {
            *info = failed;
        }
        if (wanted.turned) {
            turn<T>(m, columns, zu, ldzu, wanted.u, wanted.ldu);
        }
    }
    if (wanted.v) {
        place(v.get(), n, n, zv, ldzv);
        if (!on_card && !(apply_sweeps<T>(p2, n, zv, ldzv) &&
                          ormqr_blocks<T>(true, 'N', n - band, n, n - band, at(p.get(), n, band, 0), n, tau_p.get(), zv + band, ldzv))) {
            *info = failed;
        }
        if (!wanted.turned) {
            turn<T>(n, n, zv, ldzv, wanted.vh, wanted.ldvh);
        }
    }
    return true;
}

// Singular values of any m by n matrix. columns_u: how many columns of u the caller wants, rows_v: how many rows of v^H; each
// may be 0, min(m, n) or m or n. a stays as it is unless u or vt is in the same place.
template <typename T>
bool decompose(Int m, Int n, const T* a, Int lda, RealOf<T>* s, Int columns_u, T* u, Int ldu, Int rows_v, T* vt, Int ldvt, Int* info) {
    using R = RealOf<T>;
    const Int large = std::max(m, n), small = std::min(m, n);
    const auto most = room_for<R>(n);
    const auto copy = room_for<T>(large, small);
    if (!most || !copy) {
        return false;
    }
    over_columns(n, [&](Int j) {
        R found = 0;
        for (Int i = 0; i < m; ++i) {
            const T x = *at(a, lda, i, j);
            const R size = std::max(std::abs(std::real(x)), std::abs(std::imag(x)));
            found = size <= found ? found : size;  // NaN stays
        }
        most[j] = found;
    });
    R all = 0;
    for (Int j = 0; j < n; ++j) all = most[j] <= all ? all : most[j];
    const R tiny = std::sqrt(std::numeric_limits<R>::min()) / std::numeric_limits<R>::epsilon();
    if (!(all >= tiny && all <= 1 / tiny)) {  // LAPACK scales matrices outside of this range.
        return false;
    }
    // No singular value above 2^10
    const R scale = std::ldexp(R(1), 10 - std::ilogb(all) - 1 - std::ilogb(R(large)) - 1);
    Wanted<T> wanted;
    if (m >= n) {
        over_columns(n, [&](Int j) {
            for (Int i = 0; i < m; ++i) *at(copy.get(), m, i, j) = scale * *at(a, lda, i, j);
        });
        wanted = {columns_u, rows_v > 0, u, vt, ldu, ldvt, false};
    } else {
        turn<T>(m, n, a, lda, copy.get(), n);
        over_columns(m, [&](Int j) {
            for (Int i = 0; i < n; ++i) *at(copy.get(), n, i, j) *= scale;
        });
        wanted = {rows_v, columns_u > 0, vt, u, ldvt, ldu, true};
    }
    if (!singular<T>(large, small, copy.get(), large, s, wanted, info)) {
        return false;
    }
    for (Int i = 0; i < small; ++i) s[i] /= scale;
    return true;
}

template <typename T>
void host_gesdd(Char jobz, Size m, Size n, T* a, Size lda, RealOf<T>* s, T* u, Size ldu, T* vt, Size ldvt, T* work, Size lwork,
                RealOf<T>* rwork, Int* iwork, Int* info) {
    if constexpr (IS_COMPLEX<T>) {
        HOST("gesdd_", jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, rwork, iwork, info, Length(1));
    } else {
        HOST("gesdd_", jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, iwork, info, Length(1));
    }
}
template <typename T>
void host_gesvd(Char jobu, Char jobvt, Size m, Size n, T* a, Size lda, RealOf<T>* s, T* u, Size ldu, T* vt, Size ldvt, T* work,
                Size lwork, RealOf<T>* rwork, Int* info) {
    if constexpr (IS_COMPLEX<T>) {
        HOST("gesvd_", jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, rwork, info, Length(1), Length(1));
    } else {
        HOST("gesvd_", jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, info, Length(1), Length(1));
    }
}

// What LAPACK asks for at least
template <typename T>
int64_t gesdd_needs(char job, int64_t mx, int64_t mn) {
    if constexpr (IS_COMPLEX<T>) {
        return job == 'N' ? 2 * mn + mx : job == 'O' ? 2 * mn * mn + 2 * mn + mx : job == 'S' ? mn * mn + 3 * mn : mn * mn + 2 * mn + mx;
    } else {
        return job == 'N'   ? 3 * mn + std::max(mx, 7 * mn)
               : job == 'O' ? 3 * mn + std::max(mx, 5 * mn * mn + 4 * mn)
               : job == 'S' ? 4 * mn * mn + 7 * mn
                            : 4 * mn * mn + 6 * mn + mx;
    }
}
template <typename T>
int64_t gesvd_needs(int64_t mx, int64_t mn) {
    return IS_COMPLEX<T> ? 2 * mn + mx : std::max(3 * mn + mx, 5 * mn);
}

// If two steps are faster than what LAPACK does. For real matrices that begins at 1024, with a card and without.
// For eigenvalues it is so for all that are not small.
template <typename T>
bool band_first(Int n) {
    return n > SMALL && (IS_COMPLEX<T> || n >= 1024 || always());
}

}  // namespace

template <typename T>
void gesdd(Char jobz, Size m, Size n, T* a, Size lda, RealOf<T>* s, T* u, Size ldu, T* vt, Size ldvt, T* work, Size lwork,
           RealOf<T>* rwork, Int* iwork, Int* info) {
    Report report(TYPE<T>, "gesdd", *m, *n, 0);
    const Int rows = *m, columns = *n, small = std::min(rows, columns), query = -1;
    const char job = up(jobz);
    if (band_first<T>(small) && *lda >= rows && *lwork > 0) {
        T best = 0;
        host_gesdd<T>(jobz, m, n, a, lda, s, u, ldu, vt, ldvt, &best, &query, rwork, iwork, info);  // checks the arguments, too
        // With 'O', a gets the larger one of u and v^H, and the other one goes to its own place.
        const bool to_a_u = job == 'O' && rows >= columns, to_a_v = job == 'O' && rows < columns;
        const Int columns_u = job == 'N' ? 0 : job == 'A' ? rows : small, rows_v = job == 'N' ? 0 : job == 'A' ? columns : small;
        const double least = std::min<double>(std::real(best), double(gesdd_needs<T>(job, std::max(rows, columns), small)));
        if (*info == 0 && *lwork >= least &&
            decompose<T>(rows, columns, a, *lda, s, columns_u, to_a_u ? a : u, to_a_u ? *lda : *ldu, rows_v, to_a_v ? a : vt,
                         to_a_v ? *lda : *ldvt, info)) {
            work[0] = best;
            return;
        }
    }
    host_gesdd<T>(jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, rwork, iwork, info);
}

template <typename T>
void gesvd(Char jobu, Char jobvt, Size m, Size n, T* a, Size lda, RealOf<T>* s, T* u, Size ldu, T* vt, Size ldvt, T* work, Size lwork,
           RealOf<T>* rwork, Int* info) {
    Report report(TYPE<T>, "gesvd", *m, *n, 0);
    const Int rows = *m, columns = *n, small = std::min(rows, columns), query = -1;
    if (band_first<T>(small) && *lda >= rows && *lwork > 0) {
        T best = 0;
        host_gesvd<T>(jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, &best, &query, rwork, info);
        const auto count = [&](char job, Int all) { return job == 'N' ? 0 : job == 'A' ? all : small; };
        const char left = up(jobu), right = up(jobvt);
        const double least = std::min<double>(std::real(best), double(gesvd_needs<T>(std::max(rows, columns), small)));
        if (*info == 0 && *lwork >= least &&
            decompose<T>(rows, columns, a, *lda, s, count(left, rows), left == 'O' ? a : u, left == 'O' ? *lda : *ldu,
                         count(right, columns), right == 'O' ? a : vt, right == 'O' ? *lda : *ldvt, info)) {
            work[0] = best;
            return;
        }
    }
    host_gesvd<T>(jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, rwork, info);
}

}  // namespace winblas

using winblas::Char;
using winblas::Int;
using winblas::Size;
using CFloat = std::complex<float>;
using CDouble = std::complex<double>;

// The names of these functions come first in a line of their own: build.py looks for them.
#define GESDD(name, T)                                                                                                    \
    void name(Char jobz, Size m, Size n, T* a, Size lda, T* s, T* u, Size ldu, T* vt, Size ldvt, T* work, Size lwork,     \
              Int* iwork, Int* info) {                                                                                    \
        winblas::gesdd<T>(jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, nullptr, iwork, info);                    \
    }
#define GESDD_COMPLEX(name, T, R)                                                                                         \
    void name(Char jobz, Size m, Size n, T* a, Size lda, R* s, T* u, Size ldu, T* vt, Size ldvt, T* work, Size lwork,     \
              R* rwork, Int* iwork, Int* info) {                                                                          \
        winblas::gesdd<T>(jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, rwork, iwork, info);                      \
    }
#define GESVD(name, T)                                                                                                    \
    void name(Char jobu, Char jobvt, Size m, Size n, T* a, Size lda, T* s, T* u, Size ldu, T* vt, Size ldvt, T* work,     \
              Size lwork, Int* info) {                                                                                    \
        winblas::gesvd<T>(jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, nullptr, info);                    \
    }
#define GESVD_COMPLEX(name, T, R)                                                                                         \
    void name(Char jobu, Char jobvt, Size m, Size n, T* a, Size lda, R* s, T* u, Size ldu, T* vt, Size ldvt, T* work,     \
              Size lwork, R* rwork, Int* info) {                                                                          \
        winblas::gesvd<T>(jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, rwork, info);                      \
    }

extern "C" {
GESDD(sgesdd_, float)
GESDD(dgesdd_, double)
GESDD_COMPLEX(cgesdd_, CFloat, float)
GESDD_COMPLEX(zgesdd_, CDouble, double)
GESVD(sgesvd_, float)
GESVD(dgesvd_, double)
GESVD_COMPLEX(cgesvd_, CFloat, float)
GESVD_COMPLEX(zgesvd_, CDouble, double)
}
