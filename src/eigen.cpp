// SPDX-License-Identifier: Apache-2.0
// Eigenvalues and eigenvectors of symmetric (Hermitian) matrices: a = q1 band q1^H with products of large matrices, then
// band = q2 t q2^H with a real matrix t that has one diagonal on each side of the main one, whose eigenvectors z the PC finds by
// divide and conquer. The ones of a are q1 q2 z.
#include "bands.h"
#include "divide.h"

namespace winblas {
namespace {

constexpr Int CARD = 1024;  // the smallest matrix that stays in the memory of the card

// a = q band q^H for the lower triangle of a. What is left of a there are `band` diagonals beside the main one, and below them
// the reflections of q: block j / band has those for the rows from j + band on.
template <typename T>
bool to_band(Int n, Int band, T* a, Int lda, T* tau) {
    const auto v = room_for<T>(n, band), y = room_for<T>(n, band), t = room_for<T>(band, band), s = room_for<T>(band, band);
    if (!v || !y || !t || !s) {
        return false;
    }
    const T one = 1, zero = 0, minus = -1, minus_half = T(-0.5);
    for (Int j = 0; j + band < n; j += band) {
        const Int m = n - j - band, k = std::min(m, band);
        T* const panel = at(a, lda, j + band, j);
        if (m >= band) {
            geqrf_blocks<T>(m, band, panel, lda, tau + j, t.get(), band, s.get(), true);
        } else {
            Int info;
            const Int space = band * band;
            HOST("geqrf_", Size(&m), Size(&band), panel, Size(&lda), tau + j, s.get(), Size(&space), &info);
            triangle_of<T>(m, k, panel, lda, tau + j, t.get(), band);
        }
        over_columns(k, [&](Int i) {
            T* const to = at(v.get(), m, 0, i);
            std::fill_n(to, i, zero);
            to[i] = 1;
            std::copy(at(panel, lda, i + 1, i), at(panel, lda, m, i), to + i + 1);
        });
        // q^H a q = a - x v^H - v x^H with y = a v t, x = y - v (t^H v^H y) / 2
        T* const rest = at(a, lda, j + band, j + band);
        symm<T, IS_COMPLEX<T>>("L", "L", &m, &k, &one, rest, &lda, v.get(), &m, &zero, y.get(), &m);
        triangle_times<T>('R', false, 'N', m, k, one, t.get(), band, y.get(), m);
        product<T>('C', 'N', k, k, m, one, v.get(), m, y.get(), m, zero, s.get(), band);
        triangle_times<T>('L', false, 'C', k, k, one, t.get(), band, s.get(), band);
        product<T>('N', 'N', m, k, k, minus_half, v.get(), m, s.get(), band, one, y.get(), m);
        const RealOf<T> unit = 1;
        syr2k<T, IS_COMPLEX<T>>("L", "N", &m, &k, &minus, y.get(), &m, v.get(), &m, &unit, rest, &lda);
    }
    return true;
}

// The same as to_band() with the matrix in the memory of the card: the PC only sees the columns it needs. a has both triangles,
// and no eigenvalue above 2^10. Returns false if the card can't do it; a is spoiled then.
template <typename T>
bool to_band_on_card(Int n, Int band, T* a, Int lda, T* tau) {
    constexpr Int LAST = 512;  // what is left then is for the PC
    const Int all = tiles(n), wide = band / 32, step = std::max<Int>(8, (all + 11) / 12), room = 32 * all;
    if (n <= 2 * LAST) {
        return false;
    }
    const auto v = room_for<T>(room, band), y = room_for<T>(room, band), t = room_for<T>(band, band), s = room_for<T>(band, band);
    if (!v || !y || !t || !s) {
        return false;
    }
    Kept kept;
    if (!try_card([&] {
            if (4.5 * sizeof(T) * room * room > double(card::free_memory())) {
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
        const Int m = n - j - band, k = band, top = (j + band) / 32, left = all - top;
        const bool last = n - j <= LAST;
        if (j > 0 && !try_card([&] {
                const Int columns = last ? n - j : band;
                host::fetch<T>(kept.m.part(j / 32, j / 32, tiles(columns), all - j / 32),
                               {at(a, lda, j, j), size_t(columns), size_t(n - j), size_t(lda)}, 1, 0);
                return true;
            })) {
            return false;
        }
        if (last) {
            break;
        }
        // Sizes that are new to the card take time, so there are only a few: the rows before the ones that count are zeros.
        const Int size = std::min(all, (left + step - 1) / step * step), first = all - size, zeros = 32 * (size - left), rows = 32 * size;
        T* const panel = at(a, lda, j + band, j);
        geqrf_blocks<T>(m, band, panel, lda, tau + j, t.get(), band, s.get(), true);
        over_columns(k, [&](Int i) {
            T* const to = at(v.get(), rows, zeros, i);
            std::fill(to - zeros, to + i, T(0));
            to[i] = 1;
            std::copy(at(panel, lda, i + 1, i), at(panel, lda, m, i), to + i + 1);
            std::fill(to + m, to + rows - zeros, T(0));
        });
        Kept right;
        const Matrix rest = kept.m.part(first, first, size, size);
        if (!try_card([&] {
                right.m = Real<T>::allocate(2 * wide, size);
                const Matrix turned = right.m.part(0, 0, wide, size), product = Real<T>::allocate(wide, size);
                host::send<T>({v.get(), size_t(k), size_t(rows), size_t(rows)}, turned);
                Real<T>::multiply(Real<T>::cut(turned, Side::ROW), Real<T>::cut(rest, Side::COLUMN), product);
                host::fetch<T>(product, {y.get(), size_t(k), size_t(rows), size_t(rows)}, 1, 0);
                return true;
            })) {
            return false;
        }
        const T *const v1 = v.get() + zeros, one = 1, zero = 0, minus_half = T(-0.5);
        T* const y1 = y.get() + zeros;
        over_columns(k, [&](Int i) {
            std::fill_n(at(y.get(), rows, 0, i), zeros, zero);
            std::fill(at(y1, rows, m, i), at(y.get(), rows, rows, i), zero);
        });
        triangle_times<T>('R', false, 'N', m, k, one, t.get(), band, y1, rows);
        product<T>('C', 'N', k, k, m, one, v1, rows, y1, rows, zero, s.get(), band);
        triangle_times<T>('L', false, 'C', k, k, one, t.get(), band, s.get(), band);
        product<T>('N', 'N', m, k, k, minus_half, v1, rows, s.get(), band, one, y1, rows);
        if (!try_card([&] {
                const Matrix lower = right.m.part(wide, 0, wide, size), l = Real<T>::allocate(size, 2 * wide);
                host::send<T>({y.get(), size_t(k), size_t(rows), size_t(rows)}, lower);
                Real<T>::transpose(lower, l.part(0, 0, size, wide));
                Real<T>::transpose(right.m.part(0, 0, wide, size), l.part(0, wide, size, wide));
                Real<T>::subtract(Real<T>::cut(l, Side::ROW), Real<T>::cut(right.m, Side::COLUMN), rest);
                return true;
            })) {
            return false;
        }
    }
    return to_band<T>(n - j, band, at(a, lda, j, j), lda, tau + j);
}

// The band of a, with room for as many diagonals again: a sweep makes them, and removes them step by step.
template <typename T>
struct Lower {
    Lower(Int n, Int band) : ld(2 * band), memory(room_for<T>(ld, n)) {}
    T* at(Int row, Int column) const { return memory.get() + (row - column) + size_t(column) * ld; }
    const Int ld;  // Next to each other in a row are numbers ld - 1 apart.
    Room<T> memory;
};

// band = q t q^H: sweep s removes all of column s but one number beside the diagonal, and then the numbers that this has made
// further down. `q` gets the reflections if there is one.
template <typename T>
void to_tridiagonal(Int n, Int band, const Lower<T>& a, const Reflections<T>& q, RealOf<T>* d, RealOf<T>* e) {
    const OneThread one;
    const Int step_of_row = a.ld - 1;
    chase(n, band, std::max<Int>(1, 256 / band), [&](Int sweep, Int step) {
        thread_local std::vector<T> work;
        work.resize(band);
        T* const w = work.data();
        const Int first = sweep + 1 + step * band, size = std::min(band, n - first), below = std::min(band, n - first - size);
        T* const v = q.v(sweep, step);
        T& tau = q.tau(sweep, step);
        if (step == 0) {
            tau = Small<T>::reflect(size, a.at(first, sweep), v);
        }
        T* const block = a.at(first, first);
        if (tau != T(0)) {  // both sides of the block on the diagonal
            Small<T>::hemv(size, tau, block, step_of_row, v, w);
            const T alpha = T(-0.5) * tau * Small<T>::dot(size, w, v);
            for (Int i = 0; i < size; ++i) w[i] += alpha * v[i];
            Small<T>::her2(size, -1, v, w, block, step_of_row);
        }
        if (below > 0) {
            T* const under = block + size;
            if (tau != T(0)) {
                Small<T>::gemv('N', below, size, tau, under, step_of_row, v, w);
                Small<T>::gerc(below, size, -1, w, v, under, step_of_row);
            }
            T* const next = q.v(sweep, step + 1);
            const T tau2 = q.tau(sweep, step + 1) = Small<T>::reflect(below, under, next);
            if (tau2 != T(0) && size > 1) {
                Small<T>::gemv('C', below, size - 1, 1, under + step_of_row, step_of_row, next, w);
                Small<T>::gerc(below, size - 1, -conjugate(tau2), next, w, under + step_of_row, step_of_row);
            }
        }
    });
    for (Int i = 0; i < n; ++i) {
        d[i] = std::real(*a.at(i, i));
        if (i + 1 < n) e[i] = std::real(*a.at(i + 1, i));
    }
}

// z = q1 q2 z as eigen() needs it, in the memory of the card: q2 as squares that the PC makes of its small reflections, q1 as
// blocks i - v t v^H. The reflections of q1 lie below the band of a. `kept`: z^T without its first column, if it is there already.
template <typename T>
bool back_on_card(const Reflections<T>& q2, const T* a, Int lda, const T* tau, Int columns, T* z, Int ldz, Kept& kept) {
    const Int n = q2.n, band = q2.band, side = 512;
    const Int rows = n - 1, high = tiles(rows), wide = tiles(columns);  // the first row stays as it is
    if (!kept.m.rows && !try_card([&] {
            if (4.5 * sizeof(T) * 1024 * high * wide > double(card::free_memory())) {
                throw Refused("there is no room for the matrix on the card");
            }
            kept.m = Real<T>::allocate(wide, high);
            host::send<T>({z + 1, size_t(columns), size_t(rows), size_t(ldz)}, kept.m);
            return true;
        })) {
        return false;
    }
    {
        // Squares in the order in which they are applied, some of them at a time: the PC makes the next ones meanwhile.
        struct Square {
            Int group, part, rows;
        };
        std::vector<Square> all;
        for (Int group = (n - 2) / side; group >= 0; --group) {
            for (Int part = 0; (group + part) * side < rows; ++part) all.push_back({group, part, std::min(2 * side, rows - (group + part) * side)});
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
                square_of<T>(q2, side, s.group, s.part, s.rows, memory.get() + (first + i) % (2 * together) * size, 2 * side);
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
    }
    {
        const Int count = n - band, step = std::max<Int>(16, (high + 7) / 8), room = 32 * high;
        const auto t = room_for<T>(WIDE, WIDE), v = room_for<T>(room, WIDE), vt = room_for<T>(room, WIDE);
        if (!t || !v || !vt) {
            return false;
        }
        if (!over_blocks(count, false, [&](Int first, Int k) {
                const Int m = count - first, row = first + band - 1, left = high - row / 32;
                const Int size = std::min(high, (left + step - 1) / step * step), zeros = row - 32 * (high - size), length = 32 * size;
                const T* const from = at(a, lda, first + band, first);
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
            })) {
            return false;
        }
    }
    return try_card([&] {
        host::fetch<T>(kept.m, {z + 1, size_t(columns), size_t(rows), size_t(ldz)}, 1, 0);
        return true;
    });
}

// Eigenvalues of the triangle of a in rising order, and its eigenvectors in z, which may be a itself. Returns false if this
// is one for the PC; a is as before then. *info is not 0 if it fails later.
template <typename T>
bool eigen(bool vectors, bool lower, Int n, const T* a, Int lda, RealOf<T>* w, T* z, Int ldz, Int* info) {
    using R = RealOf<T>;
    const Int band = n >= 2048 ? 128 : 64;
    const auto s = room_for<T>(n, n);
    const auto tau = room_for<T>(n);
    const auto d = room_for<R>(n), e = room_for<R>(n), e2 = room_for<R>(n);
    if (!s || !tau || !d || !e || !e2) {
        return false;
    }
    over_columns(n, [&](Int j) {
        R found = 0;
        for (Int i = lower ? j : 0; i < (lower ? n : j + 1); ++i) {
            const T x = *at(a, lda, i, j);
            const R size = std::max(std::abs(std::real(x)), std::abs(std::imag(x)));
            found = size <= found ? found : size;  // NaN stays
        }
        d[j] = found;
    });
    R most = 0;
    for (Int j = 0; j < n; ++j) most = d[j] <= most ? most : d[j];
    const R small = std::sqrt(std::numeric_limits<R>::min() / std::numeric_limits<R>::epsilon());
    if (!(most >= small && most <= 1 / small)) {  // LAPACK scales matrices outside of this range.
        return false;
    }
    // s = scale a, both triangles of it, with no eigenvalue above 2^10
    const R scale = std::ldexp(R(1), 10 - std::ilogb(most) - 1 - std::ilogb(R(n)) - 1);
    const auto fill = [&] {
        constexpr Int SIDE = 64;
        const Int blocks = (n + SIDE - 1) / SIDE;
        host::Work(blocks, [&](size_t block) {
            const Int first = Int(block) * SIDE, end = std::min(n, first + SIDE);
            for (Int top = first; top < n; top += SIDE) {
                for (Int j = first; j < end; ++j) {
                    for (Int i = std::max(top, j); i < std::min(n, top + SIDE); ++i) {
                        T x = scale * (lower ? *at(a, lda, i, j) : conjugate(*at(a, lda, j, i)));
                        if (i == j) x = T(std::real(x));
                        *at(s.get(), n, i, j) = x;
                        *at(s.get(), n, j, i) = conjugate(x);
                    }
                }
            }
        }).wait();
    };
    fill();
    bool done = false;
    if constexpr (!IS_COMPLEX<T>) {
        if (n >= CARD && worth<T>(n, n, n)) {
            done = to_band_on_card<T>(n, band, s.get(), n, tau.get());
            if (!done) {
                fill();
            }
        }
    }
    if (!done && !to_band<T>(n, band, s.get(), n, tau.get())) {
        return false;
    }
    const Reflections<T> q(n, band);
    {
        const Lower<T> narrow(n, band);
        if (!narrow.memory || !q) {
            return false;
        }
        over_columns(n, [&](Int j) {
            const Int count = std::min(band + 1, n - j);
            T* const to = narrow.at(j, j);
            std::copy_n(at(s.get(), n, j, j), count, to);
            std::fill(to + count, to + narrow.ld, T(0));
        });
        to_tridiagonal<T>(n, band, narrow, q, d.get(), e.get());
    }
    const auto back = [&] {
        for (Int i = 0; i < n; ++i) w[i] /= scale;
        return true;
    };
    *info = 0;
    if (!vectors) {
        std::copy_n(d.get(), n, w);
        HOST_REAL("sterf_", Size(&n), w, e.get(), info);
        return back();
    }
    const auto own = room_for<R>(IS_COMPLEX<T> ? n : 1, n);
    if (!own) {
        return false;
    }
    const auto solve = [&](Kept* kept) {
        std::copy_n(d.get(), n, w);
        std::copy_n(e.get(), n, e2.get());
        if constexpr (IS_COMPLEX<T>) {
            if (!divide_and_conquer<R>(n, w, e2.get(), own.get(), n, nullptr)) {
                return false;
            }
            over_columns(n, [&](Int j) { std::copy_n(at(own.get(), n, 0, j), n, at(z, ldz, 0, j)); });
            return true;
        } else {
            return divide_and_conquer<T>(n, w, e2.get(), z, ldz, kept);
        }
    };
    if constexpr (!IS_COMPLEX<T>) {
        if (n >= CARD && worth<T>(n, n, n)) {
            Kept kept;
            if (solve(&kept) && back_on_card<T>(q, s.get(), n, tau.get(), n, z, ldz, kept)) {
                return back();
            }
        }
    }
    if (!solve(nullptr) || !apply_sweeps<T>(q, n, z, ldz) ||
        !ormqr_blocks<T>(true, 'N', n - band, n, n - band, s.get() + band, n, tau.get(), z + band, ldz)) {
        *info = 2 * n + 1;  // LAPACK's code for a failure in the whole matrix: a is not what it was any more.
    }
    return back();
}

}  // namespace

// The sizes of the workspaces that LAPACK asks for
struct Needs {
    int64_t work, rwork, iwork;
};
template <typename T>
Needs syevd_needs(bool vectors, int64_t n) {
    if constexpr (IS_COMPLEX<T>) {
        return vectors ? Needs{2 * n + n * n, 1 + 5 * n + 2 * n * n, 3 + 5 * n} : Needs{n + 1, n, 1};
    } else {
        return vectors ? Needs{1 + 6 * n + 2 * n * n, 0, 3 + 5 * n} : Needs{2 * n + 1, 0, 1};
    }
}
inline bool vectors_or_not(Char c) { return up(c) == 'V' || up(c) == 'N'; }

template <typename T>
void syevd(Char jobz, Char uplo, Size n, T* a, Size lda, RealOf<T>* w, T* work, Size lwork, RealOf<T>* rwork, Size lrwork, Int* iwork,
           Size liwork, Int* info) {
    Report report(TYPE<T>, IS_COMPLEX<T> ? "heevd" : "syevd", *n, 0, 0);
    const Int size = *n;
    const bool vectors = up(jobz) == 'V';
    const Needs needs = syevd_needs<T>(vectors, size);
    if (vectors_or_not(jobz) && lower_or_upper(uplo) && size > SMALL && *lda >= size && *lwork >= needs.work && *liwork >= needs.iwork &&
        (!IS_COMPLEX<T> || *lrwork >= needs.rwork) && eigen<T>(vectors, up(uplo) == 'L', size, a, *lda, w, a, *lda, info)) {
        work[0] = T(RealOf<T>(needs.work));
        iwork[0] = Int(needs.iwork);
        if constexpr (IS_COMPLEX<T>) {
            rwork[0] = RealOf<T>(needs.rwork);
        }
        return;
    }
    if constexpr (IS_COMPLEX<T>) {
        HOST("heevd_", jobz, uplo, n, a, lda, w, work, lwork, rwork, lrwork, iwork, liwork, info, Length(1), Length(1));
    } else {
        HOST("syevd_", jobz, uplo, n, a, lda, w, work, lwork, iwork, liwork, info, Length(1), Length(1));
    }
}

template <typename T>
void syev(Char jobz, Char uplo, Size n, T* a, Size lda, RealOf<T>* w, T* work, Size lwork, RealOf<T>* rwork, Int* info) {
    Report report(TYPE<T>, IS_COMPLEX<T> ? "heev" : "syev", *n, 0, 0);
    const Int size = *n;
    if (vectors_or_not(jobz) && lower_or_upper(uplo) && size > SMALL && *lda >= size && *lwork >= (IS_COMPLEX<T> ? 2 : 3) * int64_t(size) - 1 &&
        eigen<T>(up(jobz) == 'V', up(uplo) == 'L', size, a, *lda, w, a, *lda, info)) {
        report_work<T>(work, size);
        return;
    }
    if constexpr (IS_COMPLEX<T>) {
        HOST("heev_", jobz, uplo, n, a, lda, w, work, lwork, rwork, info, Length(1), Length(1));
    } else {
        HOST("syev_", jobz, uplo, n, a, lda, w, work, lwork, info, Length(1), Length(1));
    }
}

template <typename T>
void syevr(Char jobz, Char range, Char uplo, Size n, T* a, Size lda, const RealOf<T>* vl, const RealOf<T>* vu, Size il, Size iu,
           const RealOf<T>* abstol, Int* m, RealOf<T>* w, T* z, Size ldz, Int* isuppz, T* work, Size lwork, RealOf<T>* rwork, Size lrwork,
           Int* iwork, Size liwork, Int* info) {
    using R = RealOf<T>;
    Report report(TYPE<T>, IS_COMPLEX<T> ? "heevr" : "syevr", *n, 0, 0);
    const Int size = *n;
    const char which = up(range);
    const bool vectors = up(jobz) == 'V', all = which == 'A' || (which == 'I' && *il == 1 && *iu == size);
    const bool fine = vectors_or_not(jobz) && lower_or_upper(uplo) && size > SMALL && *lda >= size && *ldz >= (vectors ? size : 1) &&
                      *lwork >= (IS_COMPLEX<T> ? 2 : 26) * int64_t(size) && *liwork >= 10 * int64_t(size) &&
                      (!IS_COMPLEX<T> || *lrwork >= 24 * int64_t(size)) &&
                      (all || (which == 'I' && *il >= 1 && *iu >= *il && *iu <= size) || (which == 'V' && *vu > *vl));
    if (fine) {
        // All of them take less time here than a few on the PC, whose first step is the same for any number of them.
        const auto own = room_for<T>(vectors && !all ? size : 1, size);
        T* const to = all ? z : own.get();
        const Int ld = all ? *ldz : size;
        if (own && eigen<T>(vectors, up(uplo) == 'L', size, a, *lda, w, to, ld, info)) {
            Int first = 0, end = size;
            if (which == 'I') {
                first = *il - 1;
                end = *iu;
            } else if (which == 'V') {  // vl < w <= vu
                first = Int(std::upper_bound(w, w + size, *vl) - w);
                end = Int(std::upper_bound(w, w + size, *vu) - w);
            }
            *m = *info ? 0 : end - first;
            if (first > 0) {
                std::copy(w + first, w + end, w);
            }
            if (vectors) {
                if (!all) {
                    over_columns(*m, [&](Int j) { std::copy_n(at(to, ld, 0, first + j), size, at(z, *ldz, 0, j)); });
                }
                for (Int j = 0; j < *m; ++j) {  // the rows of eigenvector j that are not zeros
                    isuppz[2 * j] = 1;
                    isuppz[2 * j + 1] = size;
                }
            }
            report_work<T>(work, size);
            iwork[0] = 10 * size;
            if constexpr (IS_COMPLEX<T>) {
                rwork[0] = R(24 * int64_t(size));
            }
            return;
        }
    }
    if constexpr (IS_COMPLEX<T>) {
        HOST("heevr_", jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, z, ldz, isuppz, work, lwork, rwork, lrwork, iwork, liwork,
             info, Length(1), Length(1), Length(1));
    } else {
        HOST("syevr_", jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, z, ldz, isuppz, work, lwork, iwork, liwork, info, Length(1),
             Length(1), Length(1));
    }
}

}  // namespace winblas

using winblas::Char;
using winblas::Int;
using winblas::Size;
using CFloat = std::complex<float>;
using CDouble = std::complex<double>;

// The names of these functions come first in a line of their own: build.py looks for them.
#define SYEV(name, T)                                                                                                 \
    void name(Char jobz, Char uplo, Size n, T* a, Size lda, T* w, T* work, Size lwork, Int* info) {                   \
        winblas::syev<T>(jobz, uplo, n, a, lda, w, work, lwork, nullptr, info);                                       \
    }
#define HEEV(name, T, R)                                                                                              \
    void name(Char jobz, Char uplo, Size n, T* a, Size lda, R* w, T* work, Size lwork, R* rwork, Int* info) {         \
        winblas::syev<T>(jobz, uplo, n, a, lda, w, work, lwork, rwork, info);                                         \
    }
#define SYEVD(name, T)                                                                                                \
    void name(Char jobz, Char uplo, Size n, T* a, Size lda, T* w, T* work, Size lwork, Int* iwork, Size liwork,       \
              Int* info) {                                                                                            \
        winblas::syevd<T>(jobz, uplo, n, a, lda, w, work, lwork, nullptr, nullptr, iwork, liwork, info);              \
    }
#define HEEVD(name, T, R)                                                                                             \
    void name(Char jobz, Char uplo, Size n, T* a, Size lda, R* w, T* work, Size lwork, R* rwork, Size lrwork,         \
              Int* iwork, Size liwork, Int* info) {                                                                   \
        winblas::syevd<T>(jobz, uplo, n, a, lda, w, work, lwork, rwork, lrwork, iwork, liwork, info);                 \
    }
#define SYEVR(name, T)                                                                                                \
    void name(Char jobz, Char range, Char uplo, Size n, T* a, Size lda, const T* vl, const T* vu, Size il, Size iu,   \
              const T* abstol, Int* m, T* w, T* z, Size ldz, Int* isuppz, T* work, Size lwork, Int* iwork,            \
              Size liwork, Int* info) {                                                                               \
        winblas::syevr<T>(jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, z, ldz, isuppz, work, lwork,    \
                          nullptr, nullptr, iwork, liwork, info);                                                     \
    }
#define HEEVR(name, T, R)                                                                                             \
    void name(Char jobz, Char range, Char uplo, Size n, T* a, Size lda, const R* vl, const R* vu, Size il, Size iu,   \
              const R* abstol, Int* m, R* w, T* z, Size ldz, Int* isuppz, T* work, Size lwork, R* rwork, Size lrwork, \
              Int* iwork, Size liwork, Int* info) {                                                                   \
        winblas::syevr<T>(jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, z, ldz, isuppz, work, lwork,    \
                          rwork, lrwork, iwork, liwork, info);                                                        \
    }

extern "C" {
SYEV(ssyev_, float)
SYEV(dsyev_, double)
HEEV(cheev_, CFloat, float)
HEEV(zheev_, CDouble, double)
SYEVD(ssyevd_, float)
SYEVD(dsyevd_, double)
HEEVD(cheevd_, CFloat, float)
HEEVD(zheevd_, CDouble, double)
SYEVR(ssyevr_, float)
SYEVR(dsyevr_, double)
HEEVR(cheevr_, CFloat, float)
HEEVR(zheevr_, CDouble, double)
}
