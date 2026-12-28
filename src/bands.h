// SPDX-License-Identifier: Apache-2.0
// Matrices with a band around the diagonal, and what makes the band narrower. The functions for eigenvalues and for singular
// values take two steps: products of large matrices leave a band, and small blocks on the PC, which fit into the caches of its
// cores, leave one or two diagonals beside the main one.
//
// C. Bischof, B. Lang, X. Sun, "A framework for symmetric band reduction", ACM Transactions on Mathematical Software 26 (2000),
// 581-601. T. Auckenthaler et al., "Parallel solution of partial symmetric eigenvalue problems from electronic structure
// calculations", Parallel Computing 37 (2011), 783-794.
#pragma once

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>
#include <vector>

#include "reflections.h"

namespace winblas {

// Functions of BLAS and LAPACK for small blocks, with one thread each
template <typename T>
struct Small {
    static void gemv(char trans, Int m, Int n, T alpha, const T* a, Int lda, const T* x, T* y) {  // y = alpha op(a) x
        const Int one = 1;
        const T zero = 0;
        HOST("gemv_", Char(&trans), Size(&m), Size(&n), &alpha, a, Size(&lda), x, Size(&one), &zero, y, Size(&one), Length(1));
    }
    static void gerc(Int m, Int n, T alpha, const T* x, const T* y, T* a, Int lda) {  // a += alpha x y^H
        const Int one = 1;
        HOST(IS_COMPLEX<T> ? "gerc_" : "ger_", Size(&m), Size(&n), &alpha, x, Size(&one), y, Size(&one), a, Size(&lda));
    }
    static void hemv(Int n, T alpha, const T* a, Int lda, const T* x, T* y) {  // y = alpha a x with the lower triangle of a
        const Int one = 1;
        const T zero = 0;
        HOST(IS_COMPLEX<T> ? "hemv_" : "symv_", Char("L"), Size(&n), &alpha, a, Size(&lda), x, Size(&one), &zero, y, Size(&one), Length(1));
    }
    static void her2(Int n, T alpha, const T* x, const T* y, T* a, Int lda) {  // a += alpha x y^H + conj(alpha) y x^H
        const Int one = 1;
        HOST(IS_COMPLEX<T> ? "her2_" : "syr2_", Char("L"), Size(&n), &alpha, x, Size(&one), y, Size(&one), a, Size(&lda), Length(1));
    }
    static void gemm(char ta, char tb, Int m, Int n, Int k, T alpha, const T* a, Int lda, const T* b, Int ldb, T beta, T* c, Int ldc) {
        HOST("gemm_", Char(&ta), Char(&tb), Size(&m), Size(&n), Size(&k), &alpha, a, Size(&lda), b, Size(&ldb), &beta, c, Size(&ldc),
             Length(1), Length(1));
    }
    static T dot(Int n, const T* x, const T* y) {  // x^H y
        T sum = 0;
        for (Int i = 0; i < n; ++i) sum += conjugate(x[i]) * y[i];
        return sum;
    }
    // A reflection h = 1 - tau v v^H with h^H x = (beta, 0, 0, ...): x becomes that, and v, with a one in front, goes to `v`.
    static T reflect(Int n, T* x, T* v, Int step = 1) {
        T tau = 0;
        if (n > 0) {
            if (step == 1) {
                std::copy_n(x + 1, n - 1, v + 1);
            } else {
                for (Int i = 1; i < n; ++i) v[i] = x[i * size_t(step)];
            }
            const Int one = 1;
            HOST("larfg_", Size(&n), x, v + 1, Size(&one), &tau);
            for (Int i = 1; i < n; ++i) x[i * size_t(step)] = 0;
            v[0] = 1;
        }
        return tau;
    }
};

// The reflections of all sweeps. Sweep s has one for the rows from s + 1 on, for the next `band` of them, and so on; they lie
// one below the other in column s.
template <typename T>
class Reflections {
public:
    Reflections(Int n, Int band) : n(n), band(band), v_(room_for<T>(n, n)), tau_(room_for<T>(n, n / band + 1)) {}
    explicit operator bool() const { return v_ && tau_; }
    T* v(Int sweep, Int step) const { return at(v_.get(), n, sweep + 1 + step * band, sweep); }
    T& tau(Int sweep, Int step) const { return tau_[sweep + size_t(step) * n]; }
    const Int n, band;

private:
    Room<T> v_, tau_;
};

// How many steps sweep s has in a matrix of n rows
inline Int steps_of(Int n, Int band, Int sweep) { return (n - 1 - sweep + band - 1) / band; }

// Runs step(sweep, i) for all steps of n - 1 sweeps on several threads. A step needs the first i + 2 steps of the sweep before
// it. A thread takes `together` sweeps at a time, whose steps it does in turns: they need nearly the same numbers.
template <typename Step>
void chase(Int n, Int band, Int together, Step step) {
    const Int sweeps = n - 1, groups = (sweeps + together - 1) / together;
    const auto done = std::make_unique<std::atomic<Int>[]>(size_t(groups) + 1);  // steps of the last sweep of each group
    std::atomic<Int> next{0};
    host::Work(host::threads(), [&](size_t) {
        // Groups are taken in turn: whoever has the one before this one is at work.
        for (Int group; (group = next.fetch_add(1)) < groups;) {
            const Int first = group * together, count = std::min(together, sweeps - first);
            Int ready = group ? 0 : n;
            const Int all = group ? steps_of(n, band, first - 1) : 0;
            for (Int time = 0;; ++time) {
                bool any = false;
                for (Int i = 0; i < count; ++i) {
                    const Int s = first + i, now = time - 2 * i;
                    if (now >= steps_of(n, band, s)) {
                        continue;
                    }
                    any = true;
                    if (now < 0) {
                        break;
                    }
                    if (i == 0) {
                        for (Int spins = 0; ready < std::min(now + 2, all); ++spins) {
                            if (ready = done[group - 1].load(std::memory_order_acquire); spins < 2000) {
                                _mm_pause();
                            } else {
                                std::this_thread::yield();
                            }
                        }
                    }
                    step(s, now);
                    if (i == count - 1) {
                        done[group].store(now + 1, std::memory_order_release);
                    }
                }
                if (!any) break;
            }
        }
    }).wait();
}

// The product of the reflections that `width` sweeps, from `first` on, have for step `step`: i - v t v^H for `rows` rows from
// `row` on. All reflections of the sweeps are the product of these blocks, and the one for the first rows comes first when it
// is applied: it is the last factor.
template <typename T>
struct Block {
    Int row, rows, columns;

    Block(const Reflections<T>& q, Int width, Int first, Int step)
        : row(first + 1 + step * q.band),
          rows(std::min(q.band + width - 1, q.n - row)),
          columns(std::min({width, q.n - 1 - first, rows})) {}

    // v has room for high x width numbers, and t for width x width
    void make(const Reflections<T>& q, Int width, Int first, Int step, T* v, Int high, T* t) const {
        T tau[256];
        for (Int j = 0; j < columns; ++j) {
            T* const to = v + size_t(j) * high;
            std::fill_n(to, rows, T(0));
            std::copy_n(q.v(first + j, step), std::min(q.band, rows - j), to + j);
            tau[j] = q.tau(first + j, step);
        }
        HOST("larft_", Char("F"), Char("C"), Size(&rows), Size(&columns), v, Size(&high), static_cast<T*>(tau), t, Size(&width), Length(1),
             Length(1));
    }

    // z = (i - v t v^H) z for `count` columns; w has room for width x count numbers
    void apply(Int width, const T* v, Int high, const T* t, Int count, T* z, Int ldz, T* w) const {
        const T one = 1;
        Small<T>::gemm('C', 'N', columns, count, rows, 1, v, high, z, ldz, 0, w, width);
        HOST("trmm_", Char("L"), Char("U"), Char("N"), Char("N"), Size(&columns), Size(&count), &one, t, Size(&width), w, Size(&width),
             Length(1), Length(1), Length(1), Length(1));
        Small<T>::gemm('N', 'N', rows, count, columns, -1, v, high, w, width, 1, z, ldz);
    }
};
inline Int width_of(Int band) { return std::max<Int>(16, band / 2); }

// z = q z for the product q of all reflections of the sweeps, the one of the first sweep on the left. z has n rows.
template <typename T>
bool apply_sweeps(const Reflections<T>& q, Int columns, T* z, Int ldz) {
    const Int n = q.n, band = q.band, WIDTH = width_of(band), high = band + WIDTH - 1;
    const Int groups = (n - 1 + WIDTH - 1) / WIDTH, most = steps_of(n, band, 0);
    constexpr Int BATCH = 8, WIDE = 64;  // groups of sweeps at a time; columns of z for one thread
    const auto v = room_for<T>(size_t(high) * WIDTH, size_t(most) * BATCH), t = room_for<T>(size_t(WIDTH) * WIDTH, size_t(most) * BATCH);
    const Int threads = (columns + WIDE - 1) / WIDE;
    const auto work = room_for<T>(size_t(WIDTH) * WIDE, threads);
    if (!v || !t || !work) {
        return false;
    }
    const OneThread one;
    const auto place = [&](Int group, Int step) { return size_t(group % BATCH) * most + step; };
    for (Int last = groups; last > 0;) {
        const Int begin = (last - 1) / BATCH * BATCH;
        host::Work(size_t(last - begin) * most, [&](size_t i) {
            const Int first = (begin + Int(i / most)) * WIDTH, step = Int(i % most);
            const Block<T> b(q, WIDTH, first, step);
            if (b.rows > 0) b.make(q, WIDTH, first, step, v.get() + i * high * WIDTH, high, t.get() + i * WIDTH * WIDTH);
        }).wait();
        host::Work(threads, [&](size_t thread) {
            const Int j = Int(thread) * WIDE, count = std::min(WIDE, columns - j);
            for (Int group = last - 1; group >= begin; --group) {
                for (Int step = 0; step < most; ++step) {
                    const Block<T> b(q, WIDTH, group * WIDTH, step);
                    if (b.rows <= 0) break;
                    const size_t i = place(group, step);
                    b.apply(WIDTH, v.get() + i * high * WIDTH, high, t.get() + i * WIDTH * WIDTH, count, at(z, ldz, b.row, j), ldz,
                            work.get() + thread * WIDTH * WIDE);
                }
            }
        }).wait();
        last = begin;
    }
    return true;
}

// The product of the reflections of `side` sweeps for `side` / band steps, block (group, part) of all of them, as a matrix u with
// at most 2 side rows. It is for the rows from 1 + (group + part) side on, `rows` of them; u is the unit matrix below them.
template <typename T>
void square_of(const Reflections<T>& q, Int side, Int group, Int part, Int rows, T* u, Int ldu) {
    const Int width = width_of(q.band), high = q.band + width - 1, start = 1 + (group + part) * side;
    thread_local std::vector<T> room;
    room.resize(size_t(width) * (high + width + ldu));
    T *const v = room.data(), *const t = v + size_t(width) * high, *const w = t + size_t(width) * width;
    std::vector<Int> from(rows), to(rows);  // which numbers of a row are not zero
    for (Int j = 0; j < rows; ++j) {
        std::fill_n(at(u, ldu, 0, j), rows, T(0));
        *at(u, ldu, j, j) = 1;
        from[j] = j;
        to[j] = j + 1;
    }
    const Int steps = side / q.band, sweeps = std::min(side, q.n - 1 - group * side);
    for (Int first = (sweeps - 1) / width * width; first >= 0; first -= width) {
        for (Int step = part * steps; step < (part + 1) * steps; ++step) {
            const Int sweep = group * side + first;
            Block<T> b(q, width, sweep, step);
            if (b.rows <= 0) break;
            b.columns = std::min(b.columns, sweeps - first);
            b.rows = std::min(b.rows, q.band + b.columns - 1);
            const Int row = b.row - start;
            const Int begin = *std::min_element(&from[row], &from[row] + b.rows), end = *std::max_element(&to[row], &to[row] + b.rows);
            std::fill_n(&from[row], b.rows, begin);
            std::fill_n(&to[row], b.rows, end);
            b.make(q, width, sweep, step, v, high, t);
            b.apply(width, v, high, t, end - begin, at(u, ldu, row, begin), ldu, w);
        }
    }
}

}  // namespace winblas
