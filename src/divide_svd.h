// SPDX-License-Identifier: Apache-2.0
// Singular values and vectors of a real matrix b with one diagonal above the main one, by divide and conquer: without the row in
// its middle, b is two smaller matrices of this kind, each with one column more than it has rows. In the vectors of these two
// b has nothing but a diagonal and that row, and the singular values of such a matrix are the roots of one equation.
//
// M. Gu, S. C. Eisenstat, "A divide-and-conquer algorithm for the bidiagonal SVD", SIAM J. Matrix Anal. Appl. 16 (1995), 79-92.
#pragma once

#include "divide.h"

namespace winblas {

// Row h - 1 of a matrix of n rows and n + more columns is z v^T, the singular values d of the halves above and below it are in
// rising order each, and v has the null vector of the half above in column h - 1, that of the half below in column n if there is
// one more. d gets the singular values in rising order, or falling if `falling`. The vectors come from the ones of the halves as
// merge_u and w_u, merge_v and w_v say. If there is one more column, the last one of v is the null vector of the whole matrix
// then. use(merge, w) is called for u first and then for v: w is in the same place for both.
template <typename T, typename Use>
bool row_between(Int n, Int h, bool more, T* d, std::vector<T>& z, bool falling, bool whole, T* w, Use use) {
    const Int middle = h - 1;
    Merge<T> merge_u(n, h), merge_v(n + more, h);
    T largest = std::max(std::abs(z[n + more]), std::abs(z[n + more + 1]));  // the two numbers of the row
    for (Int i = 0; i < n; ++i) {
        if (i != middle) largest = std::max(largest, std::abs(d[i]));
    }
    const T little = 64 * (std::numeric_limits<T>::epsilon() / 2) * largest;

    if (more) {  // One vector for which b is z v^T alone, and one for which it is 0
        const T size = std::hypot(z[middle], z[n]);
        if (size > 0) {
            merge_v.turn(middle, n, z[middle] / size, z[n] / size);
        }
        z[middle] = size;
        z[n] = 0;
    }
    if (std::abs(z[middle]) <= little) {
        z[middle] = std::copysign(little, z[middle]);
    }

    std::vector<Int> order;
    for (Int i = 0; i < n; ++i) {
        if (i != middle) order.push_back(i);
    }
    std::inplace_merge(order.begin(), order.begin() + middle, order.end(), [&](Int a, Int b) { return d[a] < d[b]; });
    std::vector<Int> active{middle}, still;
    Int before = -1;
    for (const Int j : order) {
        if (std::abs(z[j]) <= little) {
            still.push_back(j);
            continue;
        }
        if (before >= 0) {
            if (d[j] - d[before] <= little) {
                const T size = std::hypot(z[j], z[before]), c = z[j] / size, s = -z[before] / size;
                z[j] = size;
                z[before] = 0;
                merge_u.turn(before, j, c, s);
                merge_v.turn(before, j, c, s);
                still.push_back(before);
            } else {
                active.push_back(before);
            }
        }
        before = j;
    }
    if (before >= 0) {
        active.push_back(before);
    }

    const Int k = Int(active.size());
    std::vector<T> poles(k), weights(k), roots(k);
    for (Int i = 0; i < k; ++i) {
        poles[i] = i ? d[active[i]] : T(0);
        weights[i] = z[active[i]];
    }
    if (k > 1) {
        poles[1] = std::max(poles[1], little / 2);
    }
    const auto less = room_for<T>(k, k), sums = room_for<T>(k, k);  // pole i - root j, and pole i + root j
    if (!less || !sums) {
        return false;
    }
    if (k == 1) {
        roots[0] = std::abs(weights[0]);
        less[0] = 1;
        sums[0] = std::copysign(T(1), weights[0]);
    } else {
        const T size = std::sqrt(sum_of_squares(k, weights.data())), rho = size * size;
        for (T& x : weights) x /= size;
        std::atomic<bool> good = true;
        over_blocks_of(k, [&](Int, Int first, Int end) {
            for (Int j = first; j < end; ++j) {
                const Int which = j + 1;
                Int info = 0;
                HOST("lasd4_", Size(&k), Size(&which), poles.data(), weights.data(), at(less.get(), k, 0, j), &rho, &roots[j],
                     at(sums.get(), k, 0, j), &info);
                if (info) good = false;
            }
        });
        if (!good) {
            return false;
        }
        // The row for which these roots are exact: with it the vectors are orthogonal, however close the roots are.
        std::vector<T> row = product_of_rows<T>(k, [&](Int j, T* f) {
            const T *const x = at(less.get(), k, 0, j), *const y = at(sums.get(), k, 0, j);
            const auto part = [&](Int first, Int end, T pole) {
                for (Int i = first; i < end; ++i) f[i] *= x[i] * y[i] / (poles[i] - pole) / (poles[i] + pole);
            };
            if (j == k - 1) {
                for (Int i = 0; i < k; ++i) f[i] *= x[i] * y[i];
            } else {
                part(0, j + 1, poles[j + 1]);
                part(j + 1, k, poles[j]);
            }
        });
        for (Int i = 0; i < k; ++i) row[i] = std::copysign(std::sqrt(std::abs(row[i])), weights[i]);
        over_columns(k, [&](Int j) {
            T *const u = at(less.get(), k, 0, j), *const v = at(sums.get(), k, 0, j);
            for (Int i = 0; i < k; ++i) {
                v[i] = row[i] / u[i] / v[i];
                u[i] = poles[i] * v[i];
            }
            u[0] = -1;
            for (T* const x : {u, v}) {
                const T length = std::sqrt(sum_of_squares(k, x));
                for (Int i = 0; i < k; ++i) x[i] /= length;
            }
        });
    }

    std::vector<std::pair<T, Int>> all;
    for (Int j = 0; j < k; ++j) all.push_back({roots[j], j});
    for (Int i = 0; i < n - k; ++i) all.push_back({d[still[i]], k + i});
    std::sort(all.begin(), all.end());
    if (falling) {
        std::reverse(all.begin(), all.end());
    }
    order.assign(n, 0);
    for (Int p = 0; p < n; ++p) {
        d[p] = all[p].first;
        order[p] = all[p].second;
    }
    for (Merge<T>* const merge : {&merge_u, &merge_v}) {
        merge->active = active;
        merge->still = still;
    }
    merge_u.arrange(order, whole);
    merge_u.weights(less.get(), w);
    if (!use(merge_u, w, 0)) {
        return false;
    }
    if (more) {  // the null vector
        merge_v.still.push_back(n);
        order.push_back(n);
    }
    merge_v.arrange(order, whole);
    merge_v.weights(sums.get(), w);
    return use(merge_v, w, 1);
}

// b = u diag(d) v^T for the diagonal d and the one above it, e; both are spoiled, and d gets the singular values in falling
// order. With `kept_u` and `kept_v`, the vectors may stay on the card instead: these get u^T and v^T without their first columns
// then, and u and v nothing but their first rows.
template <typename T>
bool divide_and_conquer_svd(Int n, T* d, T* e, T* u, Int ldu, T* v, Int ldv, Kept* kept_u, Kept* kept_v) {
    constexpr Int SMALLEST = 256;
    struct Part {
        Int first, size;
        bool more;  // It has one more column than it has rows, unless it is at the end.
    };
    std::vector<std::vector<Part>> levels{{{0, n, false}}};
    const auto upper = [&](const Part& p, bool top) { return half(p.size) + (top && p.size > 64); };  // rows until the one between
    while (levels.back()[0].size > SMALLEST) {
        std::vector<Part> next;
        for (const Part& p : levels.back()) {
            const Int h = upper(p, levels.size() == 1);
            next.push_back({p.first, h - 1, true});
            next.push_back({p.first + h, p.size - h, p.more});
        }
        levels.push_back(next);
    }
    const auto other_u = room_for<T>(n, n), other_v = room_for<T>(n, n), w = room_for<T>(n, n);
    if (!other_u || !other_v || !w) {
        return false;
    }
    struct Side {
        T *from, *to;
        Int ldf, ldt;
    } sides[2] = {{u, other_u.get(), ldu, n}, {v, other_v.get(), ldv, n}};
    if (levels.size() % 2 == 0) {
        for (Side& s : sides) {
            std::swap(s.from, s.to);
            std::swap(s.ldf, s.ldt);
        }
    }
    T most = 0;
    for (Int i = 0; i < n; ++i) most = std::max({most, std::abs(d[i]), i + 1 < n ? std::abs(e[i]) : T(0)});
    const T least = std::numeric_limits<T>::epsilon() / 2 * most;
    for (Int i = 0; i < n; ++i) {  // The functions of LAPACK for this expect no zeros on the diagonal.
        if (std::abs(d[i]) < least) d[i] = std::copysign(least, d[i]);
    }

    const auto& leaves = levels.back();
    std::atomic<bool> good = true;
    {
        const OneThread one;
        host::Work(leaves.size(), [&](size_t i) {
            const auto [first, size, more] = leaves[i];
            const Int columns = size + more, extra = more, smallest = 25;
            std::vector<T> work(3 * size_t(columns) * columns + 2 * columns), left(size_t(size) * size), right(size_t(columns) * columns);
            std::vector<Int> numbers(8 * size), order(size);
            for (Int j = 0; j < size; ++j) left[size_t(j) * size + j] = 1;
            for (Int j = 0; j < columns; ++j) right[size_t(j) * columns + j] = 1;
            Int info = 0;
            HOST("lasd0_", Size(&size), Size(&extra), d + first, e + first, left.data(), Size(&size), right.data(), Size(&columns),
                 Size(&smallest), numbers.data(), work.data(), &info);
            if (info) good = false;
            std::iota(order.begin(), order.end(), 0);
            const bool falling = levels.size() == 1;
            std::sort(order.begin(), order.end(), [&](Int a, Int b) {
                return falling ? d[first + a] > d[first + b] : d[first + a] < d[first + b];
            });
            for (Int j = 0; j < size; ++j) work[j] = d[first + order[j]];
            std::copy_n(work.data(), size, d + first);
            for (Int j = 0; j < columns; ++j) {
                const Int from = j < size ? order[j] : j;
                if (j < size) {
                    std::copy_n(&left[size_t(from) * size], size, at(sides[0].from, sides[0].ldf, first, first + j));
                }
                T* const to = at(sides[1].from, sides[1].ldf, first, first + j);
                for (Int c = 0; c < columns; ++c) to[c] = right[size_t(c) * columns + from];
            }
        }).wait();
    }
    if (!good) {
        return false;
    }
    for (size_t level = levels.size() - 1; level-- > 0;) {
        for (const auto& [first, size, more] : levels[level]) {
            const Int h = upper({first, size, more}, level == 0), middle = first + h - 1, columns = size + more;
            // The row between the halves gets a vector of its own among the ones of the half above it.
            T *const q_u = at(sides[0].from, sides[0].ldf, first, first), *const q_v = at(sides[1].from, sides[1].ldf, first, first);
            for (Int i = 0; i < h; ++i) {
                *at(q_u, sides[0].ldf, i, h - 1) = 0;
                *at(q_u, sides[0].ldf, h - 1, i) = 0;
            }
            *at(q_u, sides[0].ldf, h - 1, h - 1) = 1;
            std::vector<T> z(columns + 2);
            for (Int j = 0; j < h; ++j) z[j] = d[middle] * *at(q_v, sides[1].ldf, h - 1, j);
            for (Int j = h; j < columns; ++j) z[j] = e[middle] * *at(q_v, sides[1].ldf, h, j);
            z[columns] = d[middle];
            z[columns + 1] = e[middle];
            const bool top = level == 0, stay = top && kept_u && kept_v && worth<T>(n, n, n);
            if (!row_between<T>(size, h, more, d + first, z, top, stay, w.get(), [&](const Merge<T>& merge, const T* weights, Int which) {
                    const Side& s = sides[which];
                    const T* const q = which ? q_v : q_u;
                    if (stay && merge.rows() == n &&
                        put_together_on_card<T>(merge, q, s.ldf, weights, which ? v : u, which ? ldv : ldu, which ? *kept_v : *kept_u)) {
                        return true;
                    }
                    return put_together<T>(merge, q, s.ldf, weights, at(s.to, s.ldt, first, first), s.ldt);
                })) {
                return false;
            }
        }
        for (Side& s : sides) {
            std::swap(s.from, s.to);
            std::swap(s.ldf, s.ldt);
        }
    }
    return true;
}

}  // namespace winblas
