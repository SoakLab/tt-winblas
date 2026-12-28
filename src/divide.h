// SPDX-License-Identifier: Apache-2.0
// Eigenvalues and eigenvectors of a real symmetric matrix t with one diagonal on each side of the main one, by divide and
// conquer: without the number that joins its two halves, and with that taken off the diagonal beside it, t is two smaller
// matrices of this kind and a change of rank one. From q1 and q2, the eigenvectors of the halves, those of t are
// [q1 0; 0 q2] w, where w comes from the roots of one equation: two products are most of the work.
//
// J. J. M. Cuppen, "A divide and conquer method for the symmetric tridiagonal eigenproblem", Numerische Mathematik 36 (1981),
// 177-195. M. Gu, S. C. Eisenstat, "A divide-and-conquer algorithm for the symmetric tridiagonal eigenproblem", SIAM J. Matrix
// Anal. Appl. 16 (1995), 172-191.
#pragma once

#include <algorithm>
#include <numeric>
#include <vector>

#include "keep.h"
#include "reflections.h"

namespace winblas {

// The sum of x[i]^2. One number after the other would be off by the rounding of all n additions.
template <typename T>
T sum_of_squares(Int n, const T* x) {
    constexpr Int LANES = 8, LENGTH = 128;
    T all = 0;
    for (Int first = 0; first < n; first += LENGTH) {
        T sums[LANES] = {};
        const Int end = std::min(n, first + LENGTH);
        Int i = first;
        for (; i + LANES <= end; i += LANES) {
            for (Int l = 0; l < LANES; ++l) sums[l] += x[i + l] * x[i + l];
        }
        for (; i < end; ++i) sums[0] += x[i] * x[i];
        for (Int step = LANES / 2; step > 0; step /= 2) {
            for (Int l = 0; l < step; ++l) sums[l] += sums[l + step];
        }
        all += sums[0];
    }
    return all;
}

// The change of rank one: eigenvalues d of the two halves, h of them in the first, both in rising order; z and rho > 0 with
// t = q (d + rho z z^T) q^T. Then d gets the ones of t in rising order, and their eigenvectors are q w but for a few columns that
// are eigenvectors as they are: w has a row for each column of q in `needed`, first those of the first half, and a column for
// each eigenvector in `made`. If more than half of q is needed and `whole` is set, w has all rows and columns.
struct Change {
    std::vector<Int> needed[2], made;
    std::vector<std::pair<Int, Int>> kept;  // column `first` of q is eigenvector `second`
    Int rows() const { return Int(needed[0].size() + needed[1].size()); }
};

template <typename T>
bool rank_one(Int n, Int h, T* d, std::vector<T>& z, T rho, bool whole, T* w, Change& change) {
    std::vector<Int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::inplace_merge(order.begin(), order.begin() + h, order.end(), [&](Int a, Int b) { return d[a] < d[b]; });
    T largest = 0, weight = 0;
    for (Int i = 0; i < n; ++i) {
        largest = std::max(largest, std::abs(d[i]));
        weight = std::max(weight, std::abs(z[i]));
    }
    const T little = 8 * (std::numeric_limits<T>::epsilon() / 2) * std::max(largest, rho * weight);

    // An eigenvalue of a half stays one of t if its number in z is next to nothing. If two are nearly the same, a rotation of
    // their eigenvectors makes one of the two numbers 0.
    struct Rotation {
        Int first, second;
        T c, s;
    };
    std::vector<Rotation> rotations;
    std::vector<Int> active, still;
    std::vector<char> turned(n);
    Int before = -1;
    for (const Int j : order) {
        if (rho * std::abs(z[j]) <= little) {
            still.push_back(j);
            continue;
        }
        if (before >= 0) {
            const T size = std::hypot(z[j], z[before]), c = z[j] / size, s = -z[before] / size, gap = d[j] - d[before];
            if (std::abs(gap * c * s) <= little) {
                z[j] = size;
                z[before] = 0;
                const T one = d[before] * c * c + d[j] * s * s;
                d[j] = d[before] * s * s + d[j] * c * c;
                d[before] = one;
                rotations.push_back({before, j, c, s});
                turned[before] = turned[j] = 1;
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
    std::vector<T> poles(k), weights(k), roots(k), sum(k, T(1));
    for (Int i = 0; i < k; ++i) {
        poles[i] = d[active[i]];
        weights[i] = z[active[i]];
    }
    const auto differences = room_for<T>(k, k);  // pole i - root j
    if (!differences) {
        return false;
    }
    T* const delta = differences.get();
    std::atomic<bool> good = true;
    constexpr Int TOGETHER = 16;
    const Int blocks = (k + TOGETHER - 1) / TOGETHER;
    host::Work(blocks, [&](size_t block) {
        for (Int j = Int(block) * TOGETHER; j < std::min(k, Int(block + 1) * TOGETHER); ++j) {
            const Int which = j + 1;
            Int info = 0;
            HOST("laed4_", Size(&k), Size(&which), poles.data(), weights.data(), at(delta, k, 0, j), &rho, &roots[j], &info);
            if (info) good = false;
        }
    }).wait();
    if (!good) {
        return false;
    }
    if (k > 2) {
        // The z for which these roots are exact: with it the eigenvectors are orthogonal, however close the roots are.
        std::vector<T> factors(size_t(blocks) * k, T(1));
        host::Work(blocks, [&](size_t block) {
            T* const f = &factors[block * k];
            for (Int j = Int(block) * TOGETHER; j < std::min(k, Int(block + 1) * TOGETHER); ++j) {
                const T* const x = at(delta, k, 0, j);
                const T pole = poles[j];
                for (Int i = 0; i < j; ++i) f[i] *= x[i] / (poles[i] - pole);
                f[j] *= x[j];
                for (Int i = j + 1; i < k; ++i) f[i] *= x[i] / (poles[i] - pole);
            }
        }).wait();
        for (Int block = 0; block < blocks; ++block) {
            for (Int i = 0; i < k; ++i) sum[i] *= factors[size_t(block) * k + i];
        }
        for (Int i = 0; i < k; ++i) sum[i] = std::copysign(std::sqrt(-sum[i]), weights[i]);
    }

    // Where the eigenvalues are in rising order
    std::vector<std::pair<T, Int>> all;
    for (Int j = 0; j < k; ++j) all.push_back({roots[j], j});
    for (Int i = 0; i < n - k; ++i) all.push_back({d[still[i]], k + i});
    std::sort(all.begin(), all.end());
    std::vector<Int> place(n);
    for (Int p = 0; p < n; ++p) place[all[p].second] = p;
    change = {};
    std::vector<char> has_part(turned);
    for (Int i : active) has_part[i] = 1;
    whole = whole && 2 * std::count(has_part.begin(), has_part.end(), 1) > n;
    std::vector<Int> row(n);  // of w, for a column of q
    Int rows = 0;
    for (Int i = 0; i < n; ++i) {
        if (whole || has_part[i]) {
            change.needed[i >= h].push_back(i);
            row[i] = rows++;
        }
    }
    std::vector<Int> source;  // of each column of w: a root, or k + a number in `still`
    for (Int p = 0; p < n; ++p) {
        const auto [value, i] = all[p];
        d[p] = value;
        if (i < k || whole || turned[still[i - k]]) {
            change.made.push_back(p);
            source.push_back(i);
        } else {
            change.kept.push_back({still[i - k], p});
        }
    }
    over_columns(Int(source.size()), [&](Int c) {
        T* const to = at(w, rows, 0, c);
        std::fill_n(to, rows, T(0));
        const Int j = source[c];
        if (j >= k) {
            to[row[still[j - k]]] = 1;
        } else {
            T* const x = at(delta, k, 0, j);
            if (k > 2) {
                for (Int i = 0; i < k; ++i) x[i] = sum[i] / x[i];
                const T size = std::sqrt(sum_of_squares(k, x));
                for (Int i = 0; i < k; ++i) x[i] /= size;
            }
            for (Int i = 0; i < k; ++i) to[row[active[i]]] = x[i];
        }
        for (auto r = rotations.rbegin(); r != rotations.rend(); ++r) {
            T &first = to[row[r->first]], &second = to[row[r->second]];
            const T before = first;
            first = r->c * before - r->s * second;
            second = r->s * before + r->c * second;
        }
    });
    return true;
}

// The eigenvectors that rank_one() is about, from [q1 0; 0 q2] and w
template <typename T>
bool put_together(Int n, Int h, const T* q, Int ldq, const T* w, const Change& change, T* to, Int ld) {
    const Int made = Int(change.made.size()), all = change.rows();
    for (Int half = 0; half < 2; ++half) {
        const auto& needed = change.needed[half];
        const Int first = half ? h : 0, rows = half ? n - h : h, k = Int(needed.size());
        const T* const weights = w + (half ? change.needed[0].size() : 0);
        const T* const from = at(q, ldq, first, 0);
        const auto on_card = [&] {
            const Matrix left = Real<T>::allocate(tiles(made), tiles(k)), right = Real<T>::allocate(tiles(k), tiles(rows)),
                         result = Real<T>::allocate(tiles(made), tiles(rows));
            host::send<T>({weights, size_t(made), size_t(k), size_t(all)}, left);
            host::send<T>({from, size_t(k), size_t(rows), size_t(ldq), needed.data()}, right);
            Real<T>::multiply(Real<T>::cut(left, Side::ROW), Real<T>::cut(right, Side::COLUMN), result);
            host::fetch<T>(result, {at(to, ld, first, 0), size_t(made), size_t(rows), size_t(ld), change.made.data()}, 1, 0);
            return true;
        };
        if (!(made && k && worth<T>(rows, made, k) && try_card(on_card))) {
            const auto some = room_for<T>(rows, k), result = room_for<T>(rows, made);
            if (!some || !result) {
                return false;
            }
            over_columns(k, [&](Int i) { std::copy_n(at(from, ldq, 0, needed[i]), rows, at(some.get(), rows, 0, i)); });
            product<T>('N', 'N', rows, made, k, T(1), some.get(), rows, weights, all, T(0), result.get(), rows);
            over_columns(made, [&](Int j) { std::copy_n(at(result.get(), rows, 0, j), rows, at(to, ld, first, change.made[j])); });
        }
        over_columns(Int(change.kept.size()), [&](Int j) {
            const auto [column, p] = change.kept[j];
            T* const target = at(to, ld, first, p);
            if ((column >= h) == bool(half)) {
                std::copy_n(at(from, ldq, 0, column), rows, target);
            } else {
                std::fill_n(target, rows, T(0));
            }
        });
    }
    return true;
}

// Eigenvalues of t in rising order to d, and its eigenvectors to z. d: the diagonal, e: the one beside it, which is spoiled.
// With `kept`, they may stay on the card instead: it gets z^T without its first column then, and z nothing but its first row.
template <typename T>
bool divide_and_conquer(Int n, T* d, T* e, T* z, Int ldz, Kept* kept) {
    constexpr Int SMALLEST = 512;
    std::vector<std::vector<Int>> levels{{0, n}};  // where the parts begin, from the whole matrix to the smallest ones
    while (levels.back()[1] > SMALLEST) {
        std::vector<Int> next{0};
        const auto& last = levels.back();
        for (size_t i = 0; i + 1 < last.size(); ++i) {
            // The first row of z stays off the card, so whole tiles begin at the second one.
            next.insert(next.end(), {last[i] + half(last[i + 1] - last[i]) + (levels.size() == 1), last[i + 1]});
        }
        levels.push_back(next);
    }
    const auto other = room_for<T>(n, n), w = room_for<T>(n, n);
    if (!other || !w) {
        return false;
    }
    T* from = levels.size() % 2 ? z : other.get();
    Int ldf = levels.size() % 2 ? ldz : n;
    T* to = levels.size() % 2 ? other.get() : z;
    Int ldt = levels.size() % 2 ? n : ldz;
    const auto& leaves = levels.back();
    for (size_t i = 1; i + 1 < leaves.size(); ++i) {
        const T joint = std::abs(e[leaves[i] - 1]);
        d[leaves[i] - 1] -= joint;
        d[leaves[i]] -= joint;
    }
    std::atomic<bool> good = true;
    {
        const OneThread one;
        host::Work(leaves.size() - 1, [&](size_t i) {
            const Int first = leaves[i], size = leaves[i + 1] - first;
            std::vector<T> work(1 + 4 * size_t(size) + size_t(size) * size);
            std::vector<Int> numbers(3 + 5 * size);
            const Int all = Int(work.size()), whole = Int(numbers.size());
            Int info = 0;
            HOST("stedc_", Char("I"), Size(&size), d + first, e + first, at(from, ldf, first, first), Size(&ldf), work.data(), Size(&all),
                 numbers.data(), Size(&whole), &info, Length(1));
            if (info) good = false;
        }).wait();
    }
    if (!good) {
        return false;
    }
    for (size_t level = levels.size() - 1; level-- > 0;) {
        const auto &parts = levels[level], &below = levels[level + 1];
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            const Int first = parts[i], size = parts[i + 1] - first, h = below[2 * i + 1] - first;
            const T* const q = at(from, ldf, first, first);
            const T joint = e[first + h - 1], half = std::sqrt(T(0.5));
            std::vector<T> weights(size);
            for (Int j = 0; j < h; ++j) weights[j] = half * *at(q, ldf, h - 1, j);
            for (Int j = h; j < size; ++j) weights[j] = (joint < 0 ? -half : half) * *at(q, ldf, h, j);
            Change change;
            const bool stay = level == 0 && kept && worth<T>(n, n, n);
            if (!rank_one<T>(size, h, d + first, weights, 2 * std::abs(joint), stay, w.get(), change)) {
                return false;
            }
            if (stay && change.rows() == n && try_card([&] {
                    const Int rows = tiles(n), low = h / 32;
                    if (7 * sizeof(T) * 1024 * rows * rows > card::free_memory()) {
                        throw Refused("there is no room for the matrix on the card");
                    }
                    const Matrix result = Real<T>::allocate(rows, tiles(n - 1));
                    for (Int part = 0; part < 2; ++part) {
                        const Int begin = part ? h : 0, k = part ? n - h : h, skip = !part;
                        const Matrix left = Real<T>::allocate(rows, tiles(k)), right = Real<T>::allocate(tiles(k), tiles(k - skip));
                        host::send<T>({w.get() + begin, size_t(n), size_t(k), size_t(n)}, left);
                        host::send<T>({at(q, ldf, begin + skip, begin), size_t(k), size_t(k - skip), size_t(ldf)}, right);
                        const Matrix place = result.part(0, part ? low : 0, rows, right.columns);
                        Real<T>::multiply(Real<T>::cut(left, Side::ROW), Real<T>::cut(right, Side::COLUMN), place);
                    }
                    kept->m = result;
                    return true;
                })) {
                std::vector<T> row(n);
                for (Int j = 0; j < h; ++j) row[j] = q[size_t(j) * ldf];
                const Int one_step = 1;
                const T one = 1, zero = 0;
                HOST("gemv_", Char("T"), Size(&h), Size(&n), &one, w.get(), Size(&n), row.data(), Size(&one_step), &zero, z, Size(&ldz),
                     Length(1));
                return true;
            }
            if (!put_together<T>(size, h, q, ldf, w.get(), change, at(to, ldt, first, first), ldt)) {
                return false;
            }
        }
        std::swap(from, to);
        std::swap(ldf, ldt);
    }
    return true;
}

}  // namespace winblas
