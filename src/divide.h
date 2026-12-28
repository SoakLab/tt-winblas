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

// A problem is put together from two smaller ones: the vectors of its solution are q w, where q = [q1 0; 0 q2] has the ones of
// the smaller problems. Many of those stay as they are, others only turn in pairs, and the rest, `active`, all have a part in
// all vectors that belong to them.
template <typename T>
struct Merge {
    struct Rotation {  // Columns `first` and `second` of q become c first + s second and c second - s first.
        Int first, second;
        T c, s;
    };
    Int n, h;  // columns of q, and how many of them come from the first of the smaller problems
    std::vector<Rotation> rotations;
    std::vector<Int> active, still;
    std::vector<char> turned;

    // w has a row for each column of q in `needed`, first those of the first half, and a column for each vector in `made`.
    std::vector<Int> needed[2], made;
    std::vector<std::pair<Int, Int>> kept;  // column `first` of q is vector `second`

    Merge(Int n, Int h) : n(n), h(h), turned(n) {}
    void turn(Int first, Int second, T c, T s) {
        rotations.push_back({first, second, c, s});
        turned[first] = turned[second] = 1;
    }
    Int rows() const { return Int(needed[0].size() + needed[1].size()); }

    // order[p]: what vector p is, number i of the active ones or k + number i in `still`. If more than half of q is needed and
    // `whole` is set, w has all rows and columns.
    void arrange(const std::vector<Int>& order, bool whole) {
        const Int k = Int(active.size());
        std::vector<char> has_part(turned);
        for (const Int i : active) has_part[i] = 1;
        whole = whole && 2 * std::count(has_part.begin(), has_part.end(), 1) > n;
        row_.assign(n, 0);
        source_.clear();
        made.clear();
        kept.clear();
        needed[0].clear();
        needed[1].clear();
        for (Int i = 0, rows = 0; i < n; ++i) {
            if (whole || has_part[i]) {
                needed[i >= h].push_back(i);
                row_[i] = rows++;
            }
        }
        for (Int p = 0; p < n; ++p) {
            const Int i = order[p];
            if (i < k || whole || turned[still[i - k]]) {
                made.push_back(p);
                source_.push_back(i);
            } else {
                kept.push_back({still[i - k], p});
            }
        }
    }

    // x: a column for each vector that the active ones have a part in
    void weights(const T* x, T* w) const {
        const Int k = Int(active.size()), rows = this->rows();
        over_columns(Int(source_.size()), [&](Int c) {
            T* const to = at(w, rows, 0, c);
            std::fill_n(to, rows, T(0));
            const Int j = source_[c];
            if (j >= k) {
                to[row_[still[j - k]]] = 1;
            } else {
                for (Int i = 0; i < k; ++i) to[row_[active[i]]] = *at(x, k, i, j);
            }
            for (auto r = rotations.rbegin(); r != rotations.rend(); ++r) {
                T &first = to[row_[r->first]], &second = to[row_[r->second]];
                const T before = first;
                first = r->c * before - r->s * second;
                second = r->s * before + r->c * second;
            }
        });
    }

private:
    std::vector<Int> row_, source_;  // of w, for a column of q; and of each column of w
};

constexpr Int TOGETHER = 16;  // columns for a thread at a time
template <typename Each>
void over_blocks_of(Int k, Each each) {
    host::Work(size_t((k + TOGETHER - 1) / TOGETHER), [&](size_t block) {
        each(Int(block), Int(block) * TOGETHER, std::min(k, Int(block + 1) * TOGETHER));
    }).wait();
}
// The product of all rows of a k by k matrix: factor(j, f) multiplies f by the numbers of column j.
template <typename T, typename Factor>
std::vector<T> product_of_rows(Int k, Factor factor) {
    const Int blocks = (k + TOGETHER - 1) / TOGETHER;
    std::vector<T> factors(size_t(blocks) * k, T(1)), all(k, T(1));
    over_blocks_of(k, [&](Int block, Int first, Int end) {
        for (Int j = first; j < end; ++j) factor(j, &factors[size_t(block) * k]);
    });
    for (Int block = 0; block < blocks; ++block) {
        for (Int i = 0; i < k; ++i) all[i] *= factors[size_t(block) * k + i];
    }
    return all;
}

// The change of rank one: eigenvalues d of the two halves, both in rising order; z and rho > 0 with t = q (d + rho z z^T) q^T.
// Then d gets the ones of t in rising order, and `merge` and w how their eigenvectors come from q.
template <typename T>
bool rank_one(T* d, std::vector<T>& z, T rho, bool whole, T* w, Merge<T>& merge) {
    const Int n = merge.n;
    std::vector<Int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::inplace_merge(order.begin(), order.begin() + merge.h, order.end(), [&](Int a, Int b) { return d[a] < d[b]; });
    T largest = 0, weight = 0;
    for (Int i = 0; i < n; ++i) {
        largest = std::max(largest, std::abs(d[i]));
        weight = std::max(weight, std::abs(z[i]));
    }
    const T little = 8 * (std::numeric_limits<T>::epsilon() / 2) * std::max(largest, rho * weight);

    // An eigenvalue of a half stays one of t if its number in z is next to nothing. If two are nearly the same, a rotation of
    // their eigenvectors makes one of the two numbers 0.
    auto &active = merge.active, &still = merge.still;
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
                merge.turn(before, j, c, s);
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
        poles[i] = d[active[i]];
        weights[i] = z[active[i]];
    }
    const auto differences = room_for<T>(k, k);  // pole i - root j
    if (!differences) {
        return false;
    }
    T* const delta = differences.get();
    std::atomic<bool> good = true;
    over_blocks_of(k, [&](Int, Int first, Int end) {
        for (Int j = first; j < end; ++j) {
            const Int which = j + 1;
            Int info = 0;
            HOST("laed4_", Size(&k), Size(&which), poles.data(), weights.data(), at(delta, k, 0, j), &rho, &roots[j], &info);
            if (info) good = false;
        }
    });
    if (!good) {
        return false;
    }
    if (k > 2) {  // For fewer of them laed4 returns the eigenvectors.
        // The z for which these roots are exact: with it the eigenvectors are orthogonal, however close the roots are.
        std::vector<T> sum = product_of_rows<T>(k, [&](Int j, T* f) {
            const T* const x = at(delta, k, 0, j);
            const T pole = poles[j];
            for (Int i = 0; i < j; ++i) f[i] *= x[i] / (poles[i] - pole);
            f[j] *= x[j];
            for (Int i = j + 1; i < k; ++i) f[i] *= x[i] / (poles[i] - pole);
        });
        for (Int i = 0; i < k; ++i) sum[i] = std::copysign(std::sqrt(-sum[i]), weights[i]);
        over_columns(k, [&](Int j) {
            T* const x = at(delta, k, 0, j);
            for (Int i = 0; i < k; ++i) x[i] = sum[i] / x[i];
            const T size = std::sqrt(sum_of_squares(k, x));
            for (Int i = 0; i < k; ++i) x[i] /= size;
        });
    }

    std::vector<std::pair<T, Int>> all;
    for (Int j = 0; j < k; ++j) all.push_back({roots[j], j});
    for (Int i = 0; i < n - k; ++i) all.push_back({d[still[i]], k + i});
    std::sort(all.begin(), all.end());
    for (Int p = 0; p < n; ++p) {
        d[p] = all[p].first;
        order[p] = all[p].second;
    }
    merge.arrange(order, whole);
    merge.weights(delta, w);
    return true;
}

// to = [q1 0; 0 q2] w, and the columns of q that are vectors as they are
template <typename T>
bool put_together(const Merge<T>& merge, const T* q, Int ldq, const T* w, T* to, Int ld) {
    const Int n = merge.n, h = merge.h, made = Int(merge.made.size()), all = merge.rows();
    for (Int half = 0; half < 2; ++half) {
        const auto& needed = merge.needed[half];
        const Int first = half ? h : 0, rows = half ? n - h : h, k = Int(needed.size());
        const T* const weights = w + (half ? merge.needed[0].size() : 0);
        const T* const from = at(q, ldq, first, 0);
        const auto on_card = [&] {
            const Matrix left = Real<T>::allocate(tiles(made), tiles(k)), right = Real<T>::allocate(tiles(k), tiles(rows)),
                         result = Real<T>::allocate(tiles(made), tiles(rows));
            host::send<T>({weights, size_t(made), size_t(k), size_t(all)}, left);
            host::send<T>({from, size_t(k), size_t(rows), size_t(ldq), needed.data()}, right);
            Real<T>::multiply(Real<T>::cut(left, Side::ROW), Real<T>::cut(right, Side::COLUMN), result);
            host::fetch<T>(result, {at(to, ld, first, 0), size_t(made), size_t(rows), size_t(ld), merge.made.data()}, 1, 0);
            return true;
        };
        if (!(made && k && worth<T>(rows, made, k) && try_card(on_card))) {
            const auto some = room_for<T>(rows, k), result = room_for<T>(rows, made);
            if (!some || !result) {
                return false;
            }
            over_columns(k, [&](Int i) { std::copy_n(at(from, ldq, 0, needed[i]), rows, at(some.get(), rows, 0, i)); });
            product<T>('N', 'N', rows, made, k, T(1), some.get(), rows, weights, all, T(0), result.get(), rows);
            over_columns(made, [&](Int j) { std::copy_n(at(result.get(), rows, 0, j), rows, at(to, ld, first, merge.made[j])); });
        }
        over_columns(Int(merge.kept.size()), [&](Int j) {
            const auto [column, p] = merge.kept[j];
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

// The same for all vectors and with a result that stays on the card: `kept` gets z^T without its first column, and z nothing but
// its first row. h - 1 is a multiple of 32.
template <typename T>
bool put_together_on_card(const Merge<T>& merge, const T* q, Int ldq, const T* w, T* z, Int ldz, Kept& kept) {
    const Int n = merge.n, h = merge.h;
    if (!try_card([&] {
            const Int rows = tiles(n), low = h / 32;
            if (7 * sizeof(T) * 1024 * rows * rows > card::free_memory()) {
                throw Refused("there is no room for the matrix on the card");
            }
            const Matrix result = Real<T>::allocate(rows, tiles(n - 1));
            for (Int part = 0; part < 2; ++part) {
                const Int begin = part ? h : 0, k = part ? n - h : h, skip = !part;
                const Matrix left = Real<T>::allocate(rows, tiles(k)), right = Real<T>::allocate(tiles(k), tiles(k - skip));
                host::send<T>({w + begin, size_t(n), size_t(k), size_t(n)}, left);
                host::send<T>({at(q, ldq, begin + skip, begin), size_t(k), size_t(k - skip), size_t(ldq)}, right);
                const Matrix place = result.part(0, part ? low : 0, rows, right.columns);
                Real<T>::multiply(Real<T>::cut(left, Side::ROW), Real<T>::cut(right, Side::COLUMN), place);
            }
            kept.m = result;
            return true;
        })) {
        return false;
    }
    std::vector<T> row(h);
    for (Int j = 0; j < h; ++j) row[j] = q[size_t(j) * ldq];
    const Int one_step = 1;
    const T one = 1, zero = 0;
    HOST("gemv_", Char("T"), Size(&h), Size(&n), &one, w, Size(&n), row.data(), Size(&one_step), &zero, z, Size(&ldz), Length(1));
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
            Merge<T> merge(size, h);
            const bool stay = level == 0 && kept && worth<T>(n, n, n);
            if (!rank_one<T>(d + first, weights, 2 * std::abs(joint), stay, w.get(), merge)) {
                return false;
            }
            if (stay && merge.rows() == n && put_together_on_card<T>(merge, q, ldf, w.get(), z, ldz, *kept)) {
                return true;
            }
            if (!put_together<T>(merge, q, ldf, w.get(), at(to, ldt, first, first), ldt)) {
                return false;
            }
        }
        std::swap(from, to);
        std::swap(ldf, ldt);
    }
    return true;
}

}  // namespace winblas
