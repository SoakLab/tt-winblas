// SPDX-License-Identifier: Apache-2.0
// What the products of whole numbers of all sizes have in common
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>

#include "card.h"
#include "host.h"
#include "library.h"
#include "products.h"

namespace winblas {

// Product t on the card, which needs `room` bytes of its memory: on_card(t, reached). If that is too much, again(part) for two
// parts of the result. What the card has not done when it has an error, the PC does: on_pc(t)
template <typename Task>
void share(
    const Task& t, uint64_t room, void (*on_card)(const Task&, host::Reached&), void (*on_pc)(const Task&), void (*again)(const Task&)) {
    bool large = false;
    host::Reached reached;
    if (try_card([&] {
            large = room > card::free_memory();
            if (!large) {
                on_card(t, reached);
            }
            return !large;
        })) {
        return;
    }
    const Int most = std::max(t.m, t.n);
    if (large && most > 32) {
        const Int h = half(most);
        const bool across = t.n == most;
        again(across ? t.part(0, t.m, 0, h) : t.part(0, h, 0, t.n));
        again(across ? t.part(0, t.m, h, t.n - h) : t.part(h, t.m - h, 0, t.n));
        return;
    }
    // What is there stays: with beta it can't be done twice.
    const Int column = std::min(t.n, Int(32 * reached.row)), row = std::min(t.m, Int(32 * reached.column));
    const Int next = row ? std::min(t.n, column + 32) : column;
    on_pc(t.part(row, t.m - row, column, next - column));
    on_pc(t.part(0, t.m, next, t.n - next));
}

inline char up(const char* c) { return char(std::toupper(static_cast<unsigned char>(*c))); }

// Tells the caller which argument is wrong, in the way of BLAS
inline void report(std::string name, Int argument) {
    static auto* const host = on_host<void(const char*, const Int*, size_t)>("xerbla_");
    if (name.rfind("cblas_", 0) != 0) {
        name.erase(name.find_last_not_of('_') + 1);
        std::transform(name.begin(), name.end(), name.begin(), [](char c) { return up(&c); });
    }
    host(name.data(), &argument, name.size());
}

// Makes the programs for products of 32-bit whole numbers
void prepare_long_integers();

}  // namespace winblas
