// SPDX-License-Identifier: Apache-2.0
// For functions that leave their matrices on the card between products
#pragma once

#include "engine.h"
#include "host.h"
#include "library.h"

namespace winblas {

// A matrix that stays in the memory of the card between calls of try_card()
struct Kept {
    Matrix m;
    Kept() = default;
    Kept(const Kept&) = delete;
    ~Kept() {
        std::lock_guard lock(card_mutex());
        m = {};
    }
};

}  // namespace winblas
