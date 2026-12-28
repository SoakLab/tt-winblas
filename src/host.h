// SPDX-License-Identifier: Apache-2.0
// The memory of the PC: threads, and matrices on their way to the card and back
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

#include "card.h"

namespace winblas::host {

size_t threads();  // how many work at the same time

// Runs work(i) for i in [0, n) on several threads; the object waits for all of them when it goes
class Work {
public:
    Work() = default;
    Work(size_t n, std::function<void(size_t)> work);
    ~Work() { wait(); }
    Work(Work&&) = default;
    Work& operator=(Work&& other);
    void wait();
    struct State;

private:
    std::shared_ptr<State> state_;
};

// An array of numbers of type T: `count` lines of `length` numbers that begin `step` numbers apart. In Fortran these are the
// columns of a matrix. On the card they become rows. With `which`, line i is number which[i] of them.
template <typename T>
struct Lines {
    T* data;
    size_t count, length, step;
    const int32_t* which = nullptr;

    T* line(size_t i) const { return data + (which ? size_t(which[i]) : i) * step; }
};

template <typename T>
constexpr uint32_t WORDS = sizeof(T) / 4;  // pages of a tile

// The matrix in the memory of the card, with zeros up to whole tiles
template <typename T>
void send(const Lines<const T>& x, const Matrix& to);

// to = alpha * from + beta * to; what is in `to` doesn't matter if beta is 0. If the card has an error when some of what is
// still needed is overwritten, all of it becomes NaN and this throws Ruined.
template <typename T>
void fetch(const Matrix& from, const Lines<T>& to, T alpha, T beta);

}  // namespace winblas::host
