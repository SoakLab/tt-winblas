// SPDX-License-Identifier: Apache-2.0
// Matrices of whole numbers of 8 bits in the memory of the PC, and their products there
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace winblas::bytes {

// Lines of numbers, each of which is taken as value ^ flip, a number from 0 to 255. With 0x80 that is 128 more than a number with
// a sign. The numbers of a line lie side by side and the lines `step` bytes apart, or the other way round if `across`.
struct Lines {
    const uint8_t* data;
    size_t step;
    bool across;
    size_t count, length;
    uint8_t flip;

    const uint8_t* at(size_t line, size_t place) const {
        return across ? data + line + place * step : data + place + line * step;
    }
};

// The sum of each line
std::vector<double> sums(const Lines& x);

// What the processor can do: products of `rows` by COLUMNS numbers at a time
constexpr size_t COLUMNS = 8;
struct Kernel {
    size_t rows;
    // c += a b. a has `groups` times 4 numbers with a sign of each row, then those of the next row and so on, b the same for its
    // columns with numbers from 0 to 255. The columns of c are `step` numbers apart.
    void (*add)(size_t groups, const uint8_t* a, const uint8_t* b, int32_t* c, size_t step);
};
const Kernel& kernel();

// The numbers [from, from + length) of the lines [first, first + count) in the order that a kernel takes for `wide` lines at a
// time, with zeros up to `wide` lines and to whole groups
void pack(const Lines& x, size_t first, size_t count, size_t from, size_t length, size_t wide, uint8_t* to);

// The 16 by 16 numbers from (line, place) on, line by line
void block(const Lines& x, size_t line, size_t place, uint8_t* to);

}  // namespace winblas::bytes
