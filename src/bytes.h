// SPDX-License-Identifier: Apache-2.0
// Matrices of whole numbers of 8, 16 and 32 bits in the memory of the PC, and their products there
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace winblas::bytes {

// Lines of numbers, which lie side by side and the lines `step` numbers apart, or the other way round if `across`. Numbers of 8
// bits are taken as value ^ flip, a number from 0 to 255. With 0x80 that is 128 more than a number with a sign. Those of 16 bits
// have a sign and no flip. Those of 32 bits have a sign, and `flip` is the least of them, or 0 where they are not cut into bytes.
template <typename N>
struct Lines {
    const N* data;
    size_t step;
    bool across;
    size_t count, length;
    N flip = 0;

    const N* at(size_t line, size_t place) const { return across ? data + line + place * step : data + place + line * step; }
};

// The sum of each line
std::vector<double> sums(const Lines<uint8_t>& x);
std::vector<double> sums(const Lines<int16_t>& x);

// What the processor can do: products of `rows` by COLUMNS numbers at a time
constexpr size_t COLUMNS = 8;
struct Kernel {
    size_t rows;
    // c += a b. a has `groups` times 4 numbers with a sign of each row, then those of the next row and so on, b the same for its
    // columns with numbers from 0 to 255. The columns of c are `step` numbers apart.
    void (*add)(size_t groups, const uint8_t* a, const uint8_t* b, int32_t* c, size_t step);
    // The same for numbers of 16 bits with a sign, of which a group has 2
    void (*add_words)(size_t groups, const uint8_t* a, const uint8_t* b, int32_t* c, size_t step);
    // The same for numbers of 32 bits, with `long_rows` rows at a time and sums of 64 bits. A group is one number. No sum of one
    // call may be larger than `long_most`.
    size_t long_rows;
    double long_most;
    void (*add_longs)(size_t length, const int32_t* a, const int32_t* b, int64_t* c, size_t step);
};
const Kernel& kernel();

// The numbers [from, from + length) of the lines [first, first + count) in the order that a kernel takes for `wide` lines at a
// time, with zeros up to `wide` lines and to whole groups of 4 bytes
constexpr size_t GROUP = 4;
template <typename N>
void pack(const Lines<N>& x, size_t first, size_t count, size_t from, size_t length, size_t wide, uint8_t* to);

// The largest size of `count` numbers, a multiple of 16
int largest(const int16_t* x, size_t count);
// Cuts them: x = 256 high + low, where low is from 0 to 255
void halves(const int16_t* x, size_t count, int16_t* high, int16_t* low);

// The 16 by 16 numbers from (line, place) on, line by line
void block(const Lines<uint8_t>& x, size_t line, size_t place, uint8_t* to);
// 8 bits of x + 32768 or, with 32 bits, of x - flip for these numbers: those from bit 8 * byte on
void block(const Lines<int16_t>& x, uint32_t byte, size_t line, size_t place, uint8_t* to);
void block(const Lines<int32_t>& x, uint32_t byte, size_t line, size_t place, uint8_t* to);

}  // namespace winblas::bytes
