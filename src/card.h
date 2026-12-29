// SPDX-License-Identifier: Apache-2.0
// The card: its memory, and kernels run on it. Matrices lie in tiles of 32 by 32 numbers, row by row, and a tile takes one
// page of memory in FP32 and two in FP64. All of this is for one thread at a time.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace winblas {

// The card is fine, but this work is not for it: the PC has to do it. Any other exception is an error of the card.
struct Refused : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The card had an error while a result was on its way over numbers that are still needed: it is NaN now, for nobody to take
// it for right.
struct Ruined : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Tiles of FP32, of BFP8a (kernels/formats.h), of whole numbers from 0 to 255 and of 32-bit whole numbers
enum class Kind : uint8_t { WORDS, SLICES, BYTES, INTEGERS };
constexpr uint32_t page_size(Kind kind) { return kind == Kind::SLICES ? 1088 : kind == Kind::BYTES ? 1024 : 4096; }

struct Buffer {
    std::shared_ptr<void> memory;  // gives it back in the end
    uint32_t address, pages;
    Kind kind;
    uint64_t size() const { return uint64_t{pages} * page_size(kind); }
};
using Ref = std::shared_ptr<const Buffer>;

// Tiles of a matrix that is part of a larger one: the first tile, and how many tiles further the next row begins
struct Place {
    Ref buffer;
    uint32_t offset = 0, stride = 0;
};

struct Matrix {
    Place place;
    uint32_t rows = 0, columns = 0;  // in tiles

    Matrix part(uint32_t row, uint32_t column, uint32_t high, uint32_t wide) const {
        return {{place.buffer, place.offset + row * place.stride + column, place.stride}, high, wide};
    }
};

constexpr uint32_t parts(uint64_t n, uint64_t size) { return static_cast<uint32_t>((n + size - 1) / size); }
constexpr uint32_t tiles(uint64_t n) { return parts(n, 32); }

namespace card {

void use(int device);  // which one to open; before anything else
void open();           // what all others do when it is needed
void close();
// After an error of the card itself: never touches it again in this program, not even to close it. A card that has stopped
// answering makes every read wait, and more of them have taken a whole PC down.
void abandon() noexcept;
bool usable();
struct Grid {
    uint32_t x, y;
};
Grid grid();
uint64_t free_memory();

Ref allocate(uint32_t pages, Kind kind = Kind::WORDS);
void write(const Buffer& to, uint64_t offset, uint64_t size, const void* from);  // `from` is free again after that
void read(const Buffer& from, uint64_t offset, uint64_t size, void* to);         // waits for the data
void finish();

using Defines = std::vector<std::pair<std::string, std::string>>;

struct Scratch {
    uint8_t index;
    Kind kind;
    uint32_t tiles;
};

// Kernel `kernel` for the units [0, units), spread over the cores
struct Job {
    std::string kernel;
    Defines defines;
    std::vector<Place> data, lines, outputs;  // of circular buffer 0, all of one kind; of buffer 1; and results
    uint32_t columns, rows, units;            // the result in tiles
    uint32_t into = 1, also = 0, out = 1;     // tiles in buffer 0, 1 and 16 for a unit
    uint32_t length = 0;                      // tiles of buffer 0 in a line, if the units are lines
    std::vector<Scratch> scratch;             // the kernel's own buffers
};
void run(const Job& job);
uint32_t cores_for(uint32_t units);

struct Pair {
    uint32_t left, right;
};
using Group = std::vector<Pair>;

// A matrix cut into slices, which lie one below the other in a buffer. A product takes `count` of its rows from `first` on, or
// of its columns if it is the right one. All in tiles
struct Slices {
    Ref buffer;
    Ref powers;               // for each row (column): what its numbers have to be multiplied with in the end, or nothing
    uint32_t lines, length;   // rows (columns), and the inner size
    uint32_t first, count;
};

// The products of two such matrices. Every core gets the slices of its rows and its columns, multiplies the pairs in `groups`
// and adds them up where they are, so a slice is read once, however many pairs it is in. Matrices of BYTES are one slice each,
// and their product is one of INTEGERS: it is exact up to 2^31 - 1. Or slice i has the bits from 8 i on of longer numbers. Then the
// places are 0, 1, 2 and so on, sum i counts 256^i times, and the product is one long number: two parts of 32 bits, or three if there
// are more than five places. The lowest part is first, and the pages of the parts lie side by side for each tile.
struct Product {
    Slices left, right;
    bool powers = false;              // if the ones of the matrices are for this product
    uint32_t inner, start = 0;        // the part of the inner size for this product
    std::vector<Group> groups;        // the products of a group are added up in one FP32 number
    std::vector<int> places;          // the sum of group i counts 2^places[i] times, the first ones the most
    bool turned = false;              // if columns are rows in the tiles of the right matrix
    Place out;                        // if there are places for FP32: three matrices to be added, one below the other
    std::optional<Pair> check;        // the tiles with the sizes of the numbers, of which the smallest product is wanted too
};

// The smallest number of a matrix is that of the first `count` FP32 numbers here.
struct Found {
    Ref buffer;
    uint32_t count = 0;
};
Found multiply(const Product& product);  // nothing without `check`

// Cuts FP32 matrices into `count` slices, which the sizes of their numbers follow (kernels/cuts.cpp). The two matrices of a product
// are cut at the same time, each by some of the cores.
struct Whole {
    Matrix matrix;
    bool right;  // if it is the right one of a product
};
std::vector<Slices> cut(const std::vector<Whole>& matrices, uint32_t count);

}  // namespace card
}  // namespace winblas
