// SPDX-License-Identifier: Apache-2.0
// FP64 on a card without it: the 64 bits go there as they are, the card cuts each number into slices with FP32 additions,
// multiplies the slices with its low-precision multiplier, and adds the products up exactly.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>

#include "engine.h"
#include "modes.h"

namespace winblas {

double least_of(const card::Found& found) {
    std::vector<float> x(found.buffer->size() / sizeof(float));
    card::read(*found.buffer, 0, found.buffer->size(), x.data());  // only whole pages can be read
    return *std::min_element(x.begin(), x.begin() + found.count);
}

using Card = Real<double>;

namespace fp64 {
namespace {

// The multiplier adds 16 products at a time and keeps 11 bits below the largest exponent among them. With slices from -32 to
// 32 units on both sides no product is above 2^10, so all are exact. Only in the wide slices a bit can be lost.
//
// From fast to exact: 45, 55 and 78 products. The first one is as exact as a processor if the numbers of a row (column) do not
// differ much in size. The last one is for matrices in which they differ by any factor up to about 2^40.
constexpr Mode MODES[] = {{9, 2, 4e-16, true}, {10, 11, 1e-15}, {12, 13, 1e-15}};
// For matrices that stay on the card and are changed many times. With the first mode the errors add up if the diagonal is large:
// eigenvectors of A A^T + 3000 I with 3000 rows were 40 times less exact than those of the PC.
constexpr const Mode& KEPT = MODES[1];
// The inner size is taken in parts of this length. The longer they are, the more sums are needed to keep them exact, and the
// less room the SRAM of a core has for slices. The limit is 16384: a sum of that many products reaches 2^24.
constexpr uint32_t PART = 8192;
// FP16 slices have room for largest magnitudes of rows and columns from 2^LOW to below 2^HIGH; SHIFT puts 1 in the middle.
constexpr int SHIFT = 2, LOW = -10 - SHIFT, HIGH = 15 - SHIFT;
constexpr int NONE = -(1 << 20);  // as an exponent: there is no number but 0
constexpr int GONE = 1 << 12;     // a power of two that makes every number 0, or infinite

using card::Defines;
using Exponents = std::vector<int>;

Side other(Side side) { return side == Side::ROW ? Side::COLUMN : Side::ROW; }
uint32_t lines_of(const Matrix& x, Side side) { return side == Side::ROW ? x.rows : x.columns; }

int exponent(double x) {
    int e = 0;
    std::frexp(x, &e);
    return e;
}

// Where a word lies in a tile
constexpr uint32_t place(uint32_t row, uint32_t column) {
    return 512 * (row / 16) + 256 * (column / 16) + 16 * (row % 16) + column % 16;
}

// The largest magnitude in each row or column of a matrix, as cut() needs it
Ref largest(const Matrix& x, Side side) {
    const bool left = side == Side::ROW;
    const uint32_t lines = lines_of(x, side);
    Ref out = card::allocate(lines);
    Defines defines{{"WB_READ", left ? "0" : "1"}, {"WB_LINES", "1"}};
    if (!left) {
        defines.push_back({"WB_COLUMNS", "1"});
    }
    card::run({.kernel = "largest",
               .defines = defines,
               .data = {x.place},
               .outputs = {{out, 0, 0}},
               .columns = x.columns,
               .rows = x.rows,
               .units = lines,
               .length = 2 * (left ? x.columns : x.rows)});
    return out;
}

// The numbers from largest() for `count` rows or columns. They are rounded down to 21 bits, but not to 0.
std::vector<double> on_host(const Buffer& tops, uint32_t count, Side side) {
    std::vector<uint32_t> words(tops.size() / 4);
    card::read(tops, 0, tops.size(), words.data());
    std::vector<double> out(count);
    for (uint32_t i = 0; i < count; ++i) {
        // For columns: where kernels/bits.h puts column i
        const uint32_t row = side == Side::ROW ? i % 32 : i % 32 / 16 * 16 + i % 8 * 2 + i % 16 / 8;
        const uint64_t bits = uint64_t{words[i / 32 * 1024 + place(row, 0)]} << 32;
        std::memcpy(&out[i], &bits, 8);
    }
    return out;
}

// If the slices of a matrix with these largest magnitudes fit into FP16
bool fits(const std::vector<double>& tops) {
    const double low = std::ldexp(1.0, LOW), high = std::ldexp(1.0, HIGH);
    return std::all_of(tops.begin(), tops.end(), [&](double x) { return x == 0 || (x >= low && x < high); });
}

// x with each row or column times 2 to one of these powers. What gets smaller than 2^-1022 becomes 0.
void shift(const Matrix& x, const Exponents& powers, Side side, const Matrix& out) {
    const uint32_t lines = lines_of(x, side);
    std::vector<int32_t> words(size_t{1024} * lines);
    for (uint32_t t = 0; t < lines; ++t) {
        for (uint32_t row = 0; row < 32; ++row) {
            for (uint32_t column = 0; column < 32; ++column) {
                // For columns as kernels/shift.cpp says
                const uint32_t i = 32 * t + (side == Side::ROW ? row : row / 16 * 16 + column / 2);
                words[1024 * t + place(row, column)] = i < powers.size() ? powers[i] : 0;
            }
        }
    }
    const Ref more = card::allocate(lines);
    card::write(*more, 0, more->size(), words.data());
    Defines defines{{"WB_READ", side == Side::ROW ? "2" : "3"}};
    if (side == Side::COLUMN) {
        defines.push_back({"WB_COLUMNS", "1"});
    }
    card::run({.kernel = "shift",
               .defines = defines,
               .data = {x.place},
               .lines = {{more, 0, 0}},
               .outputs = {out.place},
               .columns = x.columns,
               .rows = x.rows,
               .units = x.rows * x.columns,
               .into = 2,
               .also = 1,
               .out = 2});
}
Matrix shift(const Matrix& x, const Exponents& powers, Side side) {
    Matrix out = Card::allocate(x.rows, x.columns);
    shift(x, powers, side, out);
    return out;
}

// The slices, one below the other, then the sizes of the numbers, then the wide slices
card::Slices cut(const Matrix& x, const Ref& tops, Side side, const Mode& mode) {
    const bool left = side == Side::ROW;
    const uint32_t total = mode.tiles(side);
    const uint32_t lines = lines_of(x, side);
    const Ref out = card::allocate(x.rows * x.columns * total, Kind::SLICES);
    const Defines defines{
        {"WB_READ", left ? "2" : "3"},
        {"WB_BELOW", "1"},
        {"WB_SHIFT", std::to_string(SHIFT)},
        {"WB_SLICES", std::to_string(mode.slices(side))},
        {"WB_WIDE", std::to_string(mode.wides(side))},
        {left ? "WB_UNSHUFFLE" : "WB_TURN", "1"}};
    std::vector<card::Scratch> scratch{{2, Kind::WORDS, 3}, {5, Kind::WORDS, 2}};
    if (left) {
        scratch.push_back({3, Kind::SLICES, 1});
        scratch.push_back({4, Kind::SLICES, total});
    }
    card::run({.kernel = "cut",
               .defines = defines,
               .data = {x.place},
               .lines = {{tops, 0, 0}},
               .outputs = {{out, 0, x.columns}},
               .columns = x.columns,
               .rows = x.rows,
               .units = x.rows * x.columns,
               .into = 2,
               .also = 1,
               .out = total,
               .scratch = scratch});
    return {.buffer = out, .lines = lines, .length = left ? x.columns : x.rows, .first = 0, .count = lines};
}

// The pairs of slices in groups: the products of a group are added up in one FP32 number. All pairs of a group have the same
// i + j, so their products are multiples of the same unit. As many as fit below 2^24 units make an exact sum, but only 1, 2, 4,
// 8 ... of them are used: each way to divide the pairs is another program for the card, which takes seconds to compile.
std::vector<card::Group> plan(uint32_t inner, const Mode& mode) {
    const uint32_t fit = std::bit_floor(std::max(1u, (1u << 24) / (1024 * inner)));
    std::vector<card::Group> groups;
    for (uint32_t sum = 0; sum < mode.order; ++sum) {
        const uint32_t step = sum + 4 < mode.order ? fit : sum + 1;
        for (uint32_t k = 0; k <= sum; k += step) {
            card::Group group;
            for (uint32_t i = k; i <= std::min(sum, k + step - 1); ++i) {
                group.push_back({i, sum - i});
            }
            groups.push_back(group);
        }
    }
    return groups;
}

Defines counted(const char* count, bool merge) {
    Defines out{{"WB_READ", "4"}, {"WB_COUNT", count}};
    if (merge) {
        out.insert(out.end(), {{"WB_MERGE", "1"}, {"WB_BELOW", "1"}});
    }
    return out;
}

// The smallest number of |A||B|, for a product that is not made in one go: otherwise card::multiply() finds it on the way
card::Found smallest(const card::Slices& a, const card::Slices& b, const Mode& mode) {
    const uint32_t rows = a.count, columns = b.count;
    const Place sizes{card::allocate(rows * columns), 0, columns};
    card::multiply({.left = a, .right = b, .inner = a.length, .groups = {{mode.sizes()}}, .turned = true, .out = sizes});
    const Ref found = card::allocate(card::cores_for(rows * columns));
    card::run({.kernel = "least",
               .defines = {{"WB_READ", "5"}, {"WB_TILES", "1"}, {"WB_LINES", "1"}, {"WB_COLLECT", "1"}},
               .data = {sizes},
               .outputs = {{found, 0, 0}},
               .columns = columns,
               .rows = rows,
               .units = rows * columns});
    return {found, 1024 * found->pages};
}

// The product but for the powers of two that its rows and columns lack, as three FP32 matrices to be added. `found`: where the
// smallest number of |A||B| goes, if that is wanted
Ref sums_of(const card::Slices& a, const card::Slices& b, const Mode& mode, card::Found* found = nullptr) {
    const uint32_t rows = a.count, inner = a.length, columns = b.count, units = rows * columns;
    const uint32_t step = parts(inner, parts(32 * inner, PART));  // parts of the same length, as far as that goes
    if (found && step < inner) {
        *found = smallest(a, b, mode);
    }
    Ref total;
    for (uint32_t start = 0; start < inner; start += step) {
        const uint32_t deep = std::min(step, inner - start);
        auto groups = plan(32 * deep, mode);
        std::vector<int> places;
        for (auto& group : groups) {
            const uint32_t sum = group[0].left + group[0].right;
            places.push_back(-WIDTH * int(sum) - 2 * SHIFT);
            for (auto& pair : group) {
                if (mode.wide && sum == mode.order - 1) {
                    pair.left += mode.slices(Side::ROW) + 1;
                }
            }
        }
        const Ref sums = card::allocate(3 * units);
        card::Product product{.left = a, .right = b, .inner = deep, .start = start, .groups = groups, .places = places, .turned = true,
                              .out = {sums, 0, columns}};
        if (found && deep == inner) {
            product.check = mode.sizes();
        }
        const card::Found least = card::multiply(product);
        if (product.check) {
            *found = least;
        }
        if (!total) {
            total = sums;
            continue;
        }
        card::run({.kernel = "join",
                   .defines = counted("6", true),
                   .data = {{total, 0, columns}, {sums, 0, columns}},
                   .outputs = {{total, 0, columns}},
                   .columns = columns,
                   .rows = rows,
                   .units = units,
                   .into = 6,
                   .out = 3});
    }
    return total;
}

// The same as FP64
void product(const card::Slices& a, const card::Slices& b, const Mode& mode, const Matrix& out, card::Found* found = nullptr) {
    card::run({.kernel = "join",
               .defines = counted("3", false),
               .data = {{sums_of(a, b, mode, found), 0, b.count}},
               .outputs = {out.place},
               .columns = b.count,
               .rows = a.count,
               .units = a.count * b.count,
               .into = 3,
               .out = 2});
}

// One of the matrices of a product and the sizes of its rows if it is the left one, or of its columns
class Factor {
public:
    Factor(const Matrix& x, uint32_t count, uint32_t inner, Side side) : bits(x), side_(side), count_(count), inner_(inner) {
        measure();
    }

    const std::vector<double>& known() {
        if (known_.empty()) {
            known_ = on_host(*tops, count_, side_);
        }
        return known_;
    }

    // The exponents of its columns if it is the left matrix, or of its rows; 0 where a number is infinite or NaN
    Exponents inside() const {
        Exponents out;
        for (double x : on_host(*largest(bits, other(side_)), inner_, other(side_))) {
            out.push_back(x == 0 ? NONE : std::isfinite(x) ? exponent(x) : 0);
        }
        return out;
    }

    // Brings the largest magnitude of each row (column) to between 1/2 and 1. The card takes numbers below 2^-1022 for 0, so
    // rows (columns) in which these would count are wrong, like those with infinite numbers and NaN: they become 0.
    void even_out() {
        Exponents powers(count_);
        std::vector<char> bad(count_);
        for (uint32_t i = 0; i < count_; ++i) {
            const double x = known()[i];
            bad[i] = !(x == 0 || (x > std::ldexp(1.0, -950) && std::isfinite(x)));
            powers[i] = bad[i] ? -GONE : -exponent(x);
        }
        bits = shift(bits, powers, side_);
        ups.resize(count_);
        wrong.resize(count_);
        for (uint32_t i = 0; i < count_; ++i) {
            ups[i] -= bad[i] ? 1 : powers[i];
            wrong[i] |= bad[i];
        }
        measure();
    }

    void scale_inside(const Exponents& powers) {
        bits = shift(bits, powers, other(side_));
        measure();
        if (!fits(known())) {
            even_out();
        }
    }

    Matrix bits;
    Ref tops;
    Exponents ups;           // what the product has to be multiplied with, as powers of two; or empty
    std::vector<char> wrong;

private:
    void measure() {
        tops = largest(bits, side_);
        known_.clear();
    }
    Side side_;
    uint32_t count_, inner_;
    std::vector<double> known_;
};

// If the columns of the left and the rows of the right matrix with these exponents differ much in size
bool uneven(const Exponents& left, const Exponents& right) {
    int most_left = NONE, most_right = NONE, most = 2 * NONE;
    for (size_t i = 0; i < left.size(); ++i) {
        if (left[i] != NONE && right[i] != NONE) {
            most = std::max(most, left[i] + right[i]);
        }
        most_left = std::max(most_left, left[i]);
        most_right = std::max(most_right, right[i]);
    }
    return most != 2 * NONE && most_left + most_right - most >= 2;
}

// What the card drops of a number is small next to the largest one of its row in a, or of its column in b. If column k of a is
// large and row k of b small, everything else in a would be measured against that column, though it has no greater part in the
// product. So a * 2^d and 2^-d * b are multiplied, with the exponents d for which column k of a and row k of b are of one size.
// This is the inside scaling of G. Ballard, A. R. Benson, A. Druinsky, B. Lipshitz, O. Schwartz, "Improving the numerical
// stability of fast matrix multiplication", SIAM J. Matrix Anal. Appl. 37 (2016), 1382-1418. As there, the rows of a and the
// columns of b are brought to one size first. Returns if that changed anything.
bool balance(Factor& a, Factor& b) {
    if (!uneven(a.inside(), b.inside())) {
        return false;
    }
    a.even_out();
    b.even_out();
    const Exponents left = a.inside(), right = b.inside();
    if (!uneven(left, right)) {
        return false;
    }
    Exponents d(left.size()), back(left.size());
    for (size_t i = 0; i < d.size(); ++i) {
        // A column that only meets zeros becomes 0 too, and a row likewise.
        const bool both = left[i] != NONE && right[i] != NONE;
        const int difference = right[i] - left[i];
        d[i] = both ? (difference - (difference < 0 && difference % 2)) / 2 : right[i] == NONE ? -GONE : GONE;
        back[i] = -d[i];
    }
    a.scale_inside(d);
    b.scale_inside(back);
    return true;
}

// x with its rows and columns times these powers of two, in the place of x
void put_back(const Matrix& x, const Exponents& rows, const Exponents& columns) {
    const auto largest = [](const Exponents& p) {
        int most = 0;
        for (int e : p) {
            most = std::max(most, std::abs(e));
        }
        return most;
    };
    const int most[2] = {largest(rows), largest(columns)};
    // Large powers that cancel each other must not lead out of FP64 between the steps.
    const int halves = std::max(most[0], most[1]) > 900 ? 2 : 1;
    for (int half = 0; half < halves; ++half) {
        for (int i = 0; i < 2; ++i) {
            if (!most[i]) {
                continue;
            }
            Exponents now = i == 0 ? rows : columns;
            for (int& e : now) {
                e = halves == 1 ? e : half == 0 ? e / 2 : e - e / 2;
            }
            shift(x, now, i == 0 ? Side::ROW : Side::COLUMN, x);
        }
    }
}

}  // namespace

Matrix widen(const Matrix& x) {
    Matrix out = Card::allocate(x.rows, x.columns);
    card::run({.kernel = "convert",
               .defines = {{"WB_READ", "5"}, {"WB_TILES", "1"}},
               .data = {x.place},
               .outputs = {out.place},
               .columns = x.columns,
               .rows = x.rows,
               .units = x.rows * x.columns,
               .out = 2});
    return out;
}

void narrow(const Matrix& x, const Matrix& to) {
    card::run({.kernel = "convert",
               .defines = {{"WB_READ", "5"}, {"WB_NARROW", "1"}},
               .data = {x.place},
               .outputs = {to.place},
               .columns = x.columns,
               .rows = x.rows,
               .units = x.rows * x.columns,
               .into = 2});
}

}  // namespace fp64

template <>
Matrix Real<double>::allocate(uint32_t rows, uint32_t columns) {
    return {{card::allocate(2 * rows * columns), 0, columns}, rows, columns};
}

template <>
card::Slices Real<double>::cut(const Matrix& x, Side side) {
    return fp64::cut(x, fp64::largest(x, side), side, fp64::KEPT);
}

template <>
void Real<double>::multiply(const card::Slices& a, const card::Slices& b, const Matrix& out) {
    fp64::product(a, b, fp64::KEPT, out);
}

template <>
void Real<double>::subtract(const card::Slices& a, const card::Slices& b, const Matrix& from) {
    card::run({.kernel = "join",
               .defines = {{"WB_READ", "7"}, {"WB_COUNT", "3"}, {"WB_FROM", "1"}},
               .data = {{fp64::sums_of(a, b, fp64::KEPT), 0, b.count}, from.place},
               .outputs = {from.place},
               .columns = b.count,
               .rows = a.count,
               .units = a.count * b.count,
               .into = 5,
               .out = 2});
}

template <>
void Real<double>::transpose(const Matrix& x, const Matrix& to) {
    card::run({.kernel = "turn",
               .defines = {{"WB_READ", "6"}},
               .data = {x.place},
               .outputs = {to.place},
               .columns = to.columns,
               .rows = to.rows,
               .units = to.rows * to.columns,
               .into = 2,
               .out = 2});
}

template <>
Matrix Real<double>::transpose(const Matrix& x) {
    const Matrix to = allocate(x.columns, x.rows);
    transpose(x, to);
    return to;
}

Matrix fp64::multiply(
    const Matrix& a, const Matrix& b, const Shape& shape, Wrong& wrong, std::span<const Mode> modes, double least) {
    Factor x(a, shape.rows, shape.inner, Side::ROW), y(b, shape.columns, shape.inner, Side::COLUMN);
    for (Factor* s : {&x, &y}) {
        if (!fits(s->known())) {
            s->even_out();
        }
    }
    bool looked = false;
    const auto balanced = [&] { return !std::exchange(looked, true) && balance(x, y); };
    const auto skip = [&](size_t i) {
        while (i < modes.size() && least < modes[i].least(shape.inner)) {
            ++i;
        }
        return i;
    };
    for (size_t i = skip(0);;) {
        // Sizes that differ much inside the product are the usual reason if a mode is not enough.
        if (i + 1 >= modes.size() && balanced()) {
            i = 0;
        }
        if (i == modes.size()) {
            throw Unsuitable();
        }
        const Mode& mode = modes[i];
        Matrix out;
        {
            const auto left = fp64::cut(x.bits, x.tops, Side::ROW, mode), right = fp64::cut(y.bits, y.tops, Side::COLUMN, mode);
            card::Found found;
            out = Real<double>::allocate(a.rows, b.columns);
            product(left, right, mode, out, &found);
            least = least_of(found);
        }
        if (least >= mode.least(shape.inner)) {
            wrong = {x.wrong, y.wrong};
            put_back(out, x.ups, y.ups);
            return out;
        }
        i = balanced() ? 0 : skip(i);
    }
}

void fp64::prepare(std::span<const Mode> modes) {
    const auto matrix = [](uint32_t rows, uint32_t columns, double size) {
        const Matrix out = Real<double>::allocate(rows, columns);
        std::vector<double> x(out.place.buffer->size() / sizeof(double));
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = size * (1 + double(i * 7919 % 1024) / 1024);
        }
        card::write(*out.place.buffer, 0, out.place.buffer->size(), x.data());
        return out;
    };
    // The inner sizes for which plan() differs; one that is taken in two parts, with sizes that have to be evened out
    for (const uint32_t inner : {PART / 4, PART / 2, PART, PART + 32}) {
        const double size = inner > PART ? 0x1p100 : 1;
        const Matrix a = matrix(1, tiles(inner), size), b = matrix(tiles(inner), 1, size);
        for (const Mode& mode : modes) {
            Wrong wrong;
            multiply(a, b, {32, inner, 32}, wrong, {&mode, 1});
        }
    }
}

template <>
Matrix Real<double>::multiply(const Matrix& a, const Matrix& b, const Shape& shape, Wrong& wrong) {
    return fp64::multiply(a, b, shape, wrong, fp64::MODES);
}

template <>
void Real<double>::prepare() {
    fp64::prepare(fp64::MODES);
    transpose(allocate(1, 1));
}

}  // namespace winblas
