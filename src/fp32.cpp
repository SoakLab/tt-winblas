// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <optional>

#include "engine.h"
#include "modes.h"

namespace winblas {
namespace fp32 {
namespace {

using card::Defines;

// 10 products. The limit is an estimate for units that a whole row shares. Here 16 numbers do, and the error stays below a third
// of it.
constexpr Mode MODE = {4, 5, 1.5e-6};
static_assert(MODE.order <= 4, "slices.cpp has no room for more slices");
// If these are not enough: 28 or 78 of the numbers as FP64
constexpr Mode BETTER[] = {{7, 8, 3e-7}, {12, 13, 3e-7}};

// The slices, one below the other, and then the sizes of the numbers
card::Slices cut(const Matrix& x, Side side) {
    const bool left = side == Side::ROW;
    const uint32_t lines = left ? x.rows : x.columns, count = MODE.tiles(side);
    const Ref up = card::allocate(lines), down = card::allocate(lines);
    Defines defines{{"WB_READ", left ? "0" : "1"}, {"WB_TILES", "1"}, {"WB_LINES", "1"}};
    if (!left) {
        defines.push_back({"WB_RIGHT", "1"});
    }
    card::run({.kernel = "scales",
               .defines = defines,
               .data = {x.place},
               .outputs = {{up, 0, 0}, {down, 0, 0}},
               .columns = x.columns,
               .rows = x.rows,
               .units = lines,
               .out = 2,
               .length = left ? x.columns : x.rows});
    const Ref out = card::allocate(x.rows * x.columns * count, Kind::SLICES);
    defines = {{"WB_READ", left ? "2" : "3"}, {"WB_TILES", "1"}, {"WB_SLICES", std::to_string(MODE.order)}, {"WB_BELOW", "1"}};
    if (!left) {
        defines.push_back({"WB_RIGHT", "1"});
    }
    card::run({.kernel = "slices",
               .defines = defines,
               .data = {x.place},
               .lines = {{up, 0, 0}},
               .outputs = {{out, 0, x.columns}},
               .columns = x.columns,
               .rows = x.rows,
               .units = x.rows * x.columns,
               .also = 1,
               .out = count});
    return {.buffer = out, .powers = down, .lines = lines, .length = left ? x.columns : x.rows, .first = 0, .count = lines};
}

// The pairs of slices to multiply, those with the smallest products first
card::Group plan(uint32_t order) {
    card::Group out;
    for (uint32_t sum = order; sum-- > 0;) {
        for (uint32_t i = 0; i <= sum; ++i) {
            out.push_back({i, sum - i});
        }
    }
    return out;
}

card::Product product(const card::Slices& a, const card::Slices& b, const Place& to) {
    return {.left = a, .right = b, .inner = a.length, .out = to};
}

void multiply(const card::Slices& a, const card::Slices& b, const Matrix& to) {
    card::Product numbers = product(a, b, to.place);
    numbers.powers = true;
    numbers.groups = {plan(MODE.order)};
    card::multiply(numbers);
}

}  // namespace
}  // namespace fp32

template <>
Matrix Real<float>::allocate(uint32_t rows, uint32_t columns) {
    return {{card::allocate(rows * columns), 0, columns}, rows, columns};
}

template <>
card::Slices Real<float>::cut(const Matrix& x, Side side) {
    return fp32::cut(x, side);
}

template <>
void Real<float>::multiply(const card::Slices& a, const card::Slices& b, const Matrix& out) {
    fp32::multiply(a, b, out);
}

template <>
void Real<float>::subtract(const card::Slices& a, const card::Slices& b, const Matrix& from) {
    const Matrix product = allocate(a.count, b.count);
    fp32::multiply(a, b, product);
    card::run({.kernel = "minus",
               .defines = {{"WB_READ", "7"}, {"WB_COUNT", "1"}, {"WB_TILES", "1"}},
               .data = {product.place, from.place},
               .outputs = {from.place},
               .columns = b.count,
               .rows = a.count,
               .units = a.count * b.count,
               .into = 2});
}

template <>
void Real<float>::transpose(const Matrix& x, const Matrix& to) {
    card::run({.kernel = "flip",
               .defines = {{"WB_READ", "6"}, {"WB_TILES", "1"}},
               .data = {x.place},
               .outputs = {to.place},
               .columns = to.columns,
               .rows = to.rows,
               .units = to.rows * to.columns});
}

template <>
Matrix Real<float>::transpose(const Matrix& x) {
    const Matrix to = allocate(x.columns, x.rows);
    transpose(x, to);
    return to;
}

template <>
Matrix Real<float>::multiply(const Matrix& a, const Matrix& b, const Shape& shape, Wrong& wrong) {
    const Matrix out = allocate(a.rows, b.columns);
    double least = 0;
    {
        const card::Slices x = fp32::cut(a, Side::ROW), y = fp32::cut(b, Side::COLUMN);
        card::Product sizes = fp32::product(x, y, {card::allocate(a.rows * b.columns), 0, b.columns});
        sizes.groups = {{{fp32::MODE.order, fp32::MODE.order}}};
        card::multiply(sizes);
        Least found(sizes);
        fp32::multiply(x, y, out);
        least = found.get();
    }
    // An infinite number or NaN has size 0, and so this is not enough for it either.
    if (least >= fp32::MODE.least(shape.inner)) {
        wrong = {};
        return out;
    }
    fp64::narrow(fp64::multiply(fp64::widen(a), fp64::widen(b), shape, wrong, fp32::BETTER, least), out);
    return out;
}

template <>
void Real<float>::prepare() {
    const Matrix x = allocate(1, 1);
    const std::vector<float> ones(1024, 1.0f);
    card::write(*x.place.buffer, 0, x.place.buffer->size(), ones.data());
    Wrong wrong;
    multiply(x, transpose(x), {32, 32, 32}, wrong);
    fp64::prepare(fp32::BETTER);
    fp64::narrow(fp64::widen(x), x);
}

}  // namespace winblas
