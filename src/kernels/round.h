// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// x rounded to the numbers that FP16 has: to the nearest, a half to the even neighbor
sfpi_inline sfpi::vFloat to_half(sfpi::vFloat x) {
    sfpi::vFloat size = magnitude(x);
    sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(size);
    sfpi::vUInt y = (bits + 0x0FFF + ((bits >> 13) & 1)) & 0xFFFFE000;
    v_if(size < 0x1p-14f) { y = sfpi::as<sfpi::vUInt>((size + 0.75f) - 0.75f); }  // whole multiples of 2^-24
    v_elseif(bits > 0x7F800000) { y = bits; }                                      // NaN stays that
    v_elseif(y >= 0x47800000) { y = 0x7F800000; }                                  // 2^16 and more
    v_endif;
    return sfpi::copysgn(sfpi::as<sfpi::vFloat>(y), x);
}

}  // namespace ckernel::sfpu
#endif
