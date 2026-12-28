#pragma once
// SPDX-License-Identifier: Apache-2.0

// From a sum in two 32-bit words, high in DST 7 and low in DST 0, to FP64

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// The sum without its sign, shifted until its highest bit is bit 63, to DST 1 (high) and 2 (low). DST 3 takes the biased
// exponent of the result, or 0 if it is 0; DST 4 the sign in bit 31. The unit of the sum: 2^-61 times the power of two that
// FROM says, with the exponent of the FP32 number in DST 1, or the biased one in DST 5.
enum class From { NUMBER, EXPONENT };
template <From FROM>
inline void normalize() {
    for (int d = 0; d < 32; d++) {
        sfpi::vUInt high = sfpi::dst_reg[7 * TILE].mode<sfpi::DataLayout::U32>();
        sfpi::vUInt low = sfpi::dst_reg[0].mode<sfpi::DataLayout::U32>();
        sfpi::vInt e;
        if constexpr (FROM == From::NUMBER) {
            e = sfpi::exexp(sfpi::vFloat(sfpi::dst_reg[1 * TILE]));
            e = e + (63 - 61 + 1023);
        } else {
            e = sfpi::dst_reg[5 * TILE].mode<sfpi::DataLayout::I32>();
            e = e + (63 - 61);
        }
        sfpi::dst_reg[4 * TILE].mode<sfpi::DataLayout::U32>() = (high >> 31) << 31;
        v_if(sfpi::as<sfpi::vInt>(high) < 0) {
            high = ~high;
            low = ~low + 1;
            v_if(low == 0) { high = high + 1; }
            v_endif;
        }
        v_endif;
        v_if(high == 0) {
            high = low;
            low = 0;
            e = e - 32;
        }
        v_endif;
        sfpi::vInt n = sfpi::as<sfpi::vInt>(sfpi::lz(high));
        v_if(high == 0) { n = 0; }
        v_endif;
        e = e - n;
        v_if(high == 0) { e = 0; }
        v_endif;
        sfpi::dst_reg[3 * TILE].mode<sfpi::DataLayout::I32>() = e;
        high = (high << sfpi::as<sfpi::vUInt>(n)) | ((low >> 1) >> sfpi::as<sfpi::vUInt>(31 - n));
        low = low << sfpi::as<sfpi::vUInt>(n);
        sfpi::dst_reg[1 * TILE].mode<sfpi::DataLayout::U32>() = high;
        sfpi::dst_reg[2 * TILE].mode<sfpi::DataLayout::U32>() = low;
        sfpi::dst_reg++;
    }
}

// Rounds to 53 bits, a half to the even neighbor, and puts the words where bits.h has them, to the UINT32 tiles in DST
// 5 and 6. With ANY exponents may be too large: the result is infinite then, or NaN from 4000 on.
template <bool ANY = false, int R = 0>
inline void write() {
    if constexpr (R < 8) {
        for (int i = 0; i < 4; i++) {
            sfpi::vUInt high = sfpi::dst_reg[at(1, shuffled(R), R)].mode<sfpi::DataLayout::U32>();
            sfpi::vUInt low = sfpi::dst_reg[at(2, shuffled(R), R)].mode<sfpi::DataLayout::U32>();
            sfpi::vUInt half = ((low & 0x7FFu) + 0x3FFu + ((low >> 11) & 1u)) >> 11;
            low = (low >> 11) | (high << 21);
            high = high >> 11;
            low = low + half;
            // The bit above the 52 of the fraction adds 1 to the exponent, and so does a carry into it.
            v_if(low == 0) { high = high + half; }
            v_endif;
            sfpi::vInt e = sfpi::dst_reg[at(3, shuffled(R), R)].mode<sfpi::DataLayout::I32>();
            high = high + (sfpi::as<sfpi::vUInt>(e - 1) << 20);
            v_if(e <= 0) {
                high = 0;
                low = 0;
            }
            v_endif;
            if constexpr (ANY) {
                v_if(e >= 2047) {
                    high = 0x7FF00000;
                    low = 0;
                    v_if(e >= 4000) { high = 0x7FF80000; }
                    v_endif;
                }
                v_endif;
            }
            half = sfpi::dst_reg[at(4, shuffled(R), R)].mode<sfpi::DataLayout::U32>();
            high = high | half;
            sfpi::dst_reg[at(5, raw_high(R), R)].mode<sfpi::DataLayout::U32>() = high;
            sfpi::dst_reg[at(5, raw_low(R), R)].mode<sfpi::DataLayout::U32>() = low;
            sfpi::dst_reg += 2;
        }
        write<ANY, R + 1>();
    }
}
}  // namespace ckernel::sfpu
#endif
