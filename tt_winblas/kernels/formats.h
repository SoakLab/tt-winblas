#pragma once
// SPDX-License-Identifier: Apache-2.0

// Slices are kept as BFP8a: 16 numbers of 8 bits that share an exponent of 5 bits. ttnn has no name for it and calls
// these tensors BFLOAT8_B, which has the same size but an exponent of 8 bits. So the kernels that write and read them
// say what they are. In the source registers they become FP16, exactly so from 2^-14 upwards.
// With WB_FORMAT Float16 slices are FP16 in memory too, each with an exponent of its own; ttnn calls that BFLOAT16.

#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

#ifndef WB_FORMAT
#define WB_FORMAT Bfp8
#endif

ALWI void pack_slices(uint32_t cb) {
    PACK((_llk_pack_reconfig_data_format_<DST_ACCUM_MODE>(
        (uint32_t)DataFormat::Float16, (uint32_t)DataFormat::WB_FORMAT, get_local_cb_interface(cb).fifo_page_size)));
    // For BFP8a the call above has the packer drop what is below 2^-14, by an exponent of 8 bits. But here the packer gets
    // FP16, with one of 5 bits that is always below that bound: everything would be dropped.
    PACK((reconfigure_exp_threshold<false>((uint32_t)DataFormat::WB_FORMAT)));
}

// The format given for the source registers must be the one of the buffer. For BFP8a: with FP16 there, although that is what
// they hold, the matrix unit never finishes its first product.
ALWI void unpack_slices(uint32_t left, uint32_t right) {
    constexpr uint32_t format = (uint32_t)DataFormat::WB_FORMAT;
    UNPACK((_llk_unpack_reconfig_data_format_srca_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE>(
        format, format, get_local_cb_interface(right).fifo_page_size)));
    UNPACK((_llk_unpack_reconfig_data_format_srcb_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE>(
        format, format, get_local_cb_interface(left).fifo_page_size)));
    MATH((_llk_math_reconfig_data_format_<DST_ACCUM_MODE>(format, format)));
}
