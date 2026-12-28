// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>

namespace winblas {
// The text of a file in the folder kernels, which the build puts into the library
std::string kernel_text(const std::string& name);
}  // namespace winblas
