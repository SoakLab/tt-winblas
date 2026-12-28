# SPDX-License-Identifier: Apache-2.0
# cmake -S . -B build -DCMAKE_PREFIX_PATH=C:/tt-winblas
cmake_minimum_required(VERSION 3.20)
project(client C)
find_package(tt_winblas REQUIRED)
add_executable(client client.c)
target_compile_definitions(client PRIVATE HAVE_HEADERS)
target_link_libraries(client PRIVATE tt_winblas::tt_winblas)
