# SPDX-License-Identifier: Apache-2.0
# julia client.jl, with TT_WINBLAS_ROOT set. After the first two lines Julia's own functions use the card for large matrices.
using LinearAlgebra
BLAS.lbt_forward(joinpath(ENV["TT_WINBLAS_ROOT"], "bin", "tt_winblas.dll"); suffix_hint="64_")

n = isempty(ARGS) ? 2000 : parse(Int, ARGS[1])
a, b = rand(n, n) .- 0.5, rand(n, 100) .- 0.5
x = a \ b
residual = maximum(abs, a * x - b)
s = a'a + n * I
difference = maximum(abs, (c = cholesky(Symmetric(s)); c.U'c.U) - s)
println("Julia $VERSION: largest residual $residual, Cholesky $difference")
residual < 1e-6 && difference < 1e-6 || exit(1)
println("Test Passed")
