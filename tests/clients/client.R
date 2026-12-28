# SPDX-License-Identifier: Apache-2.0
# R knows nothing of a card either. Rblas.dll and Rlapack.dll in bin\x64 of R have to be replaced by those of the folder
# stand-ins\R, and tt_winblas.dll has to be in PATH: https://cran.r-project.org/bin/windows/base/rw-FAQ.html
set.seed(1)
n <- 2000
a <- matrix(rnorm(n * n), n)
b <- matrix(rnorm(n * 100), n)
x <- solve(a, b)
residual <- max(abs(a %*% x - b))
s <- crossprod(a) / n + diag(n)
u <- chol(s)
difference <- max(abs(crossprod(u) - s))
cat(sprintf("%s: largest residual %.1e, Cholesky %.1e\n", R.version.string, residual, difference))
stopifnot(residual < 1e-6, difference < 1e-9)
cat("Test Passed\n")
