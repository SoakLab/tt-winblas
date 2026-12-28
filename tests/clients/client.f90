! SPDX-License-Identifier: Apache-2.0
! A Fortran program that knows nothing of a card. It solves a x = b, and checks a x with a product. Then it multiplies 8-bit
! whole numbers, for which there is a function as in MKL.
! gfortran client.f90 -o client_f.exe -L C:\tt-winblas\bin -ltt_winblas
program client
    implicit none
    integer, parameter :: n = 2000, nrhs = 100
    double precision, allocatable :: a(:, :), lu(:, :), b(:, :), x(:, :)
    integer, allocatable :: ipiv(:)
    integer, parameter :: byte = selected_int_kind(2)
    integer(byte), allocatable :: p(:, :), q(:, :)
    integer, allocatable :: r(:, :)
    integer :: info
    integer, parameter :: short = selected_int_kind(4)
    integer(short), allocatable :: s(:, :), t(:, :)
    external :: dgesv, dgemm, gemm_s8u8s32, gemm_s16s16s32

    allocate (a(n, n), b(n, nrhs), ipiv(n))
    call random_number(a)
    call random_number(b)
    a = a - 0.5d0
    lu = a
    x = b
    call dgesv(n, nrhs, lu, n, ipiv, x, n, info)
    call dgemm('N', 'N', n, nrhs, n, 1d0, a, n, x, n, -1d0, b, n)
    print '(a, i0, a, es8.1)', 'Fortran: info ', info, ', largest residual', maxval(abs(b))
    if (info /= 0 .or. .not. maxval(abs(b)) < 1d-6) stop 1

    allocate (p(n, n), q(n, nrhs), r(n, nrhs))
    p = -3_byte
    q = 100_byte
    call gemm_s8u8s32('N', 'N', 'F', n, nrhs, n, 1.0, p, n, 1_byte, q, n, 0_byte, 0.0, r, n, 5)
    print '(a, i0)', 'Products of 8-bit whole numbers: ', r(n, nrhs)
    if (any(r /= -2 * 100 * n + 5)) stop 2

    allocate (s(n, n), t(n, nrhs))
    s = -300_short
    t = 1000_short
    call gemm_s16s16s32('N', 'N', 'F', n, nrhs, n, 0.5, s, n, 100_short, t, n, 0_short, 0.0, r, n, 5)
    print '(a, i0)', 'Products of 16-bit whole numbers: ', r(n, nrhs)
    if (any(r /= -100 * 1000 * n + 5)) stop 3
    print '(a)', 'Test Passed'
end program client
