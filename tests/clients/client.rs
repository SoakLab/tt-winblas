// SPDX-License-Identifier: Apache-2.0
// The same as client.c in Rust: rustc -O client.rs -L C:\tt-winblas\lib -l tt_winblas
use std::os::raw::{c_char, c_int};

extern "C" {
    fn dgesv_(n: *const c_int, nrhs: *const c_int, a: *mut f64, lda: *const c_int, ipiv: *mut c_int, b: *mut f64,
              ldb: *const c_int, info: *mut c_int);
    fn dgemm_(transa: *const c_char, transb: *const c_char, m: *const c_int, n: *const c_int, k: *const c_int, alpha: *const f64,
              a: *const f64, lda: *const c_int, b: *const f64, ldb: *const c_int, beta: *const f64, c: *mut f64, ldc: *const c_int);
}

fn main() {
    let n: c_int = std::env::args().nth(1).map_or(2000, |s| s.parse().unwrap());
    let nrhs: c_int = 100;
    let mut state = 1u64;
    let mut random = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let a: Vec<f64> = (0..n * n).map(|_| random()).collect();
    let mut b: Vec<f64> = (0..n * nrhs).map(|_| random()).collect();
    let (mut lu, mut x, mut ipiv, mut info) = (a.clone(), b.clone(), vec![0; n as usize], 0);
    let no = b'N' as c_char;
    unsafe {
        dgesv_(&n, &nrhs, lu.as_mut_ptr(), &n, ipiv.as_mut_ptr(), x.as_mut_ptr(), &n, &mut info);
        dgemm_(&no, &no, &n, &nrhs, &n, &1.0, a.as_ptr(), &n, x.as_ptr(), &n, &-1.0, b.as_mut_ptr(), &n);
    }
    let largest = b.iter().fold(0.0, |m: f64, r| if r.is_nan() { f64::INFINITY } else { m.max(r.abs()) });
    println!("Rust: info {info}, largest residual {largest:.1e}");
    if info != 0 || largest >= 1e-6 {
        std::process::exit(1);
    }
    println!("Test Passed");
}
