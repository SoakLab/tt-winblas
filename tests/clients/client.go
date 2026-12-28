// SPDX-License-Identifier: Apache-2.0
// The same as client.c in Go: go run client.go, with C:\tt-winblas\bin in PATH. It needs no C compiler: the Fortran names
// take only pointers, and Go can call such functions of a DLL by itself.
package main

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"strconv"
	"syscall"
	"unsafe"
)

func at[T any](x *T) uintptr { return uintptr(unsafe.Pointer(x)) }

func main() {
	n, nrhs := int32(2000), int32(100)
	if len(os.Args) > 1 {
		k, _ := strconv.Atoi(os.Args[1])
		n = int32(k)
	}
	library := syscall.MustLoadDLL("tt_winblas.dll")
	dgesv, dgemm := library.MustFindProc("dgesv_"), library.MustFindProc("dgemm_")
	random := rand.New(rand.NewSource(1))
	a, b := make([]float64, n*n), make([]float64, n*nrhs)
	for i := range a {
		a[i] = random.Float64() - 0.5
	}
	for i := range b {
		b[i] = random.Float64() - 0.5
	}
	lu, x := append([]float64{}, a...), append([]float64{}, b...)
	pivots, info, no, one, minus := make([]int32, n), int32(0), byte('N'), 1.0, -1.0
	dgesv.Call(at(&n), at(&nrhs), at(&lu[0]), at(&n), at(&pivots[0]), at(&x[0]), at(&n), at(&info))
	dgemm.Call(at(&no), at(&no), at(&n), at(&nrhs), at(&n), at(&one), at(&a[0]), at(&n), at(&x[0]), at(&n), at(&minus),
		at(&b[0]), at(&n))
	largest := 0.0
	for _, r := range b {
		largest = math.Max(largest, math.Abs(r))
	}
	fmt.Printf("Go: info %d, largest residual %.1e\n", info, largest)
	if info != 0 || !(largest < 1e-6) {
		os.Exit(1)
	}
	fmt.Println("Test Passed")
}
