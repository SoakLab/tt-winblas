// SPDX-License-Identifier: Apache-2.0
// The same as client.c in C#: csc Client.cs, with tt_winblas.dll and tt_winblas_host.dll beside the program
using System;
using System.Runtime.InteropServices;

static class Client {
    const int RowMajor = 101, NoTrans = 111;
    [DllImport("tt_winblas", CallingConvention = CallingConvention.Cdecl)]
    static extern int LAPACKE_dgesv(int layout, int n, int nrhs, double[] a, int lda, int[] ipiv, double[] b, int ldb);
    [DllImport("tt_winblas", CallingConvention = CallingConvention.Cdecl)]
    static extern void cblas_dgemm(int order, int transa, int transb, int m, int n, int k, double alpha, double[] a, int lda,
                                   double[] b, int ldb, double beta, double[] c, int ldc);

    static int Main(string[] arguments) {
        int n = arguments.Length > 0 ? int.Parse(arguments[0]) : 2000, nrhs = 100;
        var random = new Random(1);
        double[] a = new double[n * n], b = new double[n * nrhs];
        for (int i = 0; i < a.Length; ++i) a[i] = random.NextDouble() - 0.5;
        for (int i = 0; i < b.Length; ++i) b[i] = random.NextDouble() - 0.5;
        double[] lu = (double[])a.Clone(), x = (double[])b.Clone();
        int info = LAPACKE_dgesv(RowMajor, n, nrhs, lu, n, new int[n], x, nrhs);
        cblas_dgemm(RowMajor, NoTrans, NoTrans, n, nrhs, n, 1, a, n, x, nrhs, -1, b, nrhs);
        double largest = 0;
        foreach (double r in b) largest = Math.Max(largest, Math.Abs(r));
        Console.WriteLine("C#: info {0}, largest residual {1:E1}", info, largest);
        if (info != 0 || !(largest < 1e-6)) return 1;
        Console.WriteLine("Test Passed");
        return 0;
    }
}
