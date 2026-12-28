' SPDX-License-Identifier: Apache-2.0
' The same as client.c in Visual Basic: vbc /platform:x64 Client.vb, with C:\tt-winblas\bin in PATH
Imports System
Imports System.Runtime.InteropServices

Module Client
    Const RowMajor As Integer = 101, NoTrans As Integer = 111
    <DllImport("tt_winblas", CallingConvention:=CallingConvention.Cdecl)>
    Function LAPACKE_dgesv(layout As Integer, n As Integer, nrhs As Integer, a As Double(), lda As Integer, ipiv As Integer(),
                           b As Double(), ldb As Integer) As Integer
    End Function
    <DllImport("tt_winblas", CallingConvention:=CallingConvention.Cdecl)>
    Sub cblas_dgemm(order As Integer, transa As Integer, transb As Integer, m As Integer, n As Integer, k As Integer,
                    alpha As Double, a As Double(), lda As Integer, b As Double(), ldb As Integer, beta As Double,
                    c As Double(), ldc As Integer)
    End Sub

    Function Main(arguments As String()) As Integer
        Dim n = If(arguments.Length > 0, Integer.Parse(arguments(0)), 2000), nrhs = 100
        Dim random As New Random(1)
        Dim a(n * n - 1), b(n * nrhs - 1) As Double
        For i = 0 To a.Length - 1 : a(i) = random.NextDouble() - 0.5 : Next
        For i = 0 To b.Length - 1 : b(i) = random.NextDouble() - 0.5 : Next
        Dim lu = CType(a.Clone(), Double()), x = CType(b.Clone(), Double()), pivots(n - 1) As Integer
        Dim info = LAPACKE_dgesv(RowMajor, n, nrhs, lu, n, pivots, x, nrhs)
        cblas_dgemm(RowMajor, NoTrans, NoTrans, n, nrhs, n, 1, a, n, x, nrhs, -1, b, nrhs)
        Dim largest = 0.0
        For Each r In b : largest = Math.Max(largest, Math.Abs(r)) : Next
        Console.WriteLine("Visual Basic: info {0}, largest residual {1:E1}", info, largest)
        If info <> 0 OrElse Not largest < 0.000001 Then Return 1
        Console.WriteLine("Test Passed")
        Return 0
    End Function
End Module
