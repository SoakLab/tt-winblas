// SPDX-License-Identifier: Apache-2.0
// The same as client.c in Java 22 or later, which can call a DLL without anything else. Scala and Kotlin can do the same.
// java --enable-native-access=ALL-UNNAMED Client.java, with C:\tt-winblas\bin in PATH
import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_DOUBLE;
import static java.lang.foreign.ValueLayout.JAVA_INT;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.util.Random;

public class Client {
    static final int ROW_MAJOR = 101, NO_TRANS = 111;

    public static void main(String[] arguments) throws Throwable {
        int n = arguments.length > 0 ? Integer.parseInt(arguments[0]) : 2000, nrhs = 100;
        try (Arena arena = Arena.ofShared()) {
            var linker = Linker.nativeLinker();
            var library = SymbolLookup.libraryLookup("tt_winblas.dll", arena);
            var dgesv = linker.downcallHandle(library.find("LAPACKE_dgesv").orElseThrow(), FunctionDescriptor.of(
                JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, ADDRESS, JAVA_INT, ADDRESS, ADDRESS, JAVA_INT));
            var dgemm = linker.downcallHandle(library.find("cblas_dgemm").orElseThrow(), FunctionDescriptor.ofVoid(
                JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_DOUBLE, ADDRESS, JAVA_INT, ADDRESS, JAVA_INT,
                JAVA_DOUBLE, ADDRESS, JAVA_INT));
            var random = new Random(1);
            MemorySegment a = arena.allocate(JAVA_DOUBLE, (long) n * n), b = arena.allocate(JAVA_DOUBLE, (long) n * nrhs);
            for (long i = 0; i < (long) n * n; i++) a.setAtIndex(JAVA_DOUBLE, i, random.nextDouble() - 0.5);
            for (long i = 0; i < (long) n * nrhs; i++) b.setAtIndex(JAVA_DOUBLE, i, random.nextDouble() - 0.5);
            MemorySegment lu = arena.allocate(a.byteSize(), 8).copyFrom(a), x = arena.allocate(b.byteSize(), 8).copyFrom(b);
            int info = (int) dgesv.invokeExact(ROW_MAJOR, n, nrhs, lu, n, arena.allocate(JAVA_INT, n), x, nrhs);
            dgemm.invokeExact(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nrhs, n, 1.0, a, n, x, nrhs, -1.0, b, nrhs);
            double largest = 0;
            for (long i = 0; i < (long) n * nrhs; i++) largest = Math.max(largest, Math.abs(b.getAtIndex(JAVA_DOUBLE, i)));
            System.out.printf("Java: info %d, largest residual %.1e%n", info, largest);
            if (info != 0 || !(largest < 1e-6)) System.exit(1);
        }
        System.out.println("Test Passed");
    }
}
