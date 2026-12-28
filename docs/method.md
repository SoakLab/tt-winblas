# How tt-winblas gets exact products from an inexact multiplier

This page explains the method so that you can build it yourself, on this card or on another device. [The method in detail](details.md) has all rules and formulas, and many variations. It also says what did not work. The file names are those of the C++ library in [`src`](../src); the Python package has the same method in [`tt_winblas`](../tt_winblas).

## The problem

The matrix unit of a Blackhole core multiplies two tiles of 32 x 32 numbers. In one pass its multipliers take 7 bits of the left number and 5 bits of the right one. More passes take more bits, up to 11 and 10. After that the unit adds 16 products at a time: it lines them up with the largest exponent among them and keeps 11 bits below it. The sums in the registers and in the memory of the core can be FP32.

So an ordinary product of FP32 matrices (24 bits) comes out with about 10 right bits, and FP64 (53 bits) cannot even be stored in a tile.

## The idea

Write every number as a sum of small slices:

    a = a0 + a1 + a2 + ...      b = b0 + b1 + b2 + ...

Each slice has so few bits that the multiplier makes no error with it. Then

    A B = A0 B0 + (A0 B1 + A1 B0) + (A0 B2 + A1 B1 + A2 B0) + ...

is a sum of matrix products that are all exact. This is the error-free transformation of Ozaki, Ogita, Oishi and Rump (2012), and works on any device with a fast product of low precision.

**Cutting** uses only additions (Dekker, 1971). To round x to a multiple of a unit u, add a large constant whose last bit is u, and take it away again:

    s = (x + c) - c,  c = 1.5 * 2^23 * u  in FP32
    x = x - s         without an error; this is cut next

**What can be left out.** With slices of 6 bits, A_i B_j is about 2^(-6 (i + j)) of the largest products. Only the pairs with i + j below a limit are multiplied.

| Type | Slices | Products |
|---|---|---|
| FP16 (`exact=True`) | 3 | 6 |
| FP32 | 4 | 10; 28 or 78 if that is not enough |
| FP64 | 9, 10 or 12 | 45, 55 or 78 |

The smallest products are added first.

## What makes the slices exact on this card

**6 bits on both sides, from -32 to 32.** 7 by 5 bits look better, as the multiplier has them, but 16 products are added at a time. If a product near 2^11 is among them, the last bit of the others falls off. With at most 32 x 32 = 2^10 every one of the 16 survives.

**One unit for the 16 numbers that are added together.** The unit is a power of two that comes from the largest number of a group. If the 16 products had different units, they would have to be lined up again, and bits would be lost. The 16 numbers lie in a row of the left matrix and in a column of the right one. For FP64 a whole row or column has one unit, for FP32 16 numbers of the left and 16 x 16 of the right matrix have one, which is finer and leaves less out.

**A format that carries the unit.** The slices are stored in BFP8a: 16 numbers of 8 bits share one exponent of 5 bits. Because the 16 numbers have the same unit, nothing is lost, and because the exponent holds the place of the slice, no step is needed that shifts the results back. It is also half the size of FP16, so twice as much fits into the memory of a core. The numbers that share an exponent lie in a row of the tile. For the right matrix they have to lie in a column, so its tiles are stored turned, and the unit that reads them turns them back at no cost.

**Room for the exponent.** 5 bits of exponent are few. Rows of A and columns of B are therefore multiplied by powers of two first, which are taken back at the end. For FP64 this is only done if the numbers do not fit without it.

## Adding up

*FP32:* the sums are FP32 numbers in the memory of the core. Adding begins with the smallest pairs, so that rounding only touches the last bits.

*FP64:* the card has no FP64, so a sum has to be split over several FP32 numbers. The pairs are added in groups, of which the large ones are so small that their FP32 sum is exact: up to 2^24, all whole numbers are. 8192 products of slices fit under that limit, so a longer inner side is taken in parts. The sums of the groups become three FP32 numbers per result (`multiply.cpp`), by additions that also give their own rounding error (Knuth's two-sum). `join.cpp` puts the 64 bits of the FP64 result together from these three, and rounds once.

## How many slices are enough

What is left out is small next to *the largest number of the row times the largest number of the column*. A processor's error is small next to |A||B|, the product of the absolute values. If the numbers of a row differ much in size, |A||B| can be far smaller, and the product would be worse than a processor's.

So the card looks first. It multiplies the sizes of the numbers, to a few bits, which is one more fast product, and finds the smallest result. `modes.h` turns that into the number of slices. If even 12 are not enough, the PC computes the product. Where it helps, columns of A and rows of B are first brought to one size by powers of two that cancel in the product.

Slices that are 0 in the whole matrix are not multiplied. Matrices of small whole numbers in FP64 need one to four products instead of 55.

## FP16 without slices

The multiplier takes 11 bits of the left number, all that FP16 has, and 10 of the right one. Only one bit is missing. The last bits of the right matrix are therefore multiplied as a matrix of their own right after it, and both go into the same FP32 sums. That is about 2.3 times as fast as slices, with an error of up to three times that of a processor.

## Moving the data

One program multiplies all pairs (`feed.cpp`, `multiply.cpp`):

- The first core of each row of the grid reads slices of A and sends them to the other cores of its row. The first core of each column does the same with B. The two use different networks of the chip.
- Every slice is read once, stays in the memory of the cores, and is used for all the pairs it is in.
- The result is written while the next block is being multiplied.
- One call multiplies up to 4 tiles into one place. Starting a call costs as much as several tiles, so blocks are chosen that fill the calls.

If the matrices do not fit into the memory of the card, A is divided by rows and B by columns (`products.cpp`). Each piece of the result is then complete, and nothing has to be added on the PC.

## BLAS and LAPACK on top

All other functions are divided in halves until a product is the largest part: a triangle solve of size n is two of size n/2 and one product. Products go to the card, and small blocks to the PC. The matrices stay in the memory of the PC. For each product the library estimates the time on both sides, with sending and fetching, and takes the shorter one.

Eigenvalues and singular values need more than that. LAPACK reduces the whole matrix to two or three diagonals in one step, half of which is products with single vectors. Here a band comes first, for which products of matrices do nearly all the work. The PC then makes the band tridiagonal, or two diagonals for singular values. Real matrices larger than 1024 stay in the memory of the card during the first step, and their vectors during the last one. [The method in detail](details.md#eigenvalues-and-singular-values) has the steps.

## What did not work

- **Slices of 8 and 6 bits.** Fewer products, and each one alone is right. Among 16 added together the last bit is lost now and then. Test sums, not single products.
- **Slices in FP16.** They work, but take twice the memory, and the 4096 product took 19 instead of 16 ms.
- **FP64 with 45 products for everything.** As good as a processor for normally distributed numbers, 10 times worse if their sizes differ by 2^8. That is why the card looks at the sizes.
- **Judging by the norm of a row** instead of by each number of |A||B|. More matrices would have gone to the card, but the orthogonal matrices of a QR factorization came out 10 to 27 times less orthogonal than on the PC.
- **Triangles as ordinary matrices.** Next to the zeros there are results that consist of a single small product, and no number of slices up to 12 makes them exact relative to themselves. Triangles are divided into squares instead.
- **Strassen and Karatsuba.** They save products but need more additions between slices, which then no longer fit into 6 bits.
- **Making the error of a processor the reference.** Rows whose numbers differ by 2^300 have an error of four units in the last place on the PC too. Compare with a more exact calculation.

## What is general, and what fits only this card

General: cutting by additions, leaving out pairs, choosing the number of slices from |A||B|, adding in three numbers, dividing LAPACK until products remain.

This card only: 6 bits, groups of 16, turned tiles in BFP8a, 8192 as the longest inner side, and the way the data moves. For another device, find out how many bits its multiplier takes, how many products it adds before it rounds, and how many bits it keeps then. The rest follows from these three numbers.

## References

- T. J. Dekker, "A floating-point technique for extending the available precision", Numerische Mathematik 18 (1971)
- D. E. Knuth, The Art of Computer Programming, volume 2: the sum of two numbers with its error
- K. Ozaki, T. Ogita, S. Oishi, S. M. Rump, "Error-free transformations of matrix multiplication by using fast routines of matrix multiplication and its applications", Numerical Algorithms 59 (2012)
