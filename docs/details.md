# The method in detail

[How it works](method.md) explains the ideas in a few pages. This page has everything that is needed to build the same again, on this card or on another device, and the many ways in which it can be changed. [한국어](ko/details.md) It is long on purpose: anybody should be able to use, change and improve what is written here.

What each part says is marked:

- **Built**: it is in the sources of this repository, runs on the card, and is measured in [Benchmarks](benchmarks.md) or tested in `tests`.
- **Checked**: [`tests/variations.py`](../tests/variations.py) computes it with a simulated multiplier and compares the result with an exact one. It needs only Python and NumPy.
- **Described**: it follows from the rest, and is written down so that it can be built. Nobody has measured it here.

All variations can be combined with each other, unless a section says that two of them do not go together.

A description is no permission from others: some variations may be covered by patents that are older than this page. Look before you sell something. This is not legal advice.

Contents: [1 The multiplier](#1-the-multiplier) · [2 Cutting](#2-cutting) · [3 The rule](#3-the-rule-for-products-without-an-error) · [4 Storing](#4-storing-the-slices) · [5 Pairs](#5-which-pairs-to-multiply) · [6 Adding up](#6-adding-up) · [7 How many slices](#7-how-many-slices-are-enough) · [8 Sizes](#8-sizes-that-differ-much) · [9 Without cutting](#9-numbers-that-nearly-fit) · [10 Moving](#10-moving-the-data) · [11 Large matrices](#11-matrices-larger-than-the-memory) · [12 Other functions](#12-blas-lapack-and-complex-numbers) · [13 Card or PC](#13-card-or-pc) · [14 Programs without a change](#14-programs-that-are-not-changed) · [15 TT-NN and TT-Metalium](#15-in-tt-nn-and-tt-metalium) · [16 Other devices](#16-other-devices-and-other-uses) · [17 Tables](#17-what-is-built)

## 1 The multiplier

The task: C = A B, with A of m rows and B of n columns and an inner size k, in a precision that the device does not multiply in, or not fast. The device has a fast multiplier with few bits. Five numbers describe it:

| | Meaning | p150a, one pass |
|---|---|---|
| L | bits of a left number that it multiplies, without the sign. It ignores the others | 7 |
| R | the same for a right number | 5 |
| P | how many products it adds at a time, lined up at the largest exponent among them | 16 |
| K | how many bits it keeps of these products, from the first bit of the largest one on | 11 |
| S | bits of the sums: 24 for FP32, 31 for whole numbers of 32 bits with a sign | 24 |

The values for the p150a are found by tests on the card. More passes of the same multiplier take other bits of the numbers: up to 11 of the left and 10 of the right one.

*Checked* with other values: 8 x 8 bits as in BF16, 11 x 11 as in FP16, 24 x 24 as in FP32, whole numbers of 8 and of 4 bits with sums of 32 bits, 11 x 11 bits with K = 14 and P = 4 or 1.

## 2 Cutting

**The rule.** A number x is written as x = x0 + x1 + x2 + ... Slice i is a whole number of units u_i, and u_(i+1) = u_i / 2^t if slice i+1 has t bits. The first unit is a power of two that comes from the largest magnitude M of the numbers that share it: M is at least 2^(t-2) and less than 2^(t-1) units. Rounded to the nearest unit, a slice is from -2^(t-1) to 2^(t-1), both included. What is left is at most half a unit, which is 2^(t-1) of the next one. So all slices have the same range.

*Built*: t = 6, slices from -32 to 32. With M between 2^e and 2^(e+1) the first unit is 2^e / 16.

**Cutting by an addition.** Let c = 1.5 x 2^23 x u in FP32. Then s = (x + c) - c is x rounded to a whole number of u, and x - s is exact. The 1.5 keeps the sum in the same power of two for negative x. *Built* for FP32 (`tt_winblas/kernels/cuts.cpp`). There the first unit is never less than 2^4, after the powers of two below, so that the fourth one still has an exponent in the format of section 4.

**FP64 with FP32 additions** (*built*, `tt_winblas/kernels/cut.cpp`):

1. The 64 bits come as two words of 32 bits. By operations on the bits x is written as p + q + r, FP32 numbers with 24, 23 and 6 of its 53 bits. For q and r the bits are put behind a leading 1, which is subtracted again. This is exact down to 2^-74; smaller numbers keep only p, and below 2^-126 a number counts as 0. The powers of two below keep the numbers that matter away from there.
2. For each slice: c = 1.5 x 2^23 x u; s = (p + c) - c; p = p - s.
3. After the third slice there is room in q for r: q = q + r. With wide slices (section 5) that is after the second one, and with more than 10 slices after the fourth. From there on two numbers hold all that is left.
4. Then p and q are put in order with Dekker's exact sum: h = p + q; q = q - (h - p); p = h. The last four slices (with wide slices, the last three) come from p alone, which holds all that they need.
5. u = u / 2^6, and on with the next slice.

**Which numbers share a unit.** The unit belongs to a set of numbers, and it is finer if the set is small:

| Set | Left matrix | Right matrix | |
|---|---|---|---|
| a whole row / a whole column | yes | yes | *built* for FP64 |
| 16 numbers of a row / a square of 16 x 16 | yes | yes | *built* for FP32 |
| 32 numbers, with 32 or 16 on the other side; other multiples of P | yes | yes | *checked*; *described* |
| the whole matrix | yes | yes | *checked* |
| a tile, a block of a core, a part of the inner size (section 6) | yes | yes | *described* |
| one number, if P = 1 | yes | yes | *checked* |

The P products that are added at a time must have the same unit. So a set must contain the numbers that take part in them. With a unit for 8 numbers and P = 16 bits are lost: `variations.py` shows that too.

Sums of FP32 are only exact if all their products have the same unit, as with whole rows and columns. With smaller sets each group of P products is exact, but the sums are rounded like those of a processor. That is enough for a result in FP32, not for one in FP64.

**Before cutting.** Rows of A and columns of B can be multiplied with powers of two, which are taken back at the end by adding to the exponents. *Built*: for FP32 the largest magnitude of each row or column is brought into [2^14, 2^15). Of 16 columns that share a unit, those with at least half the size of the largest one take its power, because one for each would make the unit coarser. For FP64 the largest magnitude is brought into [1/2, 1), but only if the numbers do not fit without it (section 4), or before the scaling of section 8.

**Other ways to cut:**

- *Checked*: rounding by an instruction instead of an addition; cutting off instead of rounding, which gives t-1 new bits for each slice; taking the digits from a whole number, from the last slice to the first: add 2^(t-1) to it; the last t bits of this sum, minus 2^(t-1), are the slice; the sum without its last t bits is the number for the next one.
- *Checked*: slices of different widths, such as one of 5 bits first and then ones of 6.
- *Described*: slices without a sign, from 0 to 2^t - 1, with a sign bit elsewhere, or with a constant added to all numbers and its part of the product subtracted afterwards (the sums of rows and columns are enough for that); a first slice in the format of the device itself, which takes the first bits of each number, and slices with units for the rest; cutting on the PC, in the reader of the data, in a table of all values for short formats, or in a unit for vectors as here; cutting one matrix ahead of time and keeping its slices for many products.
- *Described*: numbers of other formats, by the same steps from their bits: FP8, FP16, BF16, FP32, FP64, FP128, numbers in two or four parts (double-double, quad-double), block floating point, posits, decimal numbers after a change to binary, whole numbers and fixed-point numbers of 8 to 128 bits and longer ones. Only the number of slices and the way to get at the bits change.

## 3 The rule for products without an error

Let the slices of the left matrix have ta bits and those of the right one tb. Products of slices are added without an error if

- ta - 1 <= L and tb - 1 <= R,
- ta + tb - 2 <= K - 1, or <= K if P = 1,
- n x 2^(ta + tb - 2) <= 2^S for n products in one sum (less than that, for whole numbers).

Why: the largest magnitude, 2^(t-1), is a single bit, and all others have at most t-1 bits. So the multiplier takes every number whole. A product is at most 2^(ta+tb-2) units. If this one is among the P products, K bits from its first bit on still reach down to one unit. If P = 1, it is a single bit itself, and all other products have at most ta+tb-2 bits. And FP32 holds all whole numbers up to 2^24.

On a p150a this gives 6 and 6 bits: 5 <= 7, 5 <= 5, 10 <= 10. A sum can take 2^24 / 2^10 = 16384 products.

*Checked*: for the eight multipliers in the test and all widths from 3 to 12 bits for which a sum has room, the simulated sums are right if the first two conditions hold, and wrong if they do not. For the third one, sums of the largest products are right up to its limit.

7 and 5 bits multiply with the same rule. They are not better: 61 products for FP64 instead of 55, because the pairs fit together less well.

**With several passes.** If a device multiplies further bits in further passes, L and R grow, and the time grows with the passes. One pass with more slices or more passes with fewer slices: the rule covers both. *Built*: one pass. *Described*: 2, 3 or 4 passes, also different numbers of them for different pairs.

## 4 Storing the slices

*Built* (`tt_winblas/kernels/formats.h`): BFP8a, where 16 numbers of a row share an exponent of 5 bits, and each has a sign and 7 bits. The 16 numbers have the same unit, so nothing is lost. The exponent holds the place of the slice, so that slices need no whole-number format with a place of their own. A tile of 32 x 32 numbers takes 1088 bytes instead of the 2048 of FP16.

- **FP32.** The exponent of 5 bits has room for 30 powers of two, which is enough for four slices of a number below 2^15. They keep their real size. A square of 16 x 16 numbers of the right matrix shares a unit, so its rows do too, and its tiles are stored as they are.
- **FP64.** Ten slices do not fit into 30 powers of two. So slice i is stored 2^(6i + 2) times as large as it is, the same for all matrices, and that is taken back when the sums are added up. Then largest magnitudes from 2^-12 to below 2^13 fit; other rows and columns get a power of two first.
- **FP64, right matrix.** A whole column shares a unit, but the exponent belongs to a row. So these tiles are stored turned: the columns are rows in memory. The unit that reads them turns them back.
- After the slices comes one more tile, with the sizes of the numbers (section 7), and then the wide slices (section 5).

The kernels can also store slices in FP16, with an exponent for each number (`WB_FORMAT`). An earlier version did that. It takes twice the memory and was slower.

*Described*: BFP4 and BFP2 for slices of few bits; block formats with an exponent of 8 bits, which need no powers of two; whole numbers of 2, 4 or 8 bits with one place for each slice, block, row or matrix; two slices of 4 bits in one byte; numbers of 6 bits packed without gaps; blocks of 8, 32, 64 or other sizes; a unit for a column of the block for the right matrix instead of turning it; all slices of a tile one after the other, or all tiles of a slice, or a slice in the memory of the cores and another one in DRAM; packing slices that are mostly 0.

## 5 Which pairs to multiply

A B = sum of A_i B_j over all i and j. With slices of 6 bits, A_i B_j is about 2^(-6(i+j)) of the largest products. *Built*: all pairs with i + j < q:

| Type | q | Products |
|---|---|---|
| FP16, exact (in Python) | 3 | 6 |
| FP32 | 4 | 10 |
| FP64 | 9 with wide slices | 45 |
| FP64 | 10 | 55 |
| FP64, sizes that differ up to about 2^40 | 12 | 78 |

**Wide slices** (*built*). In each sum over i + j = q-1 and for each j, the slice of A can take along all that is left of A, rounded with 2 bits more. That is an own slice for each i: all that is left after slice i-1, with 8 bits. Its products can reach 2^12 units, so up to two bits may be lost where 16 of them are added. That is as little as what is left out anyway. In the test this makes the error of 45 products a quarter of what it is without it (*checked*). It is not as small as with 55, but with it 45 products are as exact as a processor if the numbers of a row or column do not differ much in size.

**Slices of zeros** (*checked*). Slices that are 0 in the whole matrix are left out with all their pairs. *Built* in Python for FP64, for the last slices of a matrix. Whole numbers up to 9 in FP64 need one product, those up to 1000 need four, and both results are exact.

**Other choices:**

- *Checked*: slices of different widths on the two sides: pairs are chosen by the sum of their places in bits, not by i + j; narrow slices at the end; 3 x 3 up to 9 x 9 bits.
- *Described*: a pair is left out for single blocks, tiles, rows or cores in which a slice is 0 or small enough, with a table of the largest magnitudes; A_i (B_j + B_(j+1)) as one product if the multiplier has room for the sum; Karatsuba's and Strassen's ways to save products, where a sum of two slices has room in the multiplier (not on this card); the last sums in fewer passes or in a coarser format; the pairs in an order that gives an early result, which is made better as long as there is time; stopping when the next sums no longer change the rounded result.
- *Described*: A^T A and A A^T need A_i^T A_j only for i <= j, because the other one is its transpose. The same holds for symmetric and Hermitian matrices, and for powers of a matrix.

## 6 Adding up

**One sum for a group.** All pairs with the same i + j have products that are whole multiples of the same unit. g pairs can share an FP32 sum without an error if g x k x 2^10 <= 2^24. *Built* for FP64: the last four values of i + j are one group each, because rounding there is as small as what is left out. In the library g is a power of two, so that few different programs are needed. For FP32 all ten pairs go into one sum. The sums are collected in the memory of the core by the unit that writes the results.

**The inner size in parts** (*built*). For FP64 it is taken in parts of at most 8192, for which two pairs fit into a sum. The parts are added in three FP32 numbers.

**Three numbers for a result.** *Built* (`tt_winblas/kernels/multiply.cpp`): a group with i + j = s has the factor 2^(-6s - 4), which takes back the powers of section 4. Going from the largest to the smallest sum, x is added to h with Dekker's exact sum, what that rounds off to m in the same way, and what is still left to l. Dekker's sum is right here without comparing sizes, because all sums before are multiples of a larger unit or of the same one, and a sum is at most 4 bits longer than FP32 holds.

**The 64 bits of the result** (*built*, `tt_winblas/kernels/join.cpp`, `fp64.h`): h, m and l are put in order with Knuth's sum of two numbers. Then the bits of each are added to a whole number of two words, whose last bit is 2^(e-61), where e is the exponent of h. This number is made positive, shifted until its first bit is bit 63, and rounded once to 53 bits, a half to the even neighbor. If rows or columns had been multiplied with powers of two, these are taken back after that (`tt_winblas/kernels/shift.cpp`): what is too large then becomes infinite, and what is below 2^-1022 becomes 0.

**FP32** (*built*): the sums are FP32 numbers, and the smallest pairs are added first.

**Other ways:** *Checked*: two numbers h and m instead of three (error 2e-15 instead of 2e-17 in the test); one FP64 sum if the device or the PC has that; one long whole number that takes all sums and is rounded once. *Described*: a long number in the memory of the core or next to the multiplier, with 64 to several thousand bits, which makes the result the correctly rounded one, and the same in every order and with any number of cores; sums of whole numbers in 32 or 64 bits; four and more FP32 numbers for FP128 or double-double; adding pairwise, or with Kahan's or Neumaier's sum; adding on another core, on the way through the network, on the PC, or in the memory; rounding up, down, to zero or at random instead of to the nearest; an interval as the result, with what is left out as its width.

## 7 How many slices are enough

What is left out is small next to *the largest magnitude of the row times that of the column*. A processor's error is small next to |A| |B|, the product with all signs taken away. So the smallest number of |A| |B| decides.

*Built* (`src/modes.h`, `tt_winblas/kernels/least.cpp`):

1. Next to the slices each matrix has a tile with |x| / 2^e, where 2^e is the power of two of the largest magnitude of its row or column. Rows of zeros get 1: nothing can go wrong in them.
2. The card multiplies these like one more pair, in the same program as the slices, so that only the sums and one more tile of each matrix are added to its work. If the inner size is taken in parts (section 6), a program of its own does it. The few bits that the multiplier takes are enough: the result is 0.85 to 1 times the real one for numbers with a normal distribution (*checked*). With sizes that differ more it can be less, which only leads to more slices.
3. Each core finds the smallest number of its part of the result, before the next part takes its place, and writes only that. The smallest one of all is compared with

   least(k) = 5 x 18.5^2 / 256 x sqrt(d x k) x 2^(-6q) / limit

   where q is the order of section 5, d says how much is left out, counted in products of slices, and limit is the largest error that is accepted. 18.5 is the average size (root of the mean square) of numbers spread evenly from -32 to 32, and 256 = 16 x 16 comes from the first units, which are 1/16 of the powers of two in step 1. d x k products add up like steps in random directions, to a typical length of sqrt(d x k) steps, and not one number in a million passes 5 times that.
4. If the smallest number is less than that, the smallest q for which it is enough is taken. If none is, the PC computes the product. FP32 matrices with infinite numbers or NaN get the size 0 there, which sends them to the way of FP64.

The number of slices can also be guessed before anything is multiplied: *built* in Python, from 16 rows and 16 columns.

| | q | d | limit |
|---|---|---|---|
| FP16, exact | 3, 4, then 7 and 12 with sums as for FP64 | 4, 5, 8, 13 | 1e-4 |
| FP32 | 4, then 7 and 12 with sums as for FP64 | 5, 8, 13 | 1.5e-6, 3e-7, 3e-7 |
| FP64 | 9 wide, 10, 12 | 2, 11, 13 | 4e-16, 1e-15, 1e-15 |

The formula is for units that a whole row shares. With q = 3 and 4 only 16 numbers do, and the real error stays below a third of the limit.

*Described*: a limit that the caller gives; a bound that always holds instead of a likely one: k x (what is left out of a pair) without the square root and the 5; the number of slices for each block of the result, so that only the blocks that need it get more; making only the missing pairs, with the sums kept; the error computed and returned next to the result; the number of slices from the exponents of the matrices alone; from the last product of the same program; or from a test with random vectors, C v against A (B v).

## 8 Sizes that differ much

If column k of A is large and row k of B is small, everything else in A is measured against that column, though it has no greater part in the product. *Built* (`src/fp64.cpp`, *checked*): a diagonal matrix D of powers of two is chosen for which column k of A D and row k of D^-1 B are of one size: the power is half the difference of the exponents of their largest magnitudes, rounded down. Rows of A and columns of B are brought to one size before. Then (A D)(D^-1 B) = A B is multiplied. In the test the error goes from 0.2 to 2e-17. This is the inside scaling of Ballard, Benson, Druinsky, Lipshitz and Schwartz.

It is done before the last q of section 7 is tried, if the matrices need it: the largest exponent of a column of A plus the largest one of a row of B is at least 2 more than the largest sum of both for one and the same k. After that the smallest q is tried again. When the powers of the rows and columns are taken back from the result, those above 2^900 are taken in two steps, so that nothing leaves FP64 on the way.

*Built*: the card finds the largest magnitude of each row of A and column of B. Those that are infinite or NaN, and those that are not 0 but at most 2^-950, are marked. The PC computes these rows and columns of the result, and all else comes from the card. In the library this is done for at most 32 of them.

*Described*: sorting the inner index by size and multiplying the parts one after the other, each with units of its own; the few large rows or columns taken out and multiplied separately; scaling in several rounds; powers of two for tiles.

## 9 Numbers that nearly fit

*Built* for FP16 in Python (`tt_winblas/kernels/direct.cpp`, *checked*), for matrices without infinite numbers and NaN: the numbers have 11 bits. In three passes the multiplier takes 11 bits of the left number and 10 of the right one. So nothing is cut:

1. A B' is multiplied in three passes: 7 x 5 bits, and the two next larger products of parts. The fourth, of the two last parts, is less than 2^-10 of the whole and is left out.
2. The bits that the multiplier ignores, one for each right number, are a matrix E of their own: E = B - B'. Its numbers are single bits with their exponents, in BF16.
3. A E is multiplied in one pass and goes into the same FP32 sums.
4. The sums are rounded to FP16 in the vector unit, a half to the even neighbor.

This takes half the time of slices or less. The error is 1.4 to 2.2 times that of a processor for random matrices of 1024 to 8192, and up to three times for small ones with numbers of very different sizes.

*Checked* for other sizes, with exact sums: numbers of 8, 11 and 16 bits on multipliers of 5 x 5, 7 x 5 and 8 x 8 bits, without the smallest pair. If two parts hold the whole number, there are no ignored bits, and three products are enough. *Described*: the ignored bits on the left side or on both; two or more matrices of them; numbers of 9 to 24 bits; the same for the first two parts of FP32.

## 10 Moving the data

*Built* (`tt_winblas/kernels/feed.cpp`, `multiply.cpp`, `src/card.cpp`): one program multiplies all pairs of slices. Cutting and multiplying are two programs, with the slices in DRAM between them. For FP64 there are programs before and after them: the largest magnitudes, and putting the results together.

- The cores are a grid. Each one makes a block of the result, m/rows by n/columns, and works through it in smaller blocks.
- The first core of each row of the grid reads the slices of A from DRAM and sends them to the other cores of its row at once. The first core of each column does this with B. The two use the two different networks of the chip.
- All slices of a block are in the memory of the cores together and are used for every pair they are in: 10 slices of each matrix are brought for 55 products.
- There is room for two blocks: while one is multiplied, the next one arrives.
- The core that has nothing to do with a part of a block at the edge takes part in the transfer nevertheless and drops it, so that everything arrives at the same address everywhere.
- Finished tiles are written whenever some are there, in between the waiting for the next slices.
- One call of the matrix unit makes up to 4 tiles of the sums at once, side by side or one below the other.

**Cutting with teams of cores** (*built* for FP32, `tt_winblas/kernels/cuts.cpp`, `team_read.cpp`, `team_write.cpp`). The first unit of a row depends on its largest magnitude, so a core that cuts has to know the whole row before it can begin. One core for each row of tiles would have to read the row twice or keep all of it, and a matrix with few rows would keep few cores busy. So a team of up to 14 cores shares each row of a left matrix and each column of a right one:

1. Every core reads its part of the row once, keeps it in its memory and finds the largest magnitudes in it.
2. The cores of a team send each other what they found, 1024 bytes each, over the network of the chip.
3. Now each core knows the powers of two and the units of the row, cuts the part that it still has, and writes the slices and the tile with the sizes. The first core of the team writes the powers of two.

If not even one part of a row fits into the memory of a core, the part is read twice. Both matrices of a product are cut at the same time in one program, each by a part of the teams, in proportion to their rows and columns. The size of a team is the one with the shortest estimated time: the most rows that a team has, times (its longest part of a row in tiles + 2 + a quarter for each core of the team). At 2048 x 2048 both matrices take 0.37 ms instead of 0.68 ms with one program for the powers of two and one for the slices of each matrix.

**No arguments of its own for each core** (*built*). A program for the card can give each core other arguments. On a grid of 110 cores that took 0.035 to 0.045 ms at every start, however few they were. So all cores get the same arguments, and each one works out from its place in the grid what it has to do: which part of the units, which rows and columns, and to which cores it sends (`share.h`, `team.h`, `feed.cpp`).

*Described*: the same for FP64; teams that keep the slices in their memory for the product instead of writing them to DRAM; the largest magnitudes found on the way when the matrix is written, and kept with it; teams of cores on several cards.

**Choosing the blocks** (*built*, `choose` in `card.cpp`). A core has `rows` x `columns` tiles of the result and works in blocks of `high` x `wide` tiles, for which it gets `deep` tiles of the inner size at a time. All heights ceil(rows / i) and all widths ceil(columns / i) are compared, for both directions of the call. The time is estimated, and the shortest is taken:

    deep  = min(k, (room - 4096 x (groups x high x wide + high + wide + 6))
                   / (2 x 1088 x (left slices x high + right slices x wide)))
    calls = across x (full x ceil(size / 4) + ceil(rest / 4))
    turns = 2 x ceil(across / other size) x (full x odd(size) + odd(rest))
    work  = pairs x k x calls x 60 + ceil(k / deep) x (groups x calls x 150 + turns x 600)
    blocks = ceil(rows / high) x ceil(columns / wide)
    feed  = k x blocks x max(160 x left slices x high, 200 x right slices x wide)
    first = min(work, feed) / (blocks x ceil(k / deep))
    cost  = max(work + feed / 10, feed) + first

k is the inner size in tiles and `room` the free memory of a core in bytes. If the tiles of a call lie side by side, `size` is `wide`, `full` and `rest` are the quotient and what is left of columns / wide, `across` is `rows`, and the other size is `high`. If they lie one below the other, it is the other way round. odd(n) is 1 if n is more than 4 and cannot be divided by 4: then the size of the calls changes within a block, which takes time. The numbers are clock cycles, chosen so that the formula finds the best blocks among those that were measured on a p150a: for 14 shapes from 512 to 8192 with and without the check of section 7 the chosen ones take 0 to 4 % longer than the best ones, with three exceptions of up to 16 % below 1 ms. For another device they have to be measured again.

**Programs are used again** (*built*). Compiling a program for the card takes seconds. In the library the sizes are arguments, not constants, so that one compiled kernel serves all sizes. The finished program is kept under a key made of all that differs, and a new start changes only the addresses and which part of the matrices is meant.

*Described*: slices passed on from core to core (Cannon's way, rings) instead of sent to all; result blocks that stay in place while both matrices move, or one matrix that stays while the other one and the results move; matrices that already lie in the memory of the cores; one group of cores that cuts and another one that multiplies, at the same time and without DRAM between them; cutting in every core from numbers that are sent once; several cards, with rows, columns, pairs of slices or parts of the inner size divided among them, and the sums added over the links between the cards; results in the memory of the cores for the next step.

## 11 Matrices larger than the memory

*Built* (`src/products.cpp`, `tt_winblas/_split.py`): the rows of A and the columns of B are divided. Each piece of the result is then complete. If the inner size has to be divided, the PC adds up the parts: in Python only if it alone is too long, in the library if it is more than four times as long as the rows and the columns, which are otherwise halved until the pieces fit.

- In Python one matrix, or as much of it as fits, stays on the card while the other one passes by. Pieces of 8192, 4096 and so on down to 32 rows and columns are compared, with either matrix staying, and the way that sends least is taken.
- In Python the PC gathers the next piece and puts away the last one while the card is busy.
- The bits go to the card as they are, and are cut there: 8 bytes for a number instead of 10 slices.
- The memory for pieces on their way is used again and again.

*Described*: sending, cutting, multiplying and fetching all at the same time, for different pieces; the same between the memories of several cards, between DRAM and the memory of the cores, or between a disk and the PC; slices kept on the card for the matrix that is used most often; pieces in an order in which each one shares a matrix with the one before.

## 12 BLAS, LAPACK and complex numbers

**In halves** (*built*, `src/blas.cpp`, `src/lapack.cpp`). These functions are divided until products are the largest part of the work:

| Function | Steps |
|---|---|
| Triangle solve | solve with the first half; second half = second half - product; solve with it |
| Triangle product | the same in the other order |
| A A^T, A B^T + B A^T | up to 2048 one product of the whole; above that two halves on the diagonal, and one product (two for A B^T + B A^T) beside them |
| Products with a symmetric or Hermitian matrix | the missing half is filled in, then one product |
| Cholesky | first half; triangle solve; A A^T; second half |
| LU | left half of the columns; exchange rows; triangle solve; product; right half; exchange rows |
| QR, with Q = I - V T V^H | left half; apply Q^H = I - V T^H V^H to the right half with two products; right half; the part of T between them with one more product |
| Inverse from LU | inverse of U in halves; solve X L = U^-1; exchange columns |
| Inverse from Cholesky | inverse of the triangle in halves, then its product with its own transpose |
| Systems, least squares | from these |

Halves are cut at whole tiles. Small blocks go to the PC, with one thread if they are narrow. In QR the triangle at the top of V is left out of the products and multiplied for itself: next to its zeros and ones all other numbers would look small, and more slices would be needed. For the same reason triangles are divided into squares instead of being filled with zeros.

**Rows and columns.** BLAS stores matrices by columns, the card works on rows. The library therefore computes C^T = B^T A^T: what lies in memory as a column is a row on the card, and nothing has to be turned.

**Complex numbers** (*built*, `src/products.cpp`, *checked*). Each number a of A becomes the 2 x 2 matrix [re, -im; im, re]. B and C stay as they are in memory: a complex number is two rows of a real matrix. So a complex product is one real product with twice the rows and the inner size.

*Described*: two or four real products for real and imaginary parts, or three with Gauss's trick; slices of real and imaginary parts next to each other.

### Products of 8-bit whole numbers

*Built* (`src/integers.cpp`, `src/bytes.cpp`): C = alpha (A + a0) (B + b0) + beta C + C0, with 8-bit numbers in A and B and 32-bit ones in C. Nothing is cut here. The multiplier of the p150a has a mode for whole numbers: in four passes it multiplies numbers of 8 bits, and it adds up the products in 32 bits.

1. The mode takes numbers from 0 to 255. So 128 is added to numbers with a sign on their way to the card, which flips one bit of them. On the card each number is one byte.
2. 32768 products of numbers up to 255 have a sum below 2^31, so none of the sums has an error. A longer inner size is taken in parts, and the PC adds their results in FP64.
3. What is still to be added to the numbers, x to those of A and y to those of B, follows from the sums of rows and columns:

       sum of (a + x) (b + y) = sum of a b + y (sum of a) + x (sum of b) + k x y

   x and y have the offsets of the caller and the 128 of step 1 in them. The PC computes these sums while the card multiplies, and leaves out those whose factor is 0.
4. The PC multiplies by alpha, adds the rest, rounds to the nearest whole number and limits it to 32 bits. The numbers before that are exact in FP64.

For small matrices the PC does the same with instructions that add four products of bytes at a time (AVX-512 VNNI), or with 16-bit numbers on processors that have only AVX2. Neither loses a bit.

*Tried*: two products in the way of FP16. The left numbers stay whole, the right ones are cut into b = 16 b1 + b0 with both parts from -8 to 7, and the sums are exact in FP32 up to an inner size of 16384. For 8192 x 8192 the multiplication alone took 5.1 ms instead of 8.2 ms, without the cutting and the joining. -128 does not fit into BFP8a next to odd numbers, so it would need another format. From memory to memory most of the time is PCIe, so the simpler way was built.

*Checked*: steps 1 to 4, the two products of 8 and 4 bits, and 16-bit numbers as four products of their bytes, of which the upper one has a sign and the lower one has none.

*Described*: 4-bit and 2-bit numbers in one pass; one matrix with 16 and one with 8 bits; both sides cut into 4 bits, for multipliers with fewer bits; the sums of rows and columns, the offsets, alpha and the rounding on the card, so that a result of 8 bits comes back; another number than 128, or a different one for each row or column; matrices of 8-bit numbers that stay on the card; the slices of FP32 and FP64 numbers (section 2) as bytes in this mode, with 128 added to them in the same way and sums without an error up to 32768 products.

Sources: the functions [`gemm_s8u8s32`](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/cblas-gemm-integer.html) of Intel MKL and [`dnnl_gemm_u8s8s32`](https://uxlfoundation.github.io/oneDNN/group_dnnl_api_blas.html) of oneDNN for the names, the arguments and what they mean; the [description of the Tensix core](https://github.com/tenstorrent/tt-isa-documentation) for the mode of the multiplier.

### Products of 16-bit whole numbers

*Built* (in the same files): the same with 16-bit numbers in A and B. The multiplier takes 8 bits, so each number is cut into two bytes.

1. 32768 is added to all numbers, which makes them numbers from 0 to 65535: a = 256 h + l and b = 256 m + n, where all four parts are from 0 to 255. The high bytes and the low bytes go to the card as two matrices.
2. With them

       sum of a b = 65536 (sum of h m) + 256 (sum of h n + l m) + sum of l n

   One program computes the three sums S2, S1 and S0 in one go: every core gets both bytes of its rows and of its columns once, and adds the four products up where they are. S1 has two products for each number of the inner size, so an inner size of up to 16384 keeps all sums below 2^31. A longer one is taken in parts.
3. The cores make one long number of the three sums, so that less has to go over PCIe. The last 8 bits of S0 are its first ones. The rest of S0 is added to S1, whose last 8 bits come next, and the rest of S1 is added to S2, which follows as a whole. That gives two 32-bit numbers without a sign, W0 and W1, and the sum is 2^32 W1 + W0.
4. The rest is as with 8 bits: the PC takes off what 32768 has added, with the sums of the rows and columns, and rounds in the end. The numbers before that are exact in FP64 up to an inner size of 2^20.

The PC multiplies two pairs of 16-bit numbers with one instruction and adds them to a 32-bit number (AVX-512 VNNI or AVX2). For large numbers two pairs can already be too much for that. So the PC takes 256 numbers of the inner size at a time and looks for the largest number on each side. If 256 products of that size stay below 2^31, it adds them up directly, and moves the sums to FP64 before they could get too large. If not, it cuts b = 256 m + n, where m has the sign and n is from 0 to 255: 256 products with either half always stay below 2^31.

*Tried*: the instruction of the vector unit that multiplies whole numbers of 23 bits (`SFPMUL24`). With the functions of TT-Metalium a product of two tiles of numbers takes 298 clock cycles and adding it to a sum 178. For 8192 x 8192 that would be 1.7 s on all cores. The four products of bytes take 0.032 s.

*Checked*: steps 1 to 4, and the halves for the PC.

*Described*: high bytes with their sign and low bytes without one, for multipliers that take both; three products instead of four, with (h + l) (m + n) for the middle sum, for multipliers of 9 bits; a single 32-bit number for each result, where the largest numbers of the rows and columns show that the results fit; only one of the matrices cut, if the other one has 8 bits, which takes two products and two sums; halves of 6 bits for 12-bit numbers, and of 5 to 7 bits for 10 to 14; the test for the largest numbers also for the card, to leave the high bytes out where they are all the same; the least number of each matrix instead of 32768, as below for 32 bits.

Sources: [`gemm_s16s16s32`](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/cblas-gemm-integer.html) of Intel MKL for the name, the arguments and what they mean; the [description of the Tensix core](https://github.com/tenstorrent/tt-isa-documentation) for the multiplier and `SFPMUL24`.

### Products of 32-bit whole numbers

*Built* (`src/long_integers.cpp`, `src/bytes.cpp`): C = alpha A B + beta C with 32-bit numbers in A and B and 64-bit ones in C, all with a sign. The way is that of 16 bits with as many bytes as the numbers need.

1. The PC looks for the least number u and the largest one of A, and v and the largest one of B. The numbers a - u and b - v have no sign. If the largest of a - u is below 2^8, 2^16 or 2^24, each number of A is sent as 1, 2 or 3 bytes, otherwise as 4, and the same with B. Every byte is a matrix of its own.
2. With p bytes for A and q for B there are p + q - 1 places: S_i is the sum of all products of byte r of a - u and byte s of b - v with r + s = i, and counts 256^i times. One program computes all of these sums in one go. S_i has at most min(p, q) products for each number of the inner size, so the inner size may be 32768 / min(p, q) at a time, rounded down to a multiple of 32, and all sums stay below 2^31.
3. The cores make one long number of the sums as in step 3 above: 8 bits of each sum go to their place, the rest is added to the next sum, and the last one follows as a whole. For one place that is one 32-bit number, for two to five two, for six and seven three.
4. The PC adds what is missing, in whole numbers of 128 bits:

       sum of a b = sum of (a - u) (b - v) + v (sum of a) + u (sum of b) - k u v

   Then come alpha, beta C and the results of other parts of the inner size, and only at the very end is the number limited to 64 bits.

The PC does small products itself. It takes 128 numbers of the inner size at a time and multiplies in FP64 with an instruction that multiplies and adds at once. That has no error as long as 128 times the largest a times the largest b is at most 2^53. Otherwise b = 65536 m + n with both halves from -32768 to 32768, for which it always holds: 128 x 2^31 x 2^15 = 2^53. The sums are then added up in 64 bits, and moved to 128 bits every 32768 numbers. On the processor of the measurements this was 12% to 17% faster than the instruction for whole numbers of 32 bits (`VPMULDQ`). With AVX2 alone the PC uses that one.

*Checked*: steps 1 to 4 for all pairs of 1 to 4 bytes, with any numbers and with the smallest and the largest ones, and the halves for the PC.

*Described*: numbers of 64 bits and longer, in the same way with more places and more 32-bit numbers for the result; numbers without a sign, for which only the search for the least number changes; bytes that are the same for all numbers left out in the middle, too; the least number for each row or column instead of one for the matrix; fixed-point numbers, which are whole numbers with a unit; fewer products for the pairs of bytes by sums of bytes, for multipliers of 9 bits; as many 32-bit numbers as the largest numbers of the rows and columns require; the sums of the rows and columns and the 64-bit result on the card.

The name follows those of Intel MKL for 8 and 16 bits. We looked for a library with such a function to take the arguments from and found none, so they are those of `dgemm`.

### Packed matrices

*Built* (`src/packed.cpp`): the functions of MKL that bring a matrix into an order of the library's own, and those that multiply it. MKL leaves this order open. Here the numbers of one row of op(A) lie side by side, then those of the next row, and those of the columns of op(B) in the same way. So a packed matrix is an ordinary one for `gemm`, and it does not depend on the other size of the product, which programs do not always know when they pack.

*Described*: a mark in front of the packed matrix by which the card finds what it already has in its memory, so that the matrix is sent only once; the slices or bytes of the matrix as the packed form.

Sources: the functions [`gemm_pack`](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/cblas-gemm-pack-integer.html) and [`gemm_compute`](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/cblas-gemm-compute-integer.html) of Intel MKL for the names, the arguments and what they mean.

### Eigenvalues and singular values

*Built* (`src/eigen.cpp`, `src/svd.cpp`, `src/bands.h`, `src/back.h`, `src/divide.h`, `src/divide_svd.h`). LAPACK makes a symmetric matrix tridiagonal in one step, and half of the work in it is products of the matrix with single vectors. These are slow on any computer, because each of them reads the whole matrix. So this library does it in two steps (1 and 2 in the table), as is known from other machines, and nearly all work becomes products of matrices:

| Step | What happens | Where |
|---|---|---|
| 1 | The full matrix A becomes a band B: A = Q1 B Q1^H | products on the card, narrow QR factorizations on the PC |
| 2 | The band becomes tridiagonal: B = Q2 T Q2^H | PC, one thread for each core, at most 8 |
| 3 | Divide and conquer: T = Z W Z^T | products on the card, the equations for the eigenvalues on the PC |
| 4 | Back: the eigenvectors are Q1 (Q2 Z) | products on the card; for complex matrices Q2 Z on the PC |

**Step 1.** Take the w columns below the band, factorize them on the PC as Q R with Q = I - V T V^H, and change the rest A of the matrix from both sides:

    X = A V T        Y = X - 1/2 V (T^H V^H X)        A = A - V Y^H - Y V^H

Of the products for X and Y only A V is large. The change of A is the other large one. The band has w = 64 below 2048 and w = 128 from there on. A real matrix larger than 1024 is sent once and then stays on the card, if there is room for it: for every w columns only V and Y are sent, and only A V and the next w columns come back. On the card A is a full matrix, so that each change is one product with [V Y] and [Y V]^H, for both halves at once. The rest that still changes is taken in few different sizes, rounded up, with zeros in front of V and Y: each size of a product needs its own program on the card, and making one takes longer than the few more numbers. The last 512 columns are done on the PC. Complex matrices, and real ones that do not stay on the card, go through the functions above, each product for itself.

**Step 2.** Each reflection makes zeros in one column and pushes numbers out of the band further down, where the next one takes them away, down to the end of the matrix. Several columns are on their way at the same time. A thread takes 256/w neighbouring ones in turns, and waits until those before them are far enough ahead. All reflections are kept.

**Step 3.** T is divided again and again, by taking a matrix of rank one away, until the parts have about 512 rows or fewer, and each of these is solved on the PC. Two solved halves are put together like this: numbers of z that are too small are set aside, and of two eigenvalues that are too close, a rotation sets one aside. For the others the new eigenvalues are the zeros of 1 + rho sum(z_i^2 / (d_i - x)), which LAPACK's `laed4` finds one by one, and the z that belongs exactly to the values found is computed from them, which makes the vectors orthogonal. Then the new vectors are the old ones times a matrix of weights, in two products, because each old vector is zero in one half. For these products the old vectors and the weights are sent. For real matrices of 1024 and more the result of the last ones stays on the card for step 4, if at least half of the old vectors were needed. If only the values are wanted, LAPACK's `sterf` (`bdsdc` for singular values) computes them from the diagonals, and step 4 falls away too.

**Step 4.** The reflections of step 2 are applied in blocks. On the PC, those of w/2 neighbouring columns at a time make a parallelogram, and thus one block I - V T V^H of 3w/2 - 1 rows. For the card, the PC multiplies the blocks of 512 columns out to orthogonal squares of up to 1024 rows and sends them. Each square shares 512 rows with the next one of its group, so they are multiplied one after another, the one for the first rows first, while the PC makes the next ones. The reflections of step 1 follow in blocks of 512.

**Singular values** go nearly the same way. Step 1 makes a band above the diagonal, with reflections from the left for the columns and from the right for the rows in turn, so there are two products with A and two changes of it for every w columns. Step 2 leaves the diagonal and the one above it. Step 3 divides this matrix at a row. Each half has one column more than rows, except the one at the end of the matrix, which is square. What comes out are the singular values of a matrix with one full row and a diagonal, found in the same way from the squares with `lasd4`. Here the parts have about 256 rows or fewer, and there are two sets of vectors. Step 4 is done for both. A matrix with more columns than rows is turned; one with more rows than columns first gets a QR factorization, and then R is taken. The sizes in this section are then those of the smaller side.

Matrices of up to 256, and for singular values also real ones smaller than 1024, go to LAPACK on the PC, which is faster for them. So does every matrix with infinite numbers or NaN, or whose largest number is outside of the range in which LAPACK works without scaling (for eigenvalues about 1e-15 to 1e15 in FP32 and 1e-146 to 1e146 in FP64; for singular values about 1e-12 to 1e12 and 1e-138 to 1e138). If the card fails in step 1, the PC starts again with the matrix, and if it fails later, with step 3.

*How exact*: matrices that stay on the card are multiplied with a fixed number of slices, 4 in FP32 and 10 in FP64, without a look at the sizes first. Their errors are small next to the largest numbers of a row and a column, not next to every single result. That is enough here: all changes are made with orthogonal matrices, and such errors stay small next to the norm of the matrix, which is all that LAPACK promises. But the errors of many changes add up. This was measured with three kinds of matrices of 1100 and 3000 rows: random ones, A A^T + n I, whose diagonal is large, and ones whose numbers get smaller from corner to corner, down to 2^-60. The numbers are the largest ones among 64 eigenvectors, spread evenly over all. The unit is the rounding error of the format:

| | \|A z - w z\| next to the largest w, card | PC | Z^T Z next to I, by columns, card | PC |
|---|---|---|---|---|
| FP32, 4 slices | 6 to 37 | 22 to 44 | 37 to 50 | 13 to 34 |
| FP64, 10 slices | 8 to 25 | 6 to 49 | 27 to 44 | 18 to 36 |
| FP64, 9 slices (*tried*) | 26 to 247 | 6 to 49 | 60 to 133 | 18 to 36 |

With 9 slices the matrices with a large diagonal came out 17 to 42 times less exact than on the PC, although each product alone is good enough. The tenth slice costs 3% of the time.

*Described*: more than one band on the way (first a wide one, then a narrow one); the next columns factorized while the card still changes the rest; other widths; step 2 on the processors of the card; bisection and inverse iteration for a few eigenvectors, with only these brought back; the same in FP32, and then better vectors with products in FP64; two matrices (A x = w B x) with the Cholesky factorization of B before and a triangle solve after.

Sources: C. Bischof, B. Lang, X. Sun, "A framework for symmetric band reduction", ACM Transactions on Mathematical Software 26 (2000). T. Auckenthaler and others, "Parallel solution of partial symmetric eigenvalue problems from electronic structure calculations", Parallel Computing 37 (2011). B. Grosser, B. Lang, "Efficient parallel reduction to bidiagonal form", Parallel Computing 25 (1999). B. Lang, "Parallel reduction of banded matrices to bidiagonal form", Parallel Computing 22 (1996). J. J. M. Cuppen, "A divide and conquer method for the symmetric tridiagonal eigenproblem", Numerische Mathematik 36 (1981). M. Gu, S. C. Eisenstat, two articles in SIAM Journal on Matrix Analysis and Applications 16 (1995): divide and conquer for the symmetric tridiagonal eigenproblem and for the bidiagonal SVD.

### Further steps

**Improving a result** (*described*). Solve A x = b with few slices, compute r = b - A x with many, solve for r with the same triangles, and add. The same for inverses (X = X (2 I - A X)), for eigenvalues, for orthogonal matrices (Q = Q (3 I - Q^T Q) / 2), and with GMRES or other iterations. The number of slices can grow from step to step.

**Further functions** (*described*). Eigenvalues and singular values in other ways: division of the spectrum with the polar decomposition, by QR or by products alone; Jacobi's rotations in blocks; random projections: Y = A G, Q from Y, then the small matrix Q^T A. Also: LDL^T, LQ, Hessenberg and Schur forms; matrix functions such as exp, log and square root by polynomials or by repeated squaring; Sylvester equations in halves; solving in blocks for band matrices; sparse matrices with dense blocks; many small matrices in one program; products of tensors, convolutions, polynomials and Fourier transforms written as matrix products; covariances, distances between points, and sums and scalar products as products with vectors of ones.

## 13 Card or PC

*Built* (`src/library.cpp`): for each product the time on both sides is estimated and the shorter one taken:

    card = start + bytes / (8.0e9 a second) + operations / speed of the card
    PC   = operations that the PC needs / speed of the PC

Operations of the PC can be fewer: it knows, for example, that a result is symmetric. The numbers were measured for FP32 and FP64. The user can choose the card or the PC with a variable (`TT_WINBLAS_CARD`).

*Built*: if the card has an error, the PC computes the product, and everything after that, and says so. The memory of the result is only touched when the product is finished on the card. If the card fails while a result comes back over its own input, that result is NaN, and this is said. A card without room gives the product back, and it is divided.

*Described*: speeds measured at the first start or while programs run; both sides working on parts of one product; several cards of different speed; a choice by energy; the matrix left on the card after a call, because the next one often uses it.

## 14 Programs that are not changed

*Built*: `tt_winblas.dll` has all functions of BLAS, CBLAS, LAPACK and LAPACKE under their usual names. Those that use the card are its own; all others lead to the library for the PC that lies beside it. Products of small matrices go there too. The functions that use the card are there a second time for programs whose whole numbers have 64 bits.

*Built* (`src/build.py`, `tt_winblas/_patch.py`): small DLLs with the names that R, conda, NumPy and SciPy look for. They have no code, only entries that lead to `tt_winblas.dll`. For NumPy and SciPy from pip, the functions that do not use the card lead to the OpenBLAS that came with them instead. In Python the DLLs are loaded just before NumPy or SciPy is imported, by an entry in the list of finders. Windows then takes the DLL that is already loaded, and no file of NumPy or SciPy is changed. When this is set up, the functions they import are compared with those that are there. In R the DLLs take the place of two files (see [Using it](usage.md)).

*Described*: the same with `LD_PRELOAD`, `libblastrampoline` or the alternatives of a Linux system; a library that takes the place of one from a manufacturer; entries that are changed in memory after loading.

## 15 In TT-NN and TT-Metalium

The method runs on TT-Metalium, and TT-NN can use it. How the parts of the card are used (*built*):

| Step | Where |
|---|---|
| Reading, sending, writing | the two data movement cores, one for each network. Semaphores say when all cores are ready, and when a block has arrived |
| Cutting, powers of two, adding up, rounding | the vector unit (SFPU), on 32-bit numbers in the destination registers. 32-bit values are unpacked straight to them: by way of the source registers they would lose bits |
| Products of slices | the matrix unit (FPU), LoFi, sums in FP32 |
| Sums over blocks of the inner size | the packer, which adds to FP32 numbers in SRAM |
| Slices, sums and results inside a program | circular buffers; between the programs tensors or buffers in DRAM |

- **An FP64 matrix in TT-NN** is a tensor with twice as many columns of 32 bits. The vector unit reads the even or the odd columns of 4 rows at a time: the even ones are the low words of 8 numbers, the odd ones the high words. So no word has to be moved. The 8 results go to the even or the odd columns again. This puts columns into another order (`tt_winblas/kernels/bits.h`): column 16g + 2j + p holds number 16g + 8p + j. For the left matrix, whose columns are the inner index, they are put back by a product with a permutation matrix. For the right one nothing has to be done: the columns of the result come out in the same order, and writing them as FP64 undoes it. Where FP64 is changed to FP32 or turned, exchanges between lanes put them back.
- **BFP8a in TT-NN**: it has no name there. The tensors are called BFLOAT8_B, which has the same size, and the kernels set the real format. The threshold below which the packer drops small numbers has to be set as well.
- **A product in TT-NN** is a program descriptor for `ttnn.generic_op` in Python, and one for a mesh workload in C++. The text of the kernels gets its constants in front, because lists with braces do not get through every command line.
- **`ttnn.precise`** in [TT-NN for Windows](https://github.com/SoakLab/tt-metal/blob/p150-windows/ttnn/ttnn/precise.py) takes tensors of FP32, BF16, BFP8 and BFP4, changes them to FP32 tiles in DRAM with zeros up to whole tiles, multiplies them with this library, and returns an FP32 tensor. FP64 matrices stay on the card as their bits.

*Described*: 

- The same inside `ttnn.matmul` and `ttnn.linear`: the number of slices as a setting next to the math fidelity, or as a data type of the result; in each of their ways to divide the work (one row or column of cores that sends to all, both directions, matrices that lie in the memory of the cores or of the DRAM banks), with a bias, with an activation after the sums, and for batches of matrices.
- Slices as a tensor type, or as one more dimension of a tensor, so that existing operations read, move, divide and store them; `ttnn` operations for each step: cut, multiply, add up, sizes.
- FP64 or a pair of FP32 numbers as a data type of TT-NN, with element by element operations in the vector unit by the same exact sums, and products by slices.
- The same method in other operations that add products: reductions, scalar products, convolutions, attention, outer products, statistics.
- The steps in traces that are recorded once and started again, in fused programs, in sub-devices next to other work, and on a mesh of cards, with rows, columns or pairs of slices on different cards and the sums added over Ethernet.
- The same kernels on Wormhole and on later chips, with the numbers of section 1 for each of them; in TT-LLK as functions; in TT-Lang, TT-MLIR or TT-Forge as a step that replaces an FP32 or FP64 product by these programs.

What was changed in TT-Metalium, TT-NN and TT-Train themselves is described in [What this fork changed](https://github.com/SoakLab/tt-metal/blob/p150-windows/windows/changes.md).

## 16 Other devices and other uses

*Described*, with the rule of section 3 for the numbers of each device:

- Graphics cards, processors with matrix units (AMX, SME) or vector instructions for short numbers, signal processors, FPGAs, chips with arrays of multipliers, multipliers in or next to memory, analog and optical multipliers, whose error is taken as K; devices in a data center, a PC, a telephone or a car.
- A multiplier made for this method: 6 x 6 bits or another size, P numbers with one exponent for all, sums wide enough that none is rounded, and a unit that cuts numbers while they are loaded.
- The pairs of slices of one product on different devices: most of them on the card, the last ones on a processor.
- A check of another product: the same with more slices for some rows, chosen at random.
- Results that are the same on every device: with sums without an error (section 3) and one rounding at the end, the order and the number of cores do not matter.
- Matrices whose slices are sent or stored one after the other, so that a first result is there early.
- Slices of a matrix that changes little: only slices that have changed are multiplied again.

| Device (L, R, P, K, sums) | Slices | Products for FP64 |
|---|---|---|
| 7, 5, 16, 11, FP32 (p150a) | 6 and 6 | 55 |
| 8, 8, 32, all, FP32 | 9 and 9 | 28 |
| 11, 11, 64, all, FP32 | 9 and 9 | 28 |
| 24, 24, 1, all, FP32 | 9 and 9 | 28 |
| 7, 7, 64, all, 32-bit whole numbers | 8 and 8 | 36 |
| 3, 3, 64, all, 32-bit whole numbers | 4 and 4 | 120 |
| 11, 11, 4, 14, FP32 | 7 and 8 | 40 |
| 11, 11, 1, 14, FP32 | 8 and 8 | 36 |

*Checked* for an inner size of 300, with results as exact as those of FP64. Slices of 9 bits take it in two parts, because their sums have room for 256 products. A longer inner size is taken in more parts, or the slices get narrower.

## 17 What is built

| Part | Built | Where |
|---|---|---|
| FP32 and FP64 products with slices | yes | `src/fp32.cpp`, `src/fp64.cpp`, `tt_winblas/kernels` |
| FP16 without slices, and with 3 slices | yes, in Python | `tt_winblas/_half.py`, `_half_exact.py` |
| Complex products | yes | `src/products.cpp` |
| Slices of zeros left out, for FP64 | yes, in Python | `tt_winblas/_double.py` |
| Number of slices from the product without signs | yes | `src/modes.h`, `tt_winblas/kernels/least.cpp` |
| Scaling inside the product | yes | `src/fp64.cpp` |
| Matrices larger than the memory of the card | yes | `src/products.cpp`, `tt_winblas/_split.py` |
| BLAS of level 3, LU, Cholesky, QR, solving, inverses, least squares | yes | `src/blas.cpp`, `src/lapack.cpp` |
| Products of 8-bit, 16-bit and 32-bit whole numbers | yes | `src/integers.cpp`, `src/long_integers.cpp`, `src/bytes.cpp` |
| Packed matrices under the names of MKL | yes, in the memory of the PC | `src/packed.cpp` |
| Eigenvalues of symmetric and Hermitian matrices, singular values | yes; real matrices larger than 1024 stay on the card | `src/eigen.cpp`, `src/svd.cpp` |
| Eigenvalues of other matrices | by the PC | |
| Several cards | no | |

## Sources

What this builds on: T. J. Dekker (1971) for the exact sum of two numbers in order; D. E. Knuth for the one without order; K. Ozaki, T. Ogita, S. Oishi and S. M. Rump (2012) for the product as a sum of products without an error; G. Ballard, A. R. Benson, A. Druinsky, B. Lipshitz and O. Schwartz (2016) for the scaling inside a product. The full titles are in [How it works](method.md#references) and in the sources.
