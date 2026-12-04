"""Binary to decimal conversion, laid out by the generic space-time rule of a linear systolic array: row 0 is the array's
initial state, row t its state after step t, each cell computed from cells (t-1, i-1..i+1) and (t, i-1).
The array (N cells for an N-bit input, most significant bit first) holds a conveyor of the bits not yet consumed,
shifting left one cell per step, and the decimal value so far, least significant digit first. Step t doubles the value
and adds b_{t-1}: the row-start cell takes that bit from the conveyor's head as the carry into cell 0, and cell i holds
d = (2 d_above + carry_in) mod 10 and carries (2 d_above + carry_in) div 10 <= 1 to the right. After N steps row N holds
the decimal digits (N cells suffice: 2^N < 10^N).

Token = (type, f1, f2, f3, f4, row, col):
  P (0, i)    prompt: f1 = b_i, f2 = 0 (initial digit)
  R (t, -1)   row start: f3 = b_{t-1}
  X (t, i)    f1 = b_{t+i} (NULL past the end), f2 = decimal digit, f3 = carry out,  i = 0..N-1"""

import random

TYPES = {"P": 0, "R": 1, "X": 2}
NULL = 10
FIELDS = {"P": (1, 2), "R": (3,), "X": (1, 2, 3)}
PROMPT = "P"
WINDOW = (1, 1)


def make(bits):
    N = len(bits)
    T, d = [("P", bits[i], 0, NULL, NULL, 0, i) for i in range(N)], [0] * N
    for t in range(1, N + 1):
        c = bits[t - 1]
        T.append(("R", NULL, NULL, c, NULL, t, -1))
        for i in range(N):
            v = 2 * d[i] + c
            d[i], c = v % 10, v // 10
            T.append(("X", bits[t + i] if t + i < N else NULL, d[i], c, NULL, t, i))
        assert c == 0
    return T, d


def instance_fixed(rng, n, m):  # n-bit number with a leading one
    return make([1] + [rng.randint(0, 1) for _ in range(n - 1)])[0]


def instance(rng, lo, hi):
    return instance_fixed(rng, rng.randint(lo, hi), 0)


if (
    __name__ == "__main__"
):  # converts; every dependency within one row and one column; raster order
    rng = random.Random(0)
    for _ in range(2000):
        bits = [1] + [rng.randint(0, 1) for _ in range(rng.randint(0, 70))]
        T, d = make(bits)
        assert sum(x * 10**k for k, x in enumerate(d)) == int(
            "".join(map(str, bits)), 2
        )
        cell = {t[5:7]: t for t in T}
        for t in T:
            r, c = t[5:7]
            if t[0] == "R":
                assert cell[(r - 1, 0)][1] == t[3]
            if t[0] == "X":
                up, left, ur = (
                    cell[(r - 1, c)],
                    cell[(r, c - 1)],
                    cell.get((r - 1, c + 1)),
                )
                assert (
                    t[1] == (ur[1] if ur else NULL)
                    and (t[2], t[3]) == divmod(2 * up[2] + left[3], 10)[::-1]
                )
        assert all(p[5:] < q[5:] for p, q in zip(T, T[1:]))
    print(len(instance_fixed(rng, 1000, 0)), "tokens for 1000 bits; all checks pass")
