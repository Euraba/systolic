"""Systolic scratchpad for binary long division x // y, x % y (restoring division), both operands long.

Step s (dividend bit x_{N-s}, most significant first) takes R <- 2R + x, T = 2R + x - y, and keeps T if T >= 0 (q_s = 1)
else 2R + x (q_s = 0). Pass A (row 2s-1, columns 0..M, left to right) subtracts with a borrow chain; the last borrow is
the decision, which pass B (row 2s, columns M..0, right to left) carries back while selecting each bit. Every token is a
function of tokens at fixed 2D offsets: the cell above, the previous cell in its row, the up-left cell.

Token = (type, f1, f2, f3, f4, row, col):
  Y  (0, c)       prompt: f1 = y_c (y_M = 0), f3 = R_c = 0        c = 0..M
  X  (2s-1, -1)   prompt: f2 = dividend bit x_{N-s}               s = 1..N
  A  (2s-1, c)    f1 = y_c, f2 = shifted bit (x or R_{c-1}), f3 = difference bit, f4 = borrow out
  B  (2s, c)      f1 = y_c, f2 = q_s, f3 = new R_c                 (written c = M..0)
Quotient = q_1..q_N (most significant first), remainder = the last B row."""

import random

TYPES = {"Y": 0, "X": 1, "A": 2, "B": 3}
NULL = 10
FIELDS = {"Y": (1, 3), "X": (2,), "A": (1, 2, 3, 4), "B": (1, 2, 3)}
PROMPT = "YX"


def make(x, y, N, M):
    X = [(x >> (N - s)) & 1 for s in range(1, N + 1)]  # most significant first
    Y = [(y >> c) & 1 for c in range(M)] + [0]
    T = [("Y", Y[c], NULL, 0, NULL, 0, c) for c in range(M + 1)]
    T += [("X", NULL, X[s - 1], NULL, NULL, 2 * s - 1, -1) for s in range(1, N + 1)]
    R, q_bits = [0] * (M + 1), []
    for s in range(1, N + 1):
        sh = [X[s - 1]] + R[:M]  # 2R + x, bit by bit
        borrow, diff = 0, []
        for c in range(M + 1):
            v = sh[c] - Y[c] - borrow
            borrow = int(v < 0)
            diff.append(v % 2)
            T.append(("A", Y[c], sh[c], v % 2, borrow, 2 * s - 1, c))
        q = 1 - borrow
        R = diff if q else sh
        assert R[M] == 0
        for c in range(M, -1, -1):
            T.append(("B", Y[c], q, R[c], NULL, 2 * s, c))
        q_bits.append(q)
    return T, q_bits, R


def sample(rng, lo, hi):
    N, M = rng.randint(lo, hi), rng.randint(lo, hi)
    return (
        rng.randint(1 << (N - 1), (1 << N) - 1),
        rng.randint(1 << (M - 1), (1 << M) - 1),
        N,
        M,
    )


def instance(rng, lo, hi):
    return make(*sample(rng, lo, hi))[0]


def instance_fixed(rng, n, m):  # n-bit dividend, m-bit divisor
    return make(
        rng.randint(1 << (n - 1), (1 << n) - 1),
        rng.randint(1 << (m - 1), (1 << m) - 1),
        n,
        m,
    )[0]


if __name__ == "__main__":
    rng = random.Random(0)
    for _ in range(3000):
        x, y, N, M = sample(rng, 1, 40)
        T, q, R = make(x, y, N, M)
        assert (
            int("".join(map(str, q)), 2) == x // y
            and sum(b << c for c, b in enumerate(R)) == x % y
        ), (x, y)
        assert len({t[5:7] for t in T}) == len(T)  # one token per (row, col)
    print(
        len(make(1000, 7, 10, 3)[0]),
        "tokens for 10-bit / 3-bit;",
        len(make(1 << 99, 3 << 98, 100, 100)[0]),
        "for 100 / 100 bits; all checks pass",
    )
