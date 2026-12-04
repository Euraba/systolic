"""Systolic scratchpad for adding k numbers of up to N digits each (generalization in operand length AND count).

Row 2r adds operand r (given on row 2r-1) to a carry-save accumulator (S, C): t_i = S_i + C_i + x_i <= 19,
S_i <- t_i mod 10, C_i <- t_{i-1} div 10. A final row resolves the carries. Every token depends on tokens at fixed
offsets (rows -1/-2, columns 0/-1); the window is |drow| <= 2, |dcol| <= 1.

Token = (type, f1, f2, f3, f4, row, col), digits least significant first, width W = N + digits(k):
  Z  (0, i)        prompt: initial accumulator, f3 = f4 = 0
  O  (2r-1, i)     prompt: digit i of operand r (0 beyond its length), f1
  X  (2r, i)       accumulator after operand r: f3 = S_i, f4 = C_i
  F  (2k+1, i)     final row: f3 = digit of the sum, f4 = carry out"""

import random

TYPES = {"Z": 0, "O": 1, "X": 2, "F": 3}
NULL = 10
FIELDS = {"Z": (3, 4), "O": (1,), "X": (3, 4), "F": (3, 4)}
PROMPT = "ZO"
WINDOW = (2, 1)  # |drow|, |dcol|


def make(xs, N):
    k = len(xs)
    W = N + len(str(k))
    T = [("Z", NULL, NULL, 0, 0, 0, i) for i in range(W)]
    D = [[(x // 10**i) % 10 for i in range(W)] for x in xs]
    for r in range(1, k + 1):
        T += [("O", D[r - 1][i], NULL, NULL, NULL, 2 * r - 1, i) for i in range(W)]
    S, C = [0] * W, [0] * W
    for r in range(1, k + 1):
        t = [S[i] + C[i] + D[r - 1][i] for i in range(W)]
        S, C = [v % 10 for v in t], [0] + [v // 10 for v in t[:-1]]
        assert t[-1] < 10
        T += [("X", NULL, NULL, S[i], C[i], 2 * r, i) for i in range(W)]
    carry, out = 0, []
    for i in range(W):
        v = S[i] + C[i] + carry
        carry = v // 10
        out.append(v % 10)
        T.append(("F", NULL, NULL, v % 10, carry, 2 * k + 1, i))
    assert carry == 0
    return T, sum(d * 10**i for i, d in enumerate(out))


def operands(rng, N, k):
    return [rng.randint(0, 10 ** rng.randint(1, N) - 1) for _ in range(k)]


def instance(rng, lo, hi):  # N digits in [lo, hi], k operands in [2, hi]
    N, k = rng.randint(lo, hi), rng.randint(2, hi)
    return make(operands(rng, N, k), N)[0]


def instance_fixed(
    rng, n, m
):  # operands of up to n digits (the longest has exactly n), m operands
    xs = operands(rng, n, m)
    xs[rng.randrange(m)] = rng.randint(10 ** (n - 1), 10**n - 1)
    return make(xs, n)[0]


if __name__ == "__main__":
    rng = random.Random(0)
    for _ in range(2000):
        N, k = rng.randint(1, 40), rng.randint(2, 40)
        xs = operands(rng, N, k)
        T, s = make(xs, N)
        assert s == sum(xs) and len({t[5:7] for t in T}) == len(T)
    print(
        "all checks pass;",
        len(instance_fixed(rng, 100, 100)),
        "tokens for 100 operands of 100 digits",
    )
