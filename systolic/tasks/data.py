"""Systolic scratchpad for multi-digit multiplication a*b (digits least significant first).

Shift-and-add with a carry-save accumulator: row j adds a*b_j to the accumulator (S, C digit vectors, value
sum (S_i + C_i) 10^i), emits its lowest digit and shifts it right. Per column, t_i = S_i + C_i + low(a_i b_j) +
high(a_{i-1} b_j) <= 29, and the new state is S_i <- t_{i+1} mod 10, C_i <- t_i div 10. A final row resolves the
carries. Every token is a function of tokens at fixed 2D offsets from it, whatever the operand lengths.

Token = (type, f1, f2, f3, f4) with a 2D position (row, col):
  A   (0, i)      prompt digit a_i: f1 = a_i                       (row 0 = initial accumulator, S = C = 0)
  B   (j, -2)     prompt digit b_{j-1}: f2 = b_{j-1}               j = 1..m
  R   (j, -1)     row start: f2 = b_{j-1}, f3 = product digit p_{j-1}
  X   (j, i)      cell: f1 = a_i, f2 = b_{j-1}, f3 = S_i, f4 = C_i  i = 0..n (a_n = 0)
  F   (m+1, i)    final row: f3 = digit, f4 = carry out             i = 0..n
Answer = p_0..p_{m-1} followed by the final row's digits."""

import random

TYPES = {"A": 0, "B": 1, "R": 2, "X": 3, "F": 4}
NULL = 10  # unused field
FIELDS = {
    "A": (1,),
    "B": (2,),
    "R": (2, 3),
    "X": (1, 2, 3, 4),
    "F": (3, 4),
}  # fields predicted per type
PROMPT = "AB"  # given, not predicted


def digits(x, n):
    return [(x // 10**i) % 10 for i in range(n)]


def make(a, b, n, m):
    """-> list of (type, f1, f2, f3, f4, row, col) and the product digits, for n-digit a and m-digit b."""
    A, Bd = digits(a, n) + [0], digits(b, m)
    T = [("A", A[i], NULL, NULL, NULL, 0, i) for i in range(n)]
    T += [("B", NULL, Bd[j - 1], NULL, NULL, j, -2) for j in range(1, m + 1)]
    S, C = [0] * (n + 1), [0] * (n + 1)
    out = []
    for j in range(1, m + 1):
        bj = Bd[j - 1]
        pr = [A[i] * bj for i in range(n + 1)]
        t = [
            S[i] + C[i] + pr[i] % 10 + (pr[i - 1] // 10 if i else 0)
            for i in range(n + 1)
        ] + [0]
        p = t[0] % 10
        S = [t[i + 1] % 10 for i in range(n + 1)]
        C = [t[i] // 10 for i in range(n + 1)]
        out.append(p)
        T.append(("R", NULL, bj, p, NULL, j, -1))
        T += [("X", A[i], bj, S[i], C[i], j, i) for i in range(n + 1)]
    carry, fin = 0, []
    for i in range(n + 1):
        v = S[i] + C[i] + carry
        carry = v // 10
        fin.append(v % 10)
        T.append(("F", NULL, NULL, v % 10, carry, m + 1, i))
    assert carry == 0
    return T, out + fin


def sample(rng, lo, hi):
    n, m = rng.randint(lo, hi), rng.randint(lo, hi)
    a = rng.randint(10 ** (n - 1) if n > 1 else 0, 10**n - 1)
    b = rng.randint(10 ** (m - 1) if m > 1 else 0, 10**m - 1)
    return a, b, n, m


if (
    __name__ == "__main__"
):  # the layout computes a*b exactly, and every value fits its field
    rng = random.Random(0)
    for _ in range(3000):
        a, b, n, m = sample(rng, 1, 30)
        T, ans = make(a, b, n, m)
        assert sum(d * 10**k for k, d in enumerate(ans)) == a * b, (a, b)
        assert all(0 <= f <= 10 for t in T for f in t[1:5]) and all(
            t[4] <= 2 for t in T if t[0] == "X"
        )
    T, _ = make(12, 34, 2, 2)
    print(
        len(T),
        "tokens for 2x2;",
        len(make(10**99, 10**99, 100, 100)[0]),
        "for 100x100; all checks pass",
    )


def instance(
    rng, lo, hi
):  # task interface (train.py / evalgrid.py): random sizes in [lo, hi]
    return make(*sample(rng, lo, hi))[0]


def instance_fixed(rng, n, m):  # n-digit times m-digit
    a, b = rng.randint(10 ** (n - 1), 10**n - 1), rng.randint(10 ** (m - 1), 10**m - 1)
    return make(a, b, n, m)[0]
