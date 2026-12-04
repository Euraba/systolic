"""Multiplication with both operands in one prompt row (no pre-routing): the layout of data.py, but the digits of b are
given once, in row 0 to the left of a, and the model moves them into place itself. Row 0 holds b_k at column -3-k
(b written most significant first, then a least significant first); row j >= 1 starts with a shrinking copy of the
digits of b not used yet, b_{j-1+k} at column -2-k (k = m-j .. 0), each copied from (-1, -1), so b_{j-1} arrives at
column -2 where data.py's prompt put it. Then R and X cells as in data.py, and the final row. Extra tokens: m(m+1)/2.

Token = (type, f1, f2, f3, f4, row, col):
  A (0, i)       prompt digit a_i: f1          Q (0, -3-k)  prompt digit b_k: f2
  B (j, -2-k)    copy of b_{j-1+k}: f2         R, X, F      as in data.py"""

import random
from systolic.tasks import data
from systolic.tasks.data import digits, sample

TYPES = {"A": 0, "Q": 1, "B": 2, "R": 3, "X": 4, "F": 5}
NULL = data.NULL
FIELDS = {"A": (1,), "Q": (2,), "B": (2,), "R": (2, 3), "X": (1, 2, 3, 4), "F": (3, 4)}
PROMPT = "AQ"


def make(a, b, n, m):
    T0, ans = data.make(a, b, n, m)
    Bd = digits(b, m)
    T = [("Q", NULL, Bd[k], NULL, NULL, 0, -3 - k) for k in reversed(range(m))] + [
        t for t in T0 if t[0] == "A"
    ]
    for j in range(1, m + 2):
        T += [
            ("B", NULL, Bd[j - 1 + k], NULL, NULL, j, -2 - k)
            for k in reversed(range(m - j + 1))
        ]
        T += [t for t in T0 if t[0] in "RXF" and t[5] == j]
    return T, ans


def instance(rng, lo, hi):
    return make(*sample(rng, lo, hi))[0]


def instance_fixed(rng, n, m):
    a, b = rng.randint(10 ** (n - 1), 10**n - 1), rng.randint(10 ** (m - 1), 10**m - 1)
    return make(a, b, n, m)[0]


if (
    __name__ == "__main__"
):  # same answer and cells as data.py; every B cell is a copy at (-1, -1); raster order
    rng = random.Random(0)
    for _ in range(2000):
        a, b, n, m = sample(rng, 1, 30)
        T, ans = make(a, b, n, m)
        assert sum(d * 10**k for k, d in enumerate(ans)) == a * b
        cell = {(t[5], t[6]): t for t in T}
        assert (
            len(cell)
            == len(T)
            == len(data.make(a, b, n, m)[0]) - m + len([t for t in T if t[0] in "QB"])
        )
        for t in T:
            if t[0] == "B":
                assert cell[(t[5] - 1, t[6] - 1)][2] == t[2]
            if t[0] == "R":
                assert cell[(t[5], -2)][2] == t[2]
        assert all(
            p[5:] < q[5:]
            for p, q in zip(T, T[1:])
            if p[0] not in "Q" and q[0] not in "QA"
        )  # rows in raster order
    print(len(make(10**99, 10**99, 100, 100)[0]), "tokens for 100x100; all checks pass")
