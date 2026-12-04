"""Systolic scratchpad for the length of the longest common subsequence of two binary strings a (n) and b (m).

The DP table L(i, j) is written as differences dh(i,j) = L(i,j) - L(i,j-1) and dv(i,j) = L(i,j) - L(i-1,j), both in
{0, 1}: with x = dv(i,j-1), y = dh(i-1,j), z = max(x, y, [a_i == b_j]), dh = z - x, dv = z - y. LCS = sum_j dh(n, j),
which K binary-counter rows below the table accumulate left to right (bit k of the running sum, carries from the row
above). Binary, so that every counter row follows the same rule over values seen in training (a decimal counter trained
on LCS <= 16 never sees a tens digit above 1; lcs_dec.py). Every token is a function of its left neighbour and the token above.

Token = (type, f1, f2, f3, f4, row, col):
  B  (0, j)        prompt: f2 = b_j (dh = 0 on row 0)                  j = 1..m
  A  (i, 0)        prompt: f1 = a_i (dv = 0 on column 0)               i = 1..n
  X  (i, j)        f1 = a_i, f2 = b_j, f3 = dh, f4 = dv
  K  (n+1+k, j)    counter, j = 0..m: f3 = bit k of sum_{j'<=j} dh(n, j'), f4 = carry into bit k+1
LCS length = the counter's last column, bit k on row n+1+k."""

import random

TYPES = {"B": 0, "A": 1, "X": 2, "K": 3}
NULL = 10
FIELDS = {"B": (2,), "A": (1,), "X": (1, 2, 3, 4), "K": (3, 4)}
PROMPT = "BA"


def make(a, b):
    n, m = len(a), len(b)
    T = [("B", NULL, b[j - 1], NULL, NULL, 0, j) for j in range(1, m + 1)]
    T += [("A", a[i - 1], NULL, NULL, NULL, i, 0) for i in range(1, n + 1)]
    dh_prev = [0] * (m + 1)
    for i in range(1, n + 1):
        dv_left, dh_row = 0, [0] * (m + 1)
        for j in range(1, m + 1):
            x, y = dv_left, dh_prev[j]
            z = max(x, y, int(a[i - 1] == b[j - 1]))
            dh_row[j], dv_left = z - x, z - y
            T.append(("X", a[i - 1], b[j - 1], z - x, z - y, i, j))
        dh_prev = dh_row
    K = m.bit_length()
    inc = dh_prev[:]  # increments into digit 0: dh(n, j); column 0 adds nothing
    for k in range(K):
        d, carry_row = 0, [0] * (m + 1)
        for j in range(m + 1):
            v = d + inc[j]
            d, carry_row[j] = v % 2, v // 2
            T.append(("K", NULL, NULL, d, v // 2, n + 1 + k, j))
        inc = carry_row
    lcs = sum(t[3] << (t[5] - n - 1) for t in T if t[0] == "K" and t[6] == m)
    return T, lcs


def lcs_ref(a, b):
    L = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            L[i][j] = max(
                L[i - 1][j], L[i][j - 1], L[i - 1][j - 1] + (a[i - 1] == b[j - 1])
            )
    return L[-1][-1]


def instance(rng, lo, hi):
    n, m = rng.randint(lo, hi), rng.randint(lo, hi)
    return instance_fixed(rng, n, m)


def instance_fixed(rng, n, m):
    return make(
        [rng.randint(0, 1) for _ in range(n)], [rng.randint(0, 1) for _ in range(m)]
    )[0]


if __name__ == "__main__":
    rng = random.Random(0)
    for _ in range(2000):
        n, m = rng.randint(1, 40), rng.randint(1, 40)
        a, b = (
            [rng.randint(0, 1) for _ in range(n)],
            [rng.randint(0, 1) for _ in range(m)],
        )
        T, lcs = make(a, b)
        assert lcs == lcs_ref(a, b), (a, b)
        assert len({t[5:7] for t in T}) == len(T)
    carries = sum(
        any(t[0] == "K" and t[4] for t in instance(rng, 1, 16)) for _ in range(1000)
    )
    print(
        "all checks pass;",
        carries / 10,
        "% of training instances (<= 16) exercise a counter carry;",
        len(instance_fixed(rng, 100, 100)),
        "tokens at 100 x 100",
    )
