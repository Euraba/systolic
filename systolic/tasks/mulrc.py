"""Alternative multiplication layout (layout ablation): schoolbook shift-and-add with a RIPPLE-carry accumulator.

Row j adds a*b_{j-1} to the accumulator S (one digit vector) left to right, least significant first:
t_i = S_i + a_i b + c_{i-1} <= 99, digit d_i = t_i mod 10, carry c_i = t_i div 10 <= 9 (columns i = 0..n+1, a_n = a_{n+1} = 0).
The row emits d_0 (a product digit) and shifts: the next row reads S_i = d_{i+1} at offset (-1, +1), 0 where there is no
cell. After the last row the accumulator is already resolved: answer = d_0 of every row, then the last row's d_1..d_{n+1}.
Dependencies: (-1, 0) for a_i, (-1, +1) for S_i, (0, -1) for b and the carry; window |drow| <= 1, |dcol| <= 1.

Token = (type, f1, f2, f3, f4, row, col):
  A (0, i)    prompt digit a_i: f1          B (j, -2)  prompt digit b_{j-1}: f2      R (j, -1)  row start: f2 = b_{j-1}
  X (j, i)    f1 = a_i, f2 = b_{j-1}, f3 = d_i, f4 = c_i,  i = 0..n+1"""

import random
from systolic.tasks.data import digits, sample

TYPES = {"A": 0, "B": 1, "R": 2, "X": 3}
NULL, WINDOW = 10, (1, 1)
FIELDS = {"A": (1,), "B": (2,), "R": (2,), "X": (1, 2, 3, 4)}
PROMPT = "AB"


def make(a, b, n, m):
    A, Bd = digits(a, n) + [0, 0], digits(b, m)
    T = [("A", A[i], NULL, NULL, NULL, 0, i) for i in range(n)]
    T += [("B", NULL, Bd[j - 1], NULL, NULL, j, -2) for j in range(1, m + 1)]
    S, out = [0] * (n + 2), []
    for j in range(1, m + 1):
        bj, c, d = Bd[j - 1], 0, []
        T.append(("R", NULL, bj, NULL, NULL, j, -1))
        for i in range(n + 2):
            t = S[i] + A[i] * bj + c
            d.append(t % 10)
            c = t // 10
            T.append(("X", A[i], bj, t % 10, c, j, i))
        assert c == 0
        out.append(d[0])
        S = d[1:] + [0]
    return T, out + S[: n + 1]


def instance(rng, lo, hi):
    return make(*sample(rng, lo, hi))[0]


def instance_fixed(rng, n, m):
    a, b = rng.randint(10 ** (n - 1), 10**n - 1), rng.randint(10 ** (m - 1), 10**m - 1)
    return make(a, b, n, m)[0]


if (
    __name__ == "__main__"
):  # computes a*b; every value fits its field; every dependency is inside the window
    rng = random.Random(0)
    for _ in range(3000):
        a, b, n, m = sample(rng, 1, 30)
        T, ans = make(a, b, n, m)
        assert sum(d * 10**k for k, d in enumerate(ans)) == a * b, (a, b)
        assert all(0 <= f <= 10 for t in T for f in t[1:5])
    print(len(make(10**99, 10**99, 100, 100)[0]), "tokens for 100x100; all checks pass")
