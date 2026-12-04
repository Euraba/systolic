"""Systolic scratchpad for sorting n digits with odd-even transposition sort (n phases).

Phase t compares pairs (i, i+1) with i + t even: the left element takes the minimum, the right the maximum; an element
without a partner (at either edge) keeps its value. A cell carries its side in the current phase (0: left of a pair,
1: right of a pair, 2: unpaired), so the rule needs no absolute position: a cell's side follows from its left neighbour's
side (a right or unpaired cell is followed by a left one, a left cell by a right one), the first cell's side from the
cell above it, and a left cell is unpaired when nothing lies to its right (the end of its row).

Token = (type, f1, f2, f3, f4, row, col):
  P  (0, i)    prompt: f1 = digit i of the input, f3 = side in phase 0 (left: i even)
  S  (t, i)    phase t = 1..n: f1 = value, f3 = side in phase t
Sorted output = row n."""

import random

TYPES = {"P": 0, "S": 1}
NULL = 10
FIELDS = {"P": (1, 3), "S": (1, 3)}
PROMPT = "P"
WINDOW = (1, 1)


def sides(t, n):  # side of each column in phase t: pairs (i, i+1) with i + t even
    s = []
    for i in range(n):
        if (i + t) % 2 == 0:
            s.append(0 if i + 1 < n else 2)
        else:
            s.append(1 if i >= 1 else 2)
    return s


def make(xs):
    n = len(xs)
    T = [("P", xs[i], NULL, sides(0, n)[i], NULL, 0, i) for i in range(n)]
    v = xs[:]
    for t in range(1, n + 1):
        sd = sides(t, n)
        new = v[:]
        for i in range(n):
            if sd[i] == 0:
                new[i] = min(v[i], v[i + 1])
            elif sd[i] == 1:
                new[i] = max(v[i - 1], v[i])
        v = new
        T += [("S", v[i], NULL, sd[i], NULL, t, i) for i in range(n)]
    return T, v


def instance(rng, lo, hi):
    return instance_fixed(rng, rng.randint(max(2, lo), hi), 0)


def instance_fixed(rng, n, m):
    return make([rng.randint(0, 9) for _ in range(n)])[0]


if __name__ == "__main__":
    rng = random.Random(0)
    for _ in range(2000):
        xs = [rng.randint(0, 9) for _ in range(rng.randint(2, 60))]
        T, v = make(xs)
        assert v == sorted(xs) and len({t[5:7] for t in T}) == len(T)
    print("all checks pass;", len(instance_fixed(rng, 500, 0)), "tokens for n = 500")
