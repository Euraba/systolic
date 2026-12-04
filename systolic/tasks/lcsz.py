"""lcs.py with one given zero token (type Z) at column 0 of every counter row, so that every input of the rule sits on an
occupied window slot (the padding a one-layer model needs): the first predicted counter cell of a row reads its left digit from
Z instead of from an empty slot, which a one-layer model cannot tell apart from a key it attends to by mistake. Used for
the one-layer certificate (certify_ar.py). Everything else is lcs.py."""

import random
from systolic.tasks import lcs
from systolic.tasks.lcs import NULL, lcs_ref

TYPES = {"B": 0, "A": 1, "X": 2, "K": 3, "Z": 4}
FIELDS = {"B": (2,), "A": (1,), "X": (1, 2, 3, 4), "K": (3, 4), "Z": (3, 4)}
PROMPT = "BAZ"


def make(a, b):
    T, s = lcs.make(a, b)
    return [("Z",) + t[1:] if t[0] == "K" and t[6] == 0 else t for t in T], s


def instance(rng, lo, hi):
    return instance_fixed(rng, rng.randint(lo, hi), rng.randint(lo, hi))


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
        T, s = make(a, b)
        assert s == lcs_ref(a, b)
        assert (
            all(t[1:5] == (NULL, NULL, 0, 0) for t in T if t[0] == "Z")
            and sum(t[0] == "Z" for t in T) == m.bit_length()
        )
        assert all(t[0] != "K" or t[6] > 0 for t in T)
    print("all checks pass;", len(instance_fixed(rng, 16, 16)), "tokens at 16 x 16")
