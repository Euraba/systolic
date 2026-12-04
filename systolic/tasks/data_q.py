"""Multiplication (data.py) with a skewed training distribution, for the exposure test: the length of a is QN with
probability Q, else uniform on 1..QN-1; b's length is uniform on 1..TRAIN_MAX. Test instances as in data.py.
Usage: TASK=data_q Q=0.8 QN=4 TRAIN_MAX=4 LOCAL=1 STEPS=8000 python -m systolic.train q4_08"""

import os
from systolic.tasks.data import TYPES, FIELDS, NULL, PROMPT, make, instance_fixed

Q, QN = float(os.environ.get("Q", 0.8)), int(os.environ.get("QN", 4))


def instance(rng, lo, hi):
    n = QN if rng.random() < Q else rng.randint(lo, QN - 1)
    m = rng.randint(lo, hi)
    return make(
        rng.randint(10 ** (n - 1) if n > 1 else 0, 10**n - 1),
        rng.randint(10 ** (m - 1) if m > 1 else 0, 10**m - 1),
        n,
        m,
    )[0]
