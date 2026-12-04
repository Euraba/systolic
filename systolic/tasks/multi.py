"""All five tasks in one model with one generic window: |drow| <= 2, |dcol| <= 2, the union of the tasks' windows.
Token types are prefixed with the task; each training batch holds one task (in turn, BS instances each, at the task's
own training range), so short and long scratchpads are not padded together. EVAL_TASK picks the test task.
Usage: TASK=multi BS=32 STEPS=30000 python -m systolic.train joint;  TASK=multi EVAL_TASK=div python -m systolic.evalgrid runs/joint.pt 512"""

import os
from systolic.tasks import data, add, sortt, lcs, div

TASKS = {
    "mul": (data, 10),
    "add": (add, 10),
    "sort": (sortt, 16),
    "lcs": (lcs, 16),
    "div": (div, 16),
}
NULL, WINDOW, BS = 10, (2, 2), int(os.environ.get("BS", 128))
TYPES, FIELDS, PROMPT = {}, {}, []
for k, (m, _) in TASKS.items():
    for t in m.TYPES:
        TYPES[k + t] = len(TYPES)
        FIELDS[k + t] = m.FIELDS[t]
        if t in m.PROMPT:
            PROMPT.append(k + t)
calls = 0


def tag(k, T):
    return [(k + t[0], *t[1:]) for t in T]


def instance(rng, lo, hi):  # hi is ignored: each task keeps its own training range
    global calls
    k = list(TASKS)[calls // BS % len(TASKS)]
    calls += 1
    return tag(k, TASKS[k][0].instance(rng, lo, TASKS[k][1]))


def instance_fixed(rng, n, m):
    k = os.environ.get("EVAL_TASK", "mul")
    return tag(k, TASKS[k][0].instance_fixed(rng, n, m))


if __name__ == "__main__":
    import random

    rng = random.Random(0)
    assert len(TYPES) == sum(len(m.TYPES) for m, _ in TASKS.values()) and all(
        m.NULL == NULL for m, _ in TASKS.values()
    )
    for k, (
        m,
        _,
    ) in TASKS.items():  # every task's own window fits inside the generic one
        assert all(a <= b for a, b in zip(getattr(m, "WINDOW", (1, 2)), WINDOW)), k
    for b in range(2 * len(TASKS)):
        tasks = {t[0][:-1] for _ in range(BS) for t in instance(rng, 1, 10)}
        assert tasks == {list(TASKS)[b % len(TASKS)]}, tasks
    print("ok:", len(TYPES), "types,", PROMPT)
