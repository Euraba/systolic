"""Joint coverage of multiplication's update inputs: for each X token (row >= 2), the eight values its update reads
(a_{i-1}, a_i, a_{i+1}, b, S_i, C_i, S_{i+1}, C_{i+1}); share of test tokens whose combination the training draws (as many
instances as training: NI = steps * batch) never produce. Usage: TRAIN_MAX=4 [NI=1024000] python -m systolic.analysis.deps"""

import sys, os, random, importlib

task = importlib.import_module("systolic.tasks." + os.environ.get("TASK", "data"))


def tuples(T):
    g = {(t[5], t[6]): t for t in T}
    for t in T:
        if t[0] != "X" or t[5] < 2:
            continue
        j, i = t[5], t[6]
        up = lambda c: g.get((j - 1, c))
        u0, u1, um = up(i), up(i + 1), up(i - 1)
        yield (
            um[1] if um and um[0] == "X" else 10,
            u0[1],
            u1[1] if u1 else 10,
            t[2],
            u0[3],
            u0[4],
            u1[3] if u1 else 10,
            u1[4] if u1 else 10,
        )


TM, NI = int(os.environ["TRAIN_MAX"]), int(os.environ.get("NI", 8000 * 128))
rng = random.Random(0)
seen = set()
cnt = 0
for _ in range(NI):
    for x in tuples(task.instance(rng, 1, TM)):
        seen.add(hash(x))
        cnt += 1
for L in (100, 500):
    tot = bad = 0
    for _ in range(2 if L == 100 else 1):
        for x in tuples(task.instance_fixed(rng, L, L)):
            tot += 1
            bad += hash(x) not in seen
    print(
        f"{os.environ.get('TAG', 't%d' % TM)} NI={NI} train_tokens={cnt} distinct={len(seen)} L={L} unseen_share={bad / tot:.4f}",
        flush=True,
    )
