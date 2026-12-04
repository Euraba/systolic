"""Window coverage of a training distribution: how often each window shape (the predicted token's type, the query
token's type and the type at each window offset, or none) occurs per training instance, and how long test instances
are made of them. The shape that dominates long instances is the interior one (no window offset off the grid).
Usage: TASK=data TRAIN_MAX=4 [CONTENT=1] python -m systolic.analysis.coverage   (TASK=data_q Q=0.8 QN=4 for a skewed distribution)"""

import os, sys, json, random, importlib, collections

task = importlib.import_module("systolic.tasks." + os.environ.get("TASK", "data"))
WR, WC = (
    map(int, os.environ["WIN"].split(","))
    if os.environ.get("WIN")
    else getattr(task, "WINDOW", (1, 2))
)
OFFS = [(dr, dc) for dr in range(-WR, WR + 1) for dc in range(-WC, WC + 1)]
K = (
    5 if os.environ.get("CONTENT") else 1
)  # CONTENT=1: shapes include the field values (type and four fields)
TRAIN_MAX, STEPS, BS = (
    int(os.environ.get("TRAIN_MAX", 10)),
    int(os.environ.get("STEPS", 8000)),
    int(os.environ.get("BS", 128)),
)


def shapes(T, K=K):
    idx = {(t[5], t[6]): i for i, t in enumerate(T)}
    for i in range(len(T) - 1):
        r, c = T[i + 1][5:7]
        if T[i + 1][0] not in task.PROMPT:
            yield (T[i + 1][0], T[i][:K]) + tuple(
                T[j][:K] if (j := idx.get((r + dr, c + dc), len(T))) <= i else "."
                for dr, dc in OFFS
            )


rng, N = random.Random(0), int(os.environ.get("N", 20000))
train = collections.Counter(
    hash(s) for _ in range(N) for s in shapes(task.instance(rng, 1, TRAIN_MAX))
)  # hashed: content keys are many
L = int(os.environ.get("L", 100))
test = collections.Counter(
    hash(s) for _ in range(2) for s in shapes(task.instance_fixed(rng, L, L))
)
inner, tot = test.most_common(1)[0][0], sum(test.values())
# value support: for each type shape, offset and field, the values training shows there; a test token whose window holds a
# value its shape never shows at that offset (e.g. a field that is constant in training) is outside the support
sup = collections.defaultdict(set)
for _ in range(N // 4):
    for s in shapes(task.instance(rng, 1, TRAIN_MAX), 5):
        ty = tuple(x[0] if x != "." else x for x in s)
        for k, x in enumerate(s[1:]):
            if x != ".":
                sup[ty, k].update(enumerate(x[1:5]))
out_sup = collections.Counter()
for _ in range(2):
    for s in shapes(task.instance_fixed(rng, L, L), 5):
        ty = tuple(x[0] if x != "." else x for x in s)
        bad = [
            (k, f)
            for k, x in enumerate(s[1:])
            if x != "."
            for f in enumerate(x[1:5])
            if f not in sup[ty, k]
        ]
        out_sup[bool(bad)] += 1
        if bad and len(out_sup) < 3 and out_sup[True] == 1:
            print(
                "example outside support:",
                ty,
                [(OFFS[k - 1] if k else "query", f) for k, f in bad[:4]],
                file=sys.stderr,
            )
r = dict(
    task=os.environ.get("TASK", "data"),
    train_max=TRAIN_MAX,
    q=os.environ.get("Q"),
    shapes_train=len(train),
    shapes_test=len(test),
    interior_share_test=round(test[inner] / tot, 4),
    interior_per_instance=round(train[inner] / N, 3),
    interior_exposure=round(train[inner] / N * STEPS * BS),
    unseen_test_share=round(sum(v for s, v in test.items() if s not in train) / tot, 5),
    win=[WR, WC],
    outside_support_test_share=round(out_sup[True] / sum(out_sup.values()), 5),
)
print(json.dumps(r))
