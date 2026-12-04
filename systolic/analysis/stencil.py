"""Read a task's window off its training-length instances, with no model: the smallest box of offsets (by area) in
which every predicted field of every token type is a function of the (offset, field) values of earlier tokens. Per box
and field, features are picked by floating forward selection (with pairs when no single feature helps, e.g. an
equality test) on the held-out error of a lookup table fit on half the instances (an unseen context counts as an
error); the field is determined when no context in all the data has two values and the held-out error is at most
HOE (default 0.05; every published window is at most 0.024). Without that second test, a field that is noise would be
"determined" by enough columns, each context seen once. Usage: TASK=add TRAIN_MAX=10 python -m systolic.analysis.stencil"""

import os, random, importlib, numpy as np

task = importlib.import_module("systolic.tasks." + os.environ.get("TASK", "data"))
TM, NI, R, C, MAXF = (
    int(os.environ.get("TRAIN_MAX", 10)),
    int(os.environ.get("NI", 4000)),
    3,
    4,
    8,
)
HOE = float(os.environ.get("HOE", 0.05))
BASE = 13  # > every feature value; set from the data in __main__ so keys of up to MAXF + 2 columns never collide
OFFS = sorted(
    (
        (dr, dc)
        for dr in range(-R, R + 1)
        for dc in range(-C, C + 1)
        if (dr, dc) != (0, 0)
    ),
    key=lambda o: (max(abs(o[0]), abs(o[1])), abs(o[0]) + abs(o[1])),
)
TY = task.TYPES


def rows(T):
    """per predicted token: type, its 5 values, and the 5 values at each offset (0 = no token there, or a later one)"""
    g = {(t[5], t[6]): (k, t) for k, t in enumerate(T)}
    for k, t in enumerate(T):
        if t[0] in task.PROMPT:
            continue
        f = []
        for dr, dc in OFFS:
            u = g.get((t[5] + dr, t[6] + dc))
            f += (
                [TY[u[1][0]] + 1, *(v + 1 for v in u[1][1:5])]
                if u and u[0] < k
                else [0] * 5
            )
        yield t[0], t[1:5], f


def err(X, y, cols, tr):
    """-> (held-out error of the majority lookup table on the columns, tokens off their context's majority in all data)"""
    key = np.zeros(len(y), np.int64)
    for c in cols:
        key = key * BASE + X[:, c].astype(np.int64)

    def table(m):
        pk, cnt = np.unique(key[m] * 16 + y[m], return_counts=True)
        o = np.lexsort((-cnt, pk // 16))
        pk, cnt = pk[o], cnt[o]
        first = np.r_[True, pk[1:] // 16 != pk[:-1] // 16]
        return pk[first] // 16, pk[first] % 16, int(cnt.sum() - cnt[first].sum())

    keys, pred, _ = table(tr)
    kt, yt = key[~tr], y[~tr]
    i = np.minimum(np.searchsorted(keys, kt), len(keys) - 1)
    return float(np.mean((keys[i] != kt) | (pred[i] != yt))), table(
        np.ones(len(y), bool)
    )[2]


def stencil(X, y, tr, cand):
    """floating forward selection over the candidate columns -> (columns, held-out error, conflicts)"""
    live = [c for c in cand if X[:, c].min() != X[:, c].max()]
    cols, (e, k) = [], err(X, y, [], tr)
    for _ in range(4 * MAXF):
        if k == 0 or len(cols) >= MAXF:
            break
        best = min(
            ((*err(X, y, cols + [c], tr), [c]) for c in live if c not in cols),
            default=(e, k, []),
        )  # ties: nearest
        if best[0] >= e and best[1] >= k:
            best = min(
                (
                    (*err(X, y, cols + [c, d], tr), [c, d])
                    for c in live
                    for d in live
                    if c < d and c not in cols and d not in cols
                ),
                default=(e, k, []),
            )
            if best[0] >= e and best[1] >= k:
                break
        e, k, cols = best[0], best[1], cols + best[2]
        while len(cols) > 1:  # drop a column that no longer helps
            drop = min((*err(X, y, [d for d in cols if d != c], tr), c) for c in cols)
            if drop[0] > e or drop[1] > k:
                break
            e, k, cols = drop[0], drop[1], [d for d in cols if d != drop[2]]
    return cols, e, k


if __name__ == "__main__":
    rng, data = random.Random(0), {}
    for n in range(NI):
        for ty, vals, f in rows(task.instance(rng, 1, TM)):
            data.setdefault(ty, []).append((vals, bytes(f), n % 2 == 0))
    data = {
        ty: (
            np.array([v for v, _, _ in d]),
            np.frombuffer(b"".join(f for _, f, _ in d), np.int8).reshape(len(d), -1),
            np.array([s for _, _, s in d]),
        )
        for ty, d in sorted(data.items())
    }
    BASE = max(int(X.max()) for _, X, _ in data.values()) + 1
    assert BASE ** (MAXF + 2) * 16 < 2**63, "lookup keys would overflow int64"
    for wr, wc in sorted(
        ((a, b) for a in range(R + 1) for b in range(C + 1)),
        key=lambda b: ((2 * b[0] + 1) * (2 * b[1] + 1), b),
    ):
        cand = [
            c
            for c in range(5 * len(OFFS))
            if abs(OFFS[c // 5][0]) <= wr and abs(OFFS[c // 5][1]) <= wc
        ]
        out = []
        for ty, (V, X, tr) in data.items():
            for fi in task.FIELDS[ty]:
                cols, e, k = stencil(X, V[:, fi - 1], tr, cand)
                out.append(
                    f"  {ty}.f{fi} ({len(V)} tokens): {[(*OFFS[c // 5], 'type' if c % 5 == 0 else f'f{c % 5}') for c in cols]}, "
                    f"held-out error {e:.4f}, conflicts {k}"
                )
                if k or e > HOE:
                    break
            if k or e > HOE:
                break
        print(
            f"box {2 * wr + 1}x{2 * wc + 1}: "
            + (
                "determined"
                if not k and e <= HOE
                else f"not determined ({out[-1].strip()})"
            ),
            flush=True,
        )
        if not k and e <= HOE:
            print("\n".join(out))
            print(
                f"{os.environ.get('TASK', 'data')}: window from data {2 * wr + 1}x{2 * wc + 1} (radii {wr},{wc}); hand-set {getattr(task, 'WINDOW', (1, 2))}"
            )
            break
