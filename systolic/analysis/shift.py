"""Distribution shift of multiplication's column sum t_i = 10 C_i + S_{i-1} (0..29) between training draws (per
training range or skewed mix) and 100-digit products: total variation. Usage: python -m systolic.analysis.shift"""

import sys, os, random, importlib, collections


def dist(gen, k):
    c = collections.Counter()
    for _ in range(k):
        g = {(t[5], t[6]): t for t in gen() if t[0] == "X"}
        for (j, i), t in g.items():
            if i >= 1:
                c[10 * t[4] + g[(j, i - 1)][3]] += 1
    tot = sum(c.values())
    return {v: x / tot for v, x in c.items()}


data = importlib.import_module("systolic.tasks.data")
rng = random.Random(0)
test = dist(lambda: data.instance_fixed(rng, 100, 100), 3)
tv = lambda p: 0.5 * sum(abs(p.get(v, 0) - test.get(v, 0)) for v in set(p) | set(test))
for name, mod, env in [
    ("t3", "data", {"T": 3}),
    ("t4", "data", {"T": 4}),
    ("q0.5", "data_q", {"Q": "0.5"}),
    ("q0.8", "data_q", {"Q": "0.8"}),
    ("q1.0", "data_q", {"Q": "1.0"}),
    ("t5", "data", {"T": 5}),
    ("t6", "data", {"T": 6}),
    ("t7", "data", {"T": 7}),
    ("t10", "data", {"T": 10}),
]:
    for k, v in env.items():
        os.environ[k] = str(v)
    os.environ["QN"] = "4"
    m = importlib.reload(importlib.import_module("systolic.tasks." + mod))
    T = int(env.get("T", 4))
    p = dist(lambda: m.instance(rng, 1, T), 20000)
    print(
        f"{name:5s} TV={tv(p):.3f}  P(t>=20) train={sum(x for v, x in p.items() if v >= 20):.4f} test={sum(x for v, x in test.items() if v >= 20):.4f}",
        flush=True,
    )
