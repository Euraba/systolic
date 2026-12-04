"""Adversarial instances (extreme digits, longest carry chains) for each task, evaluated exactly with the linear-time
evaluator. Usage: TASK=<data|add|div|b2d|lcs|lcsz|lcs_dec> LOCAL=1 python -m systolic.analysis.stress runs/<ckpt>.pt  -> results/stress.jsonl"""

import os, sys, json, torch
from systolic import train, evalgrid
from systolic.train import task, TYPES, FIELDS, dev

T_ = os.environ.get("TASK", "data")
if T_ == "data":
    cases = {f"(10^{n}-1)^2": (10**n - 1, 10**n - 1, n, n) for n in (100, 500, 1000)}
    cases |= {
        "(10^500-1) x 9": (10**500 - 1, 9, 500, 1),
        "9 x (10^500-1)": (9, 10**500 - 1, 1, 500),
        "10^499 x 10^499": (10**499, 10**499, 500, 500),
        "5...5 x 2...2 (500)": (
            5 * (10**500 - 1) // 9,
            2 * (10**500 - 1) // 9,
            500,
            500,
        ),
    }
    build = lambda c: task.make(*c)[0]
elif T_ == "add":
    cases = {
        f"{k} x (10^{N}-1)": ([10**N - 1] * k, N)
        for k, N in ((1000, 10), (500, 500), (2, 1000), (100, 100))
    }
    cases |= {"1 + (10^1000-1)": ([1, 10**1000 - 1], 1000)}
    build = lambda c: task.make(*c)[0]
elif T_ == "div":
    cases = {
        f"(2^{n}-1)/(2^{n}-1)": ((1 << n) - 1, (1 << n) - 1, n, n) for n in (256, 512)
    }
    cases |= {
        "(2^512-1)/1": ((1 << 512) - 1, 1, 512, 1),
        "(2^512-1)/(2^256-1)": ((1 << 512) - 1, (1 << 256) - 1, 512, 256),
        "2^511/(2^511+1)": (1 << 511, (1 << 511) + 1, 512, 512),
        "(2^512-1)/3": ((1 << 512) - 1, 3, 512, 2),
    }
    build = lambda c: task.make(*c)[0]
elif T_ == "b2d":
    bits = lambda x: [int(c) for c in bin(x)[2:]]
    cases = {
        "2^1000-1": bits(2**1000 - 1),
        "2^999": bits(2**999),
        "10^301-1": bits(10**301 - 1),
        "1010... (1000 bits)": [1, 0] * 500,
    }
    build = lambda c: task.make(c)[0]
elif T_ in ("lcs", "lcsz", "lcs_dec"):
    n = 512
    cases = {
        "identical 1s": ([1] * n, [1] * n),
        "complementary": ([0] * n, [1] * n),
        "alternating vs shifted": (
            [i % 2 for i in range(n)],
            [(i + 1) % 2 for i in range(n)],
        ),
        "identical alternating": ([i % 2 for i in range(n)],) * 2,
        "all 0 vs 1 x 512 + 0": ([0] * n, [1] * (n - 1) + [0]),
    }
    build = lambda c: task.make(*c)[0]
else:
    sys.exit(f"no stress cases for TASK={T_} (data, add, div, b2d, lcs, lcsz, lcs_dec)")

model = train.Model().to(dev).eval()
model.load_state_dict(torch.load(sys.argv[1], map_location=dev))
out = open("results/stress.jsonl", "a")
for name, c in cases.items():
    f, pos, nt, np_, tgt, nbr = (t.to(dev) for t in evalgrid.tensors(build(c)))
    lg = evalgrid.run(model, f, pos, nt, np_, nbr)
    lm = torch.zeros_like(tgt, dtype=torch.bool)
    for ty, fl in FIELDS.items():
        if ty not in task.PROMPT:
            for k in fl:
                lm[:, k - 1] |= nt == TYPES[ty]
    bad = ((lg.argmax(-1) != tgt) & lm).any(-1)
    r = dict(
        task=T_,
        case=name,
        exact=not bool(bad.any()),
        wrong_tokens=int(bad.sum()),
        tokens=len(f),
    )
    print(json.dumps(r), flush=True)
    out.write(json.dumps(r) + "\n")
