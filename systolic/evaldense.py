"""Re-evaluation of a checkpoint with the training-time (dense) forward pass and more test instances: exact match and
wrong tokens over K products per length. The first instances are those train.py evaluated (same seed).
Usage: LOCAL=4 SLOPE=6 K=20 python -m systolic.evaldense runs/steep6.pt 75 100   (same env as training)  -> one JSON line per length"""

import os, sys, json, random, torch
from systolic import train
from systolic.train import Model, dev, task

model = Model().to(dev).eval()
model.load_state_dict(torch.load(sys.argv[1], map_location=dev))
K = int(os.environ.get("K", 20))
with torch.no_grad():
    for n in map(int, sys.argv[2:]):
        rng, ok, wrong, tot = random.Random(1), 0, 0, 0
        for _ in range(K):
            f, pos, nt, np_, tgt, lm = train.batch([task.instance_fixed(rng, n, n)])
            bad = ((model(f, pos, nt, np_).argmax(-1) != tgt) & lm).any(
                -1
            )  # tokens with a wrong predicted field
            ok += int(not bad.any())
            wrong += int(bad.sum())
            tot += int(lm.any(-1).sum())
        print(
            json.dumps(
                dict(n=n, em=ok / K, k=K, wrong_tokens=wrong, predicted_tokens=tot)
            ),
            flush=True,
        )
