"""Effective receptive field of a LOCAL=1 model, on real scratchpads. A prediction can depend on
its cone (NL windows deep, one per layer), wider than a training grid; how much does the trained model use beyond one window? For
sampled predictions, the gradient of the correct logits with respect to every input token's embedding, split into the
tokens inside the window W around the predicted position and those only in the deeper cone.
Usage: P=200 python -m systolic.analysis.mech runs/loc1L.pt 30   -> one JSON line"""

import os, sys, json, random, torch
from systolic import train
from systolic.train import Model, dev, task

ck, n = sys.argv[1], int(sys.argv[2])
model = Model().to(dev).eval()
model.load_state_dict(torch.load(ck, map_location=dev))
for p in model.parameters():
    p.requires_grad_(False)
emb = {}
model.type_emb.register_forward_hook(
    lambda m, i, o: emb.update(x=o.requires_grad_())
)  # x = sum of embeddings
rng = random.Random(1)
f, pos, nt, np_, tgt, lm = train.batch([task.instance_fixed(rng, n, n)])
out_frac, by_dc, by_dr = [], torch.zeros(12, device=dev), torch.zeros(12, device=dev)
targets = [i for i in lm[0].any(-1).nonzero().flatten().tolist()]
for i in rng.sample(targets, min(len(targets), int(os.environ.get("P", 200)))):
    lg = model(f, pos, nt, np_)
    sel = lm[0, i].nonzero().flatten()
    lg[0, i, sel, tgt[0, i, sel]].sum().backward()
    g = emb["x"].grad[0].norm(dim=-1)  # (L,) sensitivity to each token
    d = np_[0, i] - pos[0]
    win = (d[:, 0].abs() <= train.WR) & (d[:, 1].abs() <= train.WC)
    out_frac.append(float(g[~win].sum() / g.sum()))
    by_dc.index_add_(0, d[:, 1].abs().clamp(max=11), g / g.sum())
    by_dr.index_add_(0, d[:, 0].abs().clamp(max=11), g / g.sum())
out_frac.sort()
print(
    json.dumps(
        dict(
            ckpt=ck,
            n=n,
            predictions=len(out_frac),
            outside_share_median=round(out_frac[len(out_frac) // 2], 5),
            outside_share_p90=round(out_frac[int(0.9 * len(out_frac))], 5),
            outside_share_max=round(out_frac[-1], 5),
            outside_share_mean=round(sum(out_frac) / len(out_frac), 5),
            share_by_abs_dcol=[
                round(float(v), 6) for v in by_dc / len(out_frac)
            ],  # last bucket: 11 or more
            share_by_abs_drow=[round(float(v), 6) for v in by_dr / len(out_frac)],
        )
    )
)
