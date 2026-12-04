# trained soft-window model (LOCAL=4 SLOPE=.. WIN=4,8): truncated-window evalgrid vs dense forward on the same instances (argv: ckpt n K)
import os, sys, json, random, torch
from systolic import train, evalgrid

m = train.Model().to(train.dev).eval()
m.load_state_dict(torch.load(sys.argv[1], map_location=train.dev))
rng, dis, mx, tot = random.Random(1), 0, 0.0, 0
for _ in range(int(sys.argv[3])):
    T = train.task.instance_fixed(rng, int(sys.argv[2]), int(sys.argv[2]))
    f, pos, nt, np_, tgt, nbr = (t.to(train.dev) for t in evalgrid.tensors(T))
    with torch.no_grad():
        dense = m(f[None], pos[None], nt[None], np_[None])[0]
        grid = evalgrid.run(
            m, f, pos, nt, np_, nbr, chunk=int(os.environ.get("CHUNK", 4096))
        )
    dis += int((dense.argmax(-1) != grid.argmax(-1)).any(-1).sum())
    mx = max(mx, (dense - grid).abs().max().item())
    tot += len(T)
    del dense, grid
    torch.cuda.empty_cache()
print(
    json.dumps(
        dict(
            ckpt=sys.argv[1],
            n=int(sys.argv[2]),
            tokens=tot,
            argmax_disagree=dis,
            max_logit_diff=mx,
        )
    ),
    flush=True,
)
