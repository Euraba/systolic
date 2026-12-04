"""Linear-time evaluation of a LOCAL=1 model at very long lengths: each query attends only to the (at most 15) earlier
tokens within one row and two columns of the predicted token (exactly what the LOCAL=1 mask allows), found through a
(row, col) -> index map. Usage: python -m systolic.evalgrid runs/loc1.pt 200 500 1000   -> results/grid_<ckpt>.jsonl
Soft-window models (LOCAL=4 SLOPE=6 WIN=4,8): the penalty is added and keys beyond the WIN radii are dropped."""

import os, sys, json, random, time, torch, torch.nn.functional as F
from systolic import train
from systolic.train import Model, rope2d, dev, D, NH, NL
from systolic.train import task, TYPES, NULL

OFFS = [
    (dr, dc)
    for dr in range(-train.WR, train.WR + 1)
    for dc in range(-train.WC, train.WC + 1)
]
REL = int(
    os.environ.get("REL", 0)
)  # 1: rotate each key by its offset from the target (slot s of nbr is offset OFFS[s]) and leave
OFFT = torch.tensor(
    OFFS, device=dev
)  # the query unrotated: the same scores as absolute rotations, with no position in the arithmetic
DR, DC = (
    torch.tensor([abs(o[i]) for o in OFFS], dtype=torch.float, device=dev)
    for i in (0, 1)
)  # distance penalty (LOCAL=3, 4)


def tensors(T):
    f = torch.tensor([[TYPES[t[0]], *t[1:5]] for t in T])
    pos = torch.tensor([t[5:7] for t in T])
    nt = torch.cat([f[1:, 0], torch.tensor([len(TYPES)])])
    np_ = torch.cat([pos[1:], pos[-1:]])
    tgt = torch.cat([f[1:, 1:5], torch.full((1, 4), NULL)])
    idx = {(int(r), int(c)): i for i, (r, c) in enumerate(pos.tolist())}
    nbr = torch.tensor(
        [[idx.get((r + dr, c + dc), -1) for dr, dc in OFFS] for r, c in np_.tolist()]
    )
    nbr = torch.where(nbr <= torch.arange(len(T))[:, None], nbr, -1)  # causal
    return f, pos, nt, np_, tgt, nbr


@torch.no_grad()
def run(
    model, f, pos, nt, np_, nbr, chunk=4096, x=None
):  # x: input embeddings given (text_small.py)
    if x is None:
        x = model.type_emb(f[:, 0])
        x += model.next_emb(
            torch.full_like(nt, len(TYPES)) if train.NOTYPE else nt
        )  # in place: each term is L x D (1 GB at a million tokens)
        for k, e in enumerate(model.field_emb):
            x += e(f[:, k + 1])
    ok = nbr >= 0
    nb = nbr.clamp(min=0)
    for blk in model.blocks:  # keys/values for every token first, then queries chunk by chunk (memory ~ 4 x L x D floats)
        L, hd = x.shape[0], D // NH
        k, v = (torch.empty(NH, L, hd, device=x.device) for _ in range(2))
        for a in range(0, L, chunk):
            _, kc, vc = (
                blk.qkv(blk.n1(x[a : a + chunk]))
                .view(-1, 3, NH, hd)
                .permute(1, 2, 0, 3)
            )
            k[:, a : a + chunk] = (
                kc if REL else rope2d(kc[None], pos[None, a : a + chunk], model.inv)[0]
            )
            v[:, a : a + chunk] = vc
        for a in range(0, L, chunk):
            qc = (
                blk.qkv(blk.n1(x[a : a + chunk]))
                .view(-1, 3, NH, hd)
                .permute(1, 2, 0, 3)[0]
            )
            qc = qc if REL else rope2d(qc[None], np_[None, a : a + chunk], model.inv)[0]
            kk, vv = k[:, nb[a : a + chunk]], v[:, nb[a : a + chunk]]  # (H,c,15,hd)
            if REL:
                kk = rope2d(
                    kk.transpose(0, 1),
                    OFFT[None].expand(kk.shape[1], -1, -1),
                    model.inv,
                ).transpose(0, 1)
            s = (qc[:, :, None] * kk).sum(-1) * hd**-0.5
            if (
                train.LOCAL in (3, 4)
            ):  # soft window: the training-time penalty; keys beyond WIN (set wide) are dropped
                s = (
                    s
                    - F.softplus(blk.slope_r)[:, None, None] * DR
                    - F.softplus(blk.slope_c)[:, None, None] * DC
                )
            p = (
                s.masked_fill(~ok[None, a : a + chunk], float("-inf"))
                .softmax(-1)
                .nan_to_num(0.0)
            )  # no key in the window
            # (division's prompt column skips rows): output 0, as the fused attention kernel used in training does
            x[a : a + chunk] += blk.o(
                (p[..., None] * vv).sum(-2).transpose(0, 1).reshape(-1, D)
            )
        del (
            k,
            v,
        )  # x updated in place: a chunk's queries read only its own rows, keys/values are already computed
        for a in range(0, L, chunk):  # per-token layers in chunks: 1M-token grids fit
            x[a : a + chunk] += blk.mlp(blk.n2(x[a : a + chunk]))
    return torch.cat(
        [
            torch.stack([h(model.norm(x[a : a + chunk])) for h in model.heads], 1)
            for a in range(0, x.shape[0], chunk)
        ]
    )


if __name__ == "__main__":
    ck, sizes = (
        sys.argv[1],
        [
            tuple(map(int, s.split("x"))) if "x" in s else (int(s), int(s))
            for s in sys.argv[2:]
        ],
    )
    model = Model().to(dev).eval()
    model.load_state_dict(torch.load(ck, map_location=dev))
    out = open(f"results/grid_{ck.split('/')[-1][:-3]}.jsonl", "a")
    for n, m in sizes:
        rng = random.Random(n * 7919 + m)
        hits = wrong = ntok = 0
        k = int(os.environ.get("K", 10 if max(n, m) <= 500 else 3))
        for _ in range(k):
            t0 = time.time()
            f, pos, nt, np_, tgt, nbr = (
                t.to(dev) for t in tensors(task.instance_fixed(rng, n, m))
            )
            lg = run(
                model, f, pos, nt, np_, nbr, int(os.environ.get("CHUNK", 4096))
            )  # smaller CHUNK for wide WIN
            lm = torch.zeros_like(tgt, dtype=torch.bool)
            for ty, fl in train.FIELDS.items():
                if ty not in task.PROMPT:
                    for kk in fl:
                        lm[:, kk - 1] |= nt == TYPES[ty]
            bad = ((lg.argmax(-1) != tgt) & lm).any(-1)
            hits += int(not bad.any())
            wrong += int(bad.sum())
            ntok += int(lm.any(-1).sum())
            if os.environ.get(
                "ERRS"
            ):  # where the wrong tokens are: predicted type and grid position
                inv = {v: kk for kk, v in TYPES.items()}
                for i in bad.nonzero()[:, 0].tolist():
                    print(
                        json.dumps(
                            dict(
                                err=inv[int(nt[i])],
                                row=int(np_[i, 0]),
                                col=int(np_[i, 1]),
                                n=n,
                                m=m,
                            )
                        ),
                        flush=True,
                    )
        r = dict(
            n=n,
            m=m,
            em=hits / k,
            k=k,
            tokens=len(f),
            wrong_tokens=wrong,
            predicted_tokens=ntok,
            sec=round(time.time() - t0, 1),
        )
        print(json.dumps(r), flush=True)
        out.write(json.dumps(r) + "\n")
        out.flush()
