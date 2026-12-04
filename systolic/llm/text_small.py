"""From-scratch control for the plain-text interface (no pretraining): train.py's transformer (4 layers, d=256, 8 heads,
2D rotary) reading the scratchpad as the characters qwen_text.py renders, one token per character, position (line,
character), queries at the next character's position, keys within WR lines and 5*WC+4 characters. No token types, fields
or next-type input: the model predicts the next character. Evaluation in linear time (evalgrid.run).
Usage: STEPS=8000 python -m systolic.llm.text_small name   -> results/name.jsonl, runs/name.pt, logs: one JSON line per eval length"""

import os, sys, json, time, random, torch, torch.nn as nn, torch.nn.functional as F

os.environ.setdefault("MODE", "sys")
from systolic import train, evalgrid
from systolic.train import task, WR, D, NL, NH, dev
from systolic.llm.text_layout import CH, WCC, render, tensors

STEPS, BS, LR = (
    int(os.environ.get("STEPS", 8000)),
    int(os.environ.get("BS", 32)),
    float(os.environ.get("LR", 1e-3)),
)
ACC = int(
    os.environ.get("ACC", 1)
)  # BS split into ACC micro-batches (dense attention over ~800 characters)


class TextModel(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb, s.blocks = (
            nn.Embedding(len(CH), D),
            nn.ModuleList(train.Block() for _ in range(NL)),
        )
        s.norm, s.heads = nn.LayerNorm(D), nn.ModuleList([nn.Linear(D, len(CH))])
        hd = D // NH // 2
        s.register_buffer("inv", 10000 ** (-torch.arange(0, hd, 2).float() / hd))

    def forward(s, tok, pos, qpos):
        L = tok.shape[1]
        mask = ((qpos[:, :, None, 0] - pos[:, None, :, 0]).abs() <= WR) & (
            (qpos[:, :, None, 1] - pos[:, None, :, 1]).abs() <= WCC
        )
        x = s.emb(tok)
        for b in s.blocks:
            x = b(
                x,
                pos,
                qpos,
                s.inv,
                (mask & torch.ones(L, L, dtype=torch.bool, device=tok.device).tril())[
                    :, None
                ],
            )
        return s.heads[0](s.norm(x))


def batch(items):
    ts = [tensors(*render(T)) for T in items]
    L = max(len(t[0]) for t in ts)
    pad = lambda x: torch.cat(
        [x, x[-1:].expand(L - len(x), *x.shape[1:])]
    )  # repeats the last token; loss-masked
    out = [torch.stack([pad(t[k]) for t in ts]) for k in range(5)]
    for b, t in enumerate(ts):
        out[4][b, len(t[0]) :] = False
    return [x.to(dev) for x in out]


def neighbours(pos, qpos):
    """(T, |window|) index of the earlier character at qpos + offset, -1 if none"""
    grid = torch.full(
        (int(pos[:, 0].max()) + 2, int(pos[:, 1].max()) + WCC + 2),
        -1,
        dtype=torch.long,
        device=pos.device,
    )
    grid[pos[:, 0], pos[:, 1]] = torch.arange(len(pos), device=pos.device)
    dr, dc = (
        t.flatten()
        for t in torch.meshgrid(
            torch.arange(-WR, WR + 1), torch.arange(-WCC, WCC + 1), indexing="ij"
        )
    )
    r, c = qpos[:, :1] + dr.to(pos.device), qpos[:, 1:] + dc.to(pos.device)
    out = (r < 0) | (r >= grid.shape[0]) | (c < 0) | (c >= grid.shape[1])
    n = grid[r.clamp(0, grid.shape[0] - 1), c.clamp(0, grid.shape[1] - 1)].masked_fill(
        out, -1
    )
    return torch.where(n <= torch.arange(len(pos), device=pos.device)[:, None], n, -1)


@torch.no_grad()
def evaluate(model, n, k, seed=None):
    """exact match and wrong characters over k n-by-n instances (the instances of qwen_text.evaluate)"""
    rng, ok, wrong, tot = random.Random(1000 + n if seed is None else seed), 0, 0, 0
    for _ in range(k):
        tok, pos, qpos, tgt, lm = (
            x.to(dev) for x in tensors(*render(task.instance_fixed(rng, n, n)))
        )
        lg = evalgrid.run(
            model, None, pos, None, qpos, neighbours(pos, qpos), x=model.emb(tok)
        )[:, 0]
        bad = int(((lg.argmax(-1) != tgt) & lm).sum())
        ok += bad == 0
        wrong += bad
        tot += int(lm.sum())
    return ok / k, wrong, tot


if __name__ == "__main__":
    name = sys.argv[1]
    torch.manual_seed(0)
    rng = random.Random(0)
    model = TextModel().to(dev)
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M params", flush=True)
    model.eval()
    tok, pos, qpos, _, _ = (
        x.to(dev) for x in tensors(*render(task.instance_fixed(random.Random(5), 6, 6)))
    )
    with (
        torch.no_grad()
    ):  # the linear-time evaluator computes the masked dense forward pass
        d = (
            model(tok[None], pos[None], qpos[None])[0]
            - evalgrid.run(
                model, None, pos, None, qpos, neighbours(pos, qpos), x=model.emb(tok)
            )[:, 0]
        )
    print("window vs dense: max |logit diff|", d.abs().max().item(), flush=True)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    log = open(f"results/{name}.jsonl", "w")
    t0 = time.time()
    for step in range(STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1, step / 200) * max(0.05, 1 - step / STEPS)
        items = [task.instance(rng, 1, train.TRAIN_MAX) for _ in range(BS)]
        opt.zero_grad()
        mbs = [batch(items[a::ACC]) for a in range(ACC)]
        n_all = sum(int(mb[4].sum()) for mb in mbs)
        for (
            tok,
            pos,
            qpos,
            tgt,
            lm,
        ) in mbs:  # loss = mean over all predicted characters of the batch
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                lg = model(tok, pos, qpos)
            loss = F.cross_entropy(lg.float()[lm], tgt[lm], reduction="sum") / n_all
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss = loss * ACC  # (logged: last micro-batch, rescaled)
        if step % 500 == 0:
            model.eval()
            r = dict(
                step=step,
                t=round(time.time() - t0),
                loss=round(loss.item(), 5),
                em10=evaluate(model, 10, 4)[0],
                em20=evaluate(model, 20, 4)[0],
            )
            model.train()
            print(json.dumps(r), flush=True)
            log.write(json.dumps(r) + "\n")
            log.flush()
    torch.save(model.state_dict(), f"runs/{name}.pt")
    model.eval()
    for n in [int(x) for x in os.environ.get("EVALS", "10,15,20,30,50,100").split(",")]:
        em, wrong, tot = evaluate(
            model, n, int(os.environ.get("K", 16 if n <= 50 else 8))
        )
        r = dict(eval=n, em=em, wrong_chars=wrong, predicted_chars=tot)
        print(json.dumps(r), flush=True)
        log.write(json.dumps(r) + "\n")
        log.flush()
