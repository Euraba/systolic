"""Train a small decoder on systolic-scratchpad multiplication (data.py) and test length generalization.
Queries are rotated (2D RoPE: half of each head by row, half by column) to the position of the token being predicted,
keys to their own position, so every dependency is a constant 2D offset. LOCAL=1 restricts attention to keys within
one row and two columns of the predicted cell (where every dependency lives); LOCAL=0 is plain causal attention.
Usage: LOCAL=1 STEPS=4000 python -m systolic.train name     -> results/name.jsonl, runs/name.pt"""

import os, sys, json, time, random, importlib, torch, torch.nn as nn, torch.nn.functional as F
from systolic import ckptcfg

ckptcfg.apply()  # a .pt argument: take the variables it was trained with from its sidecar (systolic/ckptcfg.py)
task = importlib.import_module(
    "systolic.tasks." + os.environ.get("TASK", "data")
)  # data = multiplication; div = binary long division
TYPES, FIELDS, NULL = task.TYPES, task.FIELDS, task.NULL
WR, WC = getattr(
    task, "WINDOW", (1, 2)
)  # window radii (rows, columns) of the task's dependencies
if (
    "WIN" in os.environ
):  # ablation: a window larger than the dependencies need, e.g. WIN=3,4
    WR, WC = map(int, os.environ["WIN"].split(","))

name = sys.argv[1] if len(sys.argv) > 1 else "dbg"
LOCAL, STEPS = int(os.environ.get("LOCAL", 1)), int(os.environ.get("STEPS", 4000))
POS1D = int(
    os.environ.get("POS1D", 0)
)  # ablation: 1D positions (sequence index) instead of (row, col)
QOWN = int(
    os.environ.get("QOWN", 0)
)  # ablation: queries at their own position, not the predicted token's
ROPE = os.environ.get(
    "ROPE", "2d"
)  # ablation: rotary positions '1d' (sequence index) or 'none'; the window stays 2D
POSABS = int(
    os.environ.get("POSABS", 0)
)  # baseline: 2D position coupling, learned absolute (row, col) embeddings < POSABS
SSMAX = int(
    os.environ.get("SSMAX", 0)
)  # baseline: scalable softmax, queries scaled by s_h * log(#keys)
NOTYPE = int(
    os.environ.get("NOTYPE", 0)
)  # ablation: the model is not told the type of the token to predict
D, NL, NH = (
    int(os.environ.get("D", 256)),
    int(os.environ.get("NL", 4)),
    int(os.environ.get("NH", 8)),
)
TRAIN_MAX, BS = int(os.environ.get("TRAIN_MAX", 10)), int(os.environ.get("BS", 128))
dev = os.environ.get("DEV", "cuda")
PAD_T = len(TYPES)


def batch(items):
    """items: list of token lists from data.make -> padded tensors."""
    L = max(len(T) for T in items)
    f = torch.full((len(items), L, 5), NULL, dtype=torch.long)
    f[..., 0] = PAD_T
    pos = torch.zeros(len(items), L, 2, dtype=torch.long)
    for b, T in enumerate(items):
        for t, tok in enumerate(T):
            f[b, t, 0] = TYPES[tok[0]]
            f[b, t, 1:5] = torch.tensor(tok[1:5])
            pos[b, t] = torch.tensor(tok[5:7])
    if POS1D:
        pos = torch.stack(
            [
                torch.zeros(len(items), L, dtype=torch.long),
                torch.arange(L).expand(len(items), L),
            ],
            -1,
        )
    if POSABS:  # a random 2D offset per instance (as position coupling trains), so every position id < POSABS is used
        pos = pos - pos.amin((0, 1))
        for b in range(len(items)):
            pos[b] += torch.tensor(
                [random.randint(0, max(0, POSABS - 2 - int(m))) for m in pos[b].amax(0)]
            )
    nxt_t = torch.cat(
        [f[:, 1:, 0], torch.full((len(items), 1), PAD_T)], 1
    )  # type of the token to predict
    nxt_p = (
        pos.clone() if QOWN else torch.cat([pos[:, 1:], pos[:, -1:]], 1)
    )  # its position (query side)
    tgt = torch.cat([f[:, 1:, 1:5], torch.full((len(items), 1, 4), NULL)], 1)
    lmask = torch.zeros(len(items), L, 4, dtype=torch.bool)  # fields that count
    for ty, fl in FIELDS.items():
        if ty in task.PROMPT:
            continue
        sel = nxt_t == TYPES[ty]
        for k in fl:
            lmask[..., k - 1] |= sel
    return [x.to(dev) for x in (f, pos, nxt_t, nxt_p, tgt, lmask)]


def rope2d(x, pos, inv):
    """x (B,H,L,hd): first half rotated by pos[...,0] (row), second half by pos[...,1] (col)."""
    h = x.shape[-1] // 2
    out = []
    for k, xs in enumerate((x[..., :h], x[..., h:])):
        ang = pos[:, None, :, k, None].float() * inv  # (B,1,L,h/2)
        c, s = ang.cos(), ang.sin()
        x1, x2 = xs[..., : h // 2], xs[..., h // 2 :]
        out.append(torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1))
    return torch.cat(out, -1)


class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.n1, s.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        if (
            LOCAL == 3
        ):  # soft window: learned per-head penalties on row and column distance (ALiBi-like init, 1..1/128)
            init = torch.log(torch.expm1(2.0 ** -torch.arange(NH).float()))
            s.slope_r, s.slope_c = (
                nn.Parameter(init.clone()),
                nn.Parameter(init.clone()),
            )
        if (
            LOCAL == 4
        ):  # fixed steep penalty on every head (SLOPE per row/column of distance), no mask
            v = torch.log(
                torch.expm1(torch.full((NH,), float(os.environ.get("SLOPE", 3))))
            )
            s.register_buffer("slope_r", v.clone())
            s.register_buffer("slope_c", v.clone())
        if SSMAX:
            s.ss = nn.Parameter(
                torch.full((NH,), 0.4)
            )  # ~1/log(training length): starts near unscaled softmax
        s.qkv, s.o = nn.Linear(D, 3 * D), nn.Linear(D, D)
        s.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(s, x, kpos, qpos, inv, mask):
        B, L, _ = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, L, 3, NH, D // NH).permute(2, 0, 3, 1, 4)
        q, k = rope2d(q, qpos, inv), rope2d(k, kpos, inv)
        if SSMAX:
            q = q * (
                s.ss[:, None, None]
                * torch.arange(1, L + 1, device=x.device).log()[:, None]
            )
        if (
            LOCAL in (3, 4)
        ):  # mask = (|drow|, |dcol|, causal) from Model.forward -> additive bias per head
            dr, dc, causal = mask
            bias = -(
                F.softplus(s.slope_r)[:, None, None] * dr[:, None]
                + F.softplus(s.slope_c)[:, None, None] * dc[:, None]
            )
            mask = bias.masked_fill(~causal, float("-inf")).to(q.dtype)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None
        )
        x = x + s.o(y.transpose(1, 2).reshape(B, L, D))
        return x + s.mlp(s.n2(x))


class Model(nn.Module):
    def __init__(s):
        super().__init__()
        s.type_emb, s.next_emb = nn.Embedding(PAD_T + 1, D), nn.Embedding(PAD_T + 1, D)
        s.field_emb = nn.ModuleList(nn.Embedding(NULL + 1, D) for _ in range(4))
        s.blocks = nn.ModuleList(Block() for _ in range(NL))
        if POSABS:  # own position and the predicted token's position, row and column
            s.pemb = nn.ModuleList(nn.Embedding(POSABS, D) for _ in range(4))
        s.norm, s.heads = (
            nn.LayerNorm(D),
            nn.ModuleList(nn.Linear(D, NULL + 1) for _ in range(4)),
        )
        hd = D // NH // 2  # dims per axis
        s.register_buffer("inv", 10000 ** (-torch.arange(0, hd, 2).float() / hd))

    def forward(s, f, pos, nxt_t, nxt_p):
        if NOTYPE:
            nxt_t = torch.full_like(nxt_t, PAD_T)
        x = (
            s.type_emb(f[..., 0])
            + s.next_emb(nxt_t)
            + sum(e(f[..., k + 1]) for k, e in enumerate(s.field_emb))
        )
        if POSABS:
            x = x + sum(
                e(p[..., k])
                for e, (p, k) in zip(
                    s.pemb, [(pos, 0), (pos, 1), (nxt_p, 0), (nxt_p, 1)]
                )
            )
        mask = None
        if (
            LOCAL in (3, 4)
        ):  # soft windows (ablations of the hard one): distances for the per-head bias, plus causality
            L = f.shape[1]
            mask = (
                (nxt_p[:, :, None, 0] - pos[:, None, :, 0]).abs().float(),
                (nxt_p[:, :, None, 1] - pos[:, None, :, 1]).abs().float(),
                torch.ones(L, L, dtype=torch.bool, device=f.device).tril()[None, None],
            )
        elif LOCAL:  # 1: keys within one row and two columns of the query position; 2 (ablation): within one row, any column
            L = f.shape[1]
            mask = (
                nxt_p[:, :, None, 0] - pos[:, None, :, 0]
            ).abs() <= WR  # rows, then columns:
            if LOCAL == 1:
                mask &= (
                    nxt_p[:, :, None, 1] - pos[:, None, :, 1]
                ).abs() <= WC  # (B,Lq,Lk) bools only
            mask = (mask & torch.ones(L, L, dtype=torch.bool, device=f.device).tril())[
                :, None
            ]
        rk, rq = pos, nxt_p
        if (
            ROPE != "2d"
        ):  # rotary on the sequence index (the query at the next index), or no rotary at all
            i = torch.arange(f.shape[1], device=f.device).expand(f.shape[0], -1) * (
                ROPE == "1d"
            )
            rk, rq = (
                torch.stack([0 * i, i], -1),
                torch.stack([0 * i, i + (ROPE == "1d")], -1),
            )
        for b in s.blocks:
            x = b(x, rk, rq, s.inv, mask)
        x = s.norm(x)
        return torch.stack([h(x) for h in s.heads], 2)  # (B,L,4,11)


class LocalMLP(nn.Module):
    """ablation (ARCH=mlp): no attention. The earlier tokens at each offset of the window around the target, embedded and
    concatenated in offset order with the next token's type, go through an MLP: the window's content, nothing else."""

    def __init__(s, hid=int(os.environ.get("HID", 640))):
        super().__init__()
        s.type_emb, s.next_emb = nn.Embedding(PAD_T + 1, D), nn.Embedding(PAD_T + 1, D)
        s.field_emb = nn.ModuleList(nn.Embedding(NULL + 1, D) for _ in range(4))
        s.offs = [(r, c) for r in range(-WR, WR + 1) for c in range(-WC, WC + 1)]
        s.mlp = nn.Sequential(
            nn.Linear((len(s.offs) + 1) * D, hid),
            nn.GELU(),
            nn.Linear(hid, hid),
            nn.GELU(),
            nn.Linear(hid, D),
            nn.LayerNorm(D),
        )
        s.heads = nn.ModuleList(nn.Linear(D, NULL + 1) for _ in range(4))

    def gather(
        s, f, pos, nxt_p
    ):  # -> (B,L,|W|) index of the earlier token at target + w, -1 if none; linear time
        B, L = f.shape[:2]
        r0, c0 = int(pos[..., 0].min()) - WR, int(pos[..., 1].min()) - WC
        grid = torch.full(
            (
                B,
                int(pos[..., 0].max()) - r0 + WR + 2,
                int(pos[..., 1].max()) - c0 + WC + 2,
            ),
            -1,
            dtype=torch.long,
            device=f.device,
        )
        bi, idx, real = (
            torch.arange(B, device=f.device)[:, None].expand(B, L),
            torch.arange(L, device=f.device).expand(B, L),
            f[..., 0] != PAD_T,
        )
        grid[bi[real], pos[..., 0][real] - r0, pos[..., 1][real] - c0] = idx[real]
        k = torch.stack(
            [
                grid[bi, nxt_p[..., 0] + r - r0, nxt_p[..., 1] + c - c0]
                for r, c in s.offs
            ],
            -1,
        )
        return torch.where(k <= idx[..., None], k, -1)

    def forward(s, f, pos, nxt_t, nxt_p):
        e = s.type_emb(f[..., 0]) + sum(
            emb(f[..., k + 1]) for k, emb in enumerate(s.field_emb)
        )
        k = s.gather(f, pos, nxt_p)
        B, L, nw = k.shape
        x = (
            e[torch.arange(B, device=f.device)[:, None, None], k.clamp(min=0)]
            * (k >= 0)[..., None]
        )  # (B,L,|W|,D)
        x = s.mlp(torch.cat([s.next_emb(nxt_t), x.reshape(B, L, nw * D)], -1))
        return torch.stack([h(x) for h in s.heads], 2)


@torch.no_grad()
def evaluate(model, n, m, k=16, seed=1):
    """Exact match: every predicted field of every R/X/F token right (= greedy decoding of the whole scratchpad)."""
    rng, ok = random.Random(seed), 0
    for _ in range(k):
        f, pos, nt, np_, tgt, lm = batch([task.instance_fixed(rng, n, m)])
        lg = model(f, pos, nt, np_)
        ok += int(((lg.argmax(-1) == tgt) | ~lm).all())
    return ok / k


def settings():  # what a checkpoint needs to be loaded as it was trained (systolic/ckptcfg.py)
    return dict(
        TASK=task.__name__.split(".")[-1],
        LOCAL=LOCAL,
        WIN=f"{WR},{WC}",
        D=D,
        NL=NL,
        NH=NH,
        NOTYPE=NOTYPE,
        POS1D=POS1D,
        QOWN=QOWN,
        ROPE=ROPE,
        POSABS=POSABS,
        SSMAX=SSMAX,
        **({"PROG": task.PROG} if hasattr(task, "PROG") else {}),
        **{k: os.environ[k] for k in ("ARCH", "HID") if k in os.environ},
    )


if __name__ == "__main__":
    seed = int(os.environ.get("SEED", 0))
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = (LocalMLP if os.environ.get("ARCH") == "mlp" else Model)().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    os.makedirs("results", exist_ok=True)
    os.makedirs("runs", exist_ok=True)
    log = open(f"results/{name}.jsonl", "w")
    t0 = time.time()
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M params", flush=True)
    for step in range(STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * min(1, step / 200) * max(0.05, 1 - step / STEPS)
        f, pos, nt, np_, tgt, lm = batch(
            [task.instance(rng, 1, TRAIN_MAX) for _ in range(BS)]
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(f, pos, nt, np_)
        loss = F.cross_entropy(lg.float()[lm], tgt[lm])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 500 == 0:
            model.eval()
            r = dict(
                step=step,
                t=round(time.time() - t0),
                loss=round(loss.item(), 5),
                **{f"em{n}": evaluate(model, n, n, k=8) for n in (10, 20)},
            )
            model.train()
            print(json.dumps(r), flush=True)
            log.write(json.dumps(r) + "\n")
            log.flush()
    torch.save(model.state_dict(), f"runs/{name}.pt")
    ckptcfg.write(f"runs/{name}.json", settings())
    model.eval()
    for n in [
        int(x) for x in os.environ.get("EVALS", "10,15,20,30,50,75,100").split(",")
    ]:
        r = dict(eval=n, em=evaluate(model, n, n, k=16 if n <= 50 else 4))
        print(json.dumps(r), flush=True)
        log.write(json.dumps(r) + "\n")
        log.flush()
