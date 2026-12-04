"""Systolic scratchpads as plain text on a pretrained LLM (Qwen2.5-0.5B: frozen weights, its own embeddings and tied
output head, LoRA r16 on attention and MLP). The scratchpad is ordinary text: one grid row per line, each cell its
four fields as characters ('.' = unused) and a space, one token per character. Nothing task-specific reaches the
model: a token's 2D position is read off the text, (newlines before it, characters since the last newline).
MODE=sys: Qwen's rotary pairs alternate between line and column; queries at the next character's position (the next
column, or the start of the next line after a newline); keys within WR lines and 5*WC+4 characters (the cells WC away).
MODE=std: the same text with Qwen's own 1D positions and causal attention.
Usage: MODE=sys STEPS=3000 python -m systolic.llm.qwen_text name   -> results/name.jsonl, runs/name.pt"""

import os, sys, json, time, random, torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from systolic.llm.qwen_sys import (
    QwenSys,
    load_trained,
    MODE,
    STEPS,
    QWEN,
    D,
    H,
    KV,
    HD,
    EPS,
    dev,
)
from systolic.train import task, WR, WC
from systolic.llm.text_layout import (
    CH,
    WCC,
    render,
    tensors,
)  # the text rendering, shared with text_small.py

DS = 64  # the MLP's down projection runs on inputs / DS: SmolLM2's outputs reach 4e4, past fp16
WIN1D = int(
    os.environ.get("WIN1D", 0)
)  # control (MODE=sys): the 2D window, but Qwen's own 1D positions (own index)
NOWIN = int(
    os.environ.get("NOWIN", 0)
)  # control (MODE=sys): 2D positions and target-positioned queries, causal attention
STREAM = int(
    os.environ.get("STREAM", 0)
)  # evaluate with stream() (memory linear in a line): long instances
vocab = json.load(open(f"{QWEN}/tokenizer.json"))["model"]["vocab"]
IDS = [vocab[c] for c in "0123456789.ĠĊ"]  # Qwen's byte-level tokens for CH


def batch(texts):
    ts = [tensors(*x) for x in texts]
    L = max(len(t[0]) for t in ts)
    pad = lambda x: (
        torch.cat([x, x[-1:].expand(L - len(x), *x.shape[1:])]) if len(x) < L else x
    )  # padding comes after
    out = [torch.stack([pad(t[k]) for t in ts]) for k in range(5)]  # every real token
    for b, t in enumerate(ts):
        out[4][b, len(t[0]) :] = False
    return [x.to(dev) for x in out]


class QwenText(QwenSys):
    def __init__(s):
        super().__init__()
        del (
            s.type_emb,
            s.next_emb,
            s.field_emb,
            s.heads,
        )  # QwenSys's field interface: unused here
        with safe_open(f"{QWEN}/model.safetensors", "pt") as fh:
            s.register_buffer(
                "E", fh.get_tensor("model.embed_tokens.weight")[IDS].half()
            )  # = output head (tied)

    def layer(s, m, x, qpos, kpos, mask):
        B, T, _ = x.shape
        rms = lambda x, w: (F.rms_norm(x.float(), (D,), eps=EPS) * w.float()).half()
        h = rms(x, m.n1)
        q, k, v = (getattr(m, n)(h).view(B, T, -1, HD).transpose(1, 2) for n in "qkv")
        y = F.scaled_dot_product_attention(
            s.rope(q, qpos),
            s.rope(k, kpos),
            v,
            attn_mask=mask,
            is_causal=mask is None,
            enable_gqa=True,
        )
        x = x + m.o(y.transpose(1, 2).reshape(B, T, D)).float()
        h = rms(x, m.n2)
        return x + m.down(F.silu(m.gate(h)) * (m.up(h) / DS)).float() * DS

    def forward(s, tok, pos, qpos):
        T, x = tok.shape[1], s.E[tok].float()
        mask = None
        if MODE == "sys" and not NOWIN:
            mask = ((qpos[:, :, None, 0] - pos[:, None, :, 0]).abs() <= WR) & (
                (qpos[:, :, None, 1] - pos[:, None, :, 1]).abs() <= WCC
            )
            mask = (mask & torch.ones(T, T, dtype=torch.bool, device=x.device).tril())[
                :, None
            ]
            if WIN1D:  # every rotary pair turns with the sequence index, as pretrained
                pos = qpos = torch.arange(T, device=x.device)[None, :, None].expand(
                    tok.shape[0], T, 2
                )
        for m in s.layers:
            x = (
                checkpoint(s.layer, m, x, qpos, pos, mask, use_reentrant=False)
                if s.training
                else s.layer(m, x, qpos, pos, mask)
            )
        return s.head(x)

    def head(s, x):
        return (F.rms_norm(x, (D,), eps=EPS) * s.nf.float()).half() @ s.E.T

    @torch.no_grad()
    def window(s, tok, pos, qpos, chunk=2048):
        """MODE=sys at any length, in linear time: each query attends to the earlier tokens within the window of its
        position, found through a (line, column) -> index map; the same function as forward() (one sequence)."""
        T = len(tok)
        grid = torch.full(
            (int(pos[:, 0].max()) + 2, int(pos[:, 1].max()) + WCC + 2),
            -1,
            dtype=torch.int32,
            device=dev,
        )
        grid[pos[:, 0], pos[:, 1]] = torch.arange(T, dtype=torch.int32, device=dev)
        dr, dc = torch.meshgrid(
            torch.arange(-WR, WR + 1, device=dev),
            torch.arange(-WCC, WCC + 1, device=dev),
            indexing="ij",
        )
        nbr = torch.empty(
            T, dr.numel(), dtype=torch.int32, device=dev
        )  # key indices, -1 = none (int32: long inputs fit)
        for a in range(0, T, chunk):
            r, c = (
                qpos[a : a + chunk, :1] + dr.flatten(),
                qpos[a : a + chunk, 1:] + dc.flatten(),
            )
            n = grid[r.clamp(0, grid.shape[0] - 1), c.clamp(min=0)].masked_fill(
                (r < 0) | (r >= grid.shape[0]) | (c < 0), -1
            )
            nbr[a : a + chunk] = torch.where(
                n <= torch.arange(a, a + len(r), device=dev)[:, None], n, -1
            )
        del grid
        if WIN1D:
            pos = qpos = torch.arange(T, device=dev)[:, None].expand(T, 2)
        x = s.E[tok].float()
        rms = lambda x, w: (F.rms_norm(x.float(), (D,), eps=EPS) * w.float()).half()
        for m in s.layers:
            k, v = (
                torch.empty(KV, T, HD, dtype=torch.half, device=dev) for _ in range(2)
            )
            for a in range(0, T, chunk):
                h = rms(x[a : a + chunk], m.n1)
                k[:, a : a + chunk] = s.rope(
                    m.k(h).view(1, -1, KV, HD).transpose(1, 2), pos[None, a : a + chunk]
                )[0]
                v[:, a : a + chunk] = m.v(h).view(-1, KV, HD).transpose(0, 1)
            for a in range(0, T, chunk):
                h = rms(x[a : a + chunk], m.n1)
                q = s.rope(
                    m.q(h).view(1, -1, H, HD).transpose(1, 2), qpos[None, a : a + chunk]
                )[0]
                q = q.view(KV, H // KV, -1, HD)
                ok = nbr[a : a + chunk] >= 0
                nb = nbr[a : a + chunk].clamp(min=0).long()
                kk, vv = k[:, nb], v[:, nb]  # (KV,c,n,HD)
                with torch.autocast(
                    "cuda", enabled=False
                ):  # fp32 scores, as inside the fused kernel used in training
                    sc = (
                        torch.einsum("gjcd,gcnd->gjcn", q.float(), kk.float())
                        * HD**-0.5
                    )
                    p = (
                        sc.masked_fill(~ok[None, None], float("-inf"))
                        .softmax(-1)
                        .nan_to_num(0.0)
                    )
                    y = (
                        torch.einsum("gjcn,gcnd->gjcd", p, vv.float())
                        .reshape(H, -1, HD)
                        .transpose(0, 1)
                        .reshape(-1, D)
                    )
                x[a : a + chunk] += m.o(
                    y.half()
                ).float()  # in place: keys and values are already computed
            del k, v
            for a in range(0, T, chunk):
                h = rms(x[a : a + chunk], m.n2)
                x[a : a + chunk] += (
                    m.down(F.silu(m.gate(h)) * (m.up(h) / DS)).float() * DS
                )
        return torch.cat([s.head(x[a : a + chunk]) for a in range(0, T, chunk)])

    @torch.no_grad()
    def stream(s, tok, pos, qpos, chunk=2048):
        """window() with memory linear in a line instead of the instance: lines in order, every layer per line, each
        layer keeping the keys and values of its last WR+1 lines (a query on line L, the newline's on L+1, reaches
        lines L-WR..L only). The same per-token computation as window(), so the same logits."""
        assert not WIN1D
        rows = pos[:, 0]
        NL = int(rows[-1]) + 1
        starts = torch.searchsorted(
            rows.contiguous(), torch.arange(NL + 1, device=dev)
        ).tolist()  # first index per line
        grid = torch.full(
            (NL + 2, int(pos[:, 1].max()) + WCC + 2), -1, dtype=torch.int32, device=dev
        )
        grid[pos[:, 0], pos[:, 1]] = torch.arange(
            len(tok), dtype=torch.int32, device=dev
        )
        dr, dc = torch.meshgrid(
            torch.arange(-WR, WR + 1, device=dev),
            torch.arange(-WCC, WCC + 1, device=dev),
            indexing="ij",
        )
        rms = lambda x, w: (F.rms_norm(x.float(), (D,), eps=EPS) * w.float()).half()
        cache = [
            [] for _ in s.layers
        ]  # per layer: (keys, values) of the last WR+1 lines
        out = []
        for L in range(NL):
            a0, b0 = starts[L], starts[L + 1]
            c0 = starts[max(0, L - WR)]
            r, c = qpos[a0:b0, :1] + dr.flatten(), qpos[a0:b0, 1:] + dc.flatten()
            nb = grid[r.clamp(0, grid.shape[0] - 1), c.clamp(min=0)].masked_fill(
                (r < 0) | (r >= grid.shape[0]) | (c < 0), -1
            )
            nb = torch.where(nb <= torch.arange(a0, b0, device=dev)[:, None], nb, -1)
            ok = nb >= 0
            nb = nb.long() - c0
            assert bool(((nb[ok] >= 0) & (nb[ok] < b0 - c0)).all()), (
                "a key outside the cached lines"
            )
            nb = nb.clamp(min=0)
            x = s.E[tok[a0:b0]].float()
            for m, kv in zip(s.layers, cache):
                h = rms(x, m.n1)
                kv.append(
                    (
                        s.rope(
                            m.k(h).view(1, -1, KV, HD).transpose(1, 2), pos[None, a0:b0]
                        )[0],
                        m.v(h).view(-1, KV, HD).transpose(0, 1),
                    )
                )
                del kv[: -(WR + 1)]
                k, v = (
                    torch.cat([t[0] for t in kv], 1),
                    torch.cat([t[1] for t in kv], 1),
                )
                for a in range(0, b0 - a0, chunk):
                    hq = h[a : a + chunk]
                    q = s.rope(
                        m.q(hq).view(1, -1, H, HD).transpose(1, 2),
                        qpos[None, a0 + a : a0 + a + len(hq)],
                    )[0].view(KV, H // KV, -1, HD)
                    kk, vv = k[:, nb[a : a + chunk]], v[:, nb[a : a + chunk]]
                    with torch.autocast("cuda", enabled=False):
                        sc = (
                            torch.einsum("gjcd,gcnd->gjcn", q.float(), kk.float())
                            * HD**-0.5
                        )
                        p = (
                            sc.masked_fill(
                                ~ok[None, None, a : a + chunk], float("-inf")
                            )
                            .softmax(-1)
                            .nan_to_num(0.0)
                        )
                        y = (
                            torch.einsum("gjcn,gcnd->gjcd", p, vv.float())
                            .reshape(H, -1, HD)
                            .transpose(0, 1)
                            .reshape(-1, D)
                        )
                    x[a : a + chunk] += m.o(y.half()).float()
                h = rms(x, m.n2)
                x += m.down(F.silu(m.gate(h)) * (m.up(h) / DS)).float() * DS
            out.append(s.head(x))
        return torch.cat(out)


@torch.no_grad()
def evaluate(model, n, k, seed=None):
    """exact match (every predicted character right = greedy decoding with the given characters supplied) and the
    number of wrong characters, over k n-by-n instances"""
    rng, ok, wrong = random.Random(1000 + n if seed is None else seed), 0, 0
    for _ in range(k):
        tok, pos, qpos, tgt, lm = (
            x.to(dev) for x in tensors(*render(task.instance_fixed(rng, n, n)))
        )
        with torch.autocast("cuda", dtype=torch.float16):
            lg = (
                (model.stream if STREAM else model.window)(tok, pos, qpos)
                if MODE == "sys" and not NOWIN
                else model(tok[None], pos[None], qpos[None])[0]
            )
        bad = int(((lg.argmax(-1) != tgt) & lm).sum())
        ok += bad == 0
        wrong += bad
    return ok / k, wrong


if __name__ == "__main__":
    name = sys.argv[1]
    seed = int(os.environ.get("SEED", 0))
    torch.manual_seed(seed)
    rng = random.Random(seed)  # test instances: seed 1000+n
    model = QwenText().to(dev)
    ck = os.environ.get("CKPT")  # evaluate a trained run only: CKPT=runs/x.pt
    if ck:
        load_trained(model, ck)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"{MODE}: trainable {sum(p.numel() for p in params) / 1e6:.2f}M", flush=True)
    if (
        MODE == "sys" and not NOWIN
    ):  # the linear-time evaluator computes the same logits as the masked dense forward pass
        model.eval()
        tok, pos, qpos, _, _ = (
            x.to(dev)
            for x in tensors(*render(task.instance_fixed(random.Random(5), 6, 6)))
        )
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            print(
                "window vs dense: max |logit diff|",
                (
                    model.window(tok, pos, qpos).float()
                    - model(tok[None], pos[None], qpos[None])[0].float()
                )
                .abs()
                .max()
                .item(),
                flush=True,
            )
        if STREAM:  # stream() must give the logits window() gives
            tok, pos, qpos, _, _ = (
                x.to(dev)
                for x in tensors(*render(task.instance_fixed(random.Random(6), 30, 30)))
            )
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                ls, lw = (
                    model.stream(tok, pos, qpos).float(),
                    model.window(tok, pos, qpos).float(),
                )
            dmax, same = (
                (ls - lw).abs().max().item(),
                bool((ls.argmax(-1) == lw.argmax(-1)).all()),
            )
            print(
                "stream vs window: max |logit diff|",
                dmax,
                "same argmax",
                same,
                flush=True,
            )
            assert (
                dmax < 0.25 and same
            )  # fp16 noise; window vs dense differs by up to 0.2
        model.train()
    LR, BS, TRAIN_MAX = (
        float(os.environ.get("LR", 1e-3)),
        int(os.environ.get("BS", 8)),
        int(os.environ.get("TRAIN_MAX", 10)),
    )
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    scaler = torch.amp.GradScaler()
    log = open(f"results/{name}.jsonl", "w")
    t0 = time.time()
    for step in range(0 if ck else STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1, step / 100) * max(0.05, 1 - step / STEPS)
        tok, pos, qpos, tgt, lm = batch(
            [render(task.instance(rng, 1, TRAIN_MAX)) for _ in range(BS)]
        )
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(tok, pos, qpos)
        loss = F.cross_entropy(lg.float()[lm], tgt[lm])
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        if step % 250 == 0:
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
    ck or torch.save(
        {
            k: v
            for k, v in model.state_dict().items()
            if not k.endswith((".W", ".b", ".n1", ".n2")) and k not in ("nf", "E")
        },
        f"runs/{name}.pt",
    )
    model.eval()
    for n in [int(x) for x in os.environ.get("EVALS", "10,15,20,30,50,100").split(",")]:
        em, wrong = evaluate(model, n, int(os.environ.get("K", 16 if n <= 50 else 8)))
        r = dict(eval=n, em=em, wrong_chars=wrong)
        print(json.dumps(r), flush=True)
        log.write(json.dumps(r) + "\n")
        log.flush()
