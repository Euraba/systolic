"""Retrofit a pretrained LLM (Qwen2.5-0.5B, frozen, LoRA on attention and MLP) with the systolic-scratchpad recipe, vs
the same LLM fine-tuned the standard way on the same scratchpad (its own 1D RoPE over the sequence, causal attention).
MODE=sys: Qwen's rotary pairs keep their frequencies; even pairs rotate with the row, odd pairs with the column; queries
at the predicted token's position; window |drow|<=WR, |dcol|<=WC.   MODE=std: native 1D RoPE, causal, own positions.
Input/output: the field embeddings and heads of train.py (new, trained). Usage: MODE=sys STEPS=3000 python -m systolic.llm.qwen_sys name"""

import os, sys, json, time, random, glob, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file
from systolic import (
    train,
)  # batch(), task, TYPES/FIELDS/NULL, WR/WC; train.py's model is not used
from systolic.train import batch, task, TYPES, NULL, WR, WC

MODE, STEPS, R = (
    os.environ.get("MODE", "sys"),
    int(os.environ.get("STEPS", 3000)),
    int(os.environ.get("RANK", 16)),
)


def hub_snapshot(
    m,
):  # QWEN = a local snapshot directory, or a Hugging Face model id already in the local HF cache
    if os.path.isdir(m):
        return m
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub"
    )
    snaps = sorted(
        glob.glob(
            os.path.join(hub, "models--" + m.replace("/", "--"), "snapshots", "*")
        )
    )
    if not snaps:
        sys.exit(
            f"QWEN={m}: not a directory and not in the HF cache {hub}; run `huggingface-cli download {m}` or set QWEN=<snapshot dir>"
        )
    ref = os.path.join(
        hub, "models--" + m.replace("/", "--"), "refs", "main"
    )  # the snapshot the cache marks as current
    if os.path.exists(ref):
        cur = [d for d in snaps if os.path.basename(d) == open(ref).read().strip()]
        if cur:
            return cur[0]
    return snaps[-1]


def load_trained(model, ck):
    """Load a run's trained parameters (LoRA and the like) over the frozen Qwen weights. strict=False because the frozen
    weights are not in the checkpoint, so check by hand that every key matched and every trainable parameter was loaded:
    otherwise a renamed key would leave base Qwen in place without an error."""
    sd = torch.load(ck, map_location=dev)
    r = model.load_state_dict(sd, strict=False)
    lost = [n for n, p in model.named_parameters() if p.requires_grad and n not in sd]
    if not sd or r.unexpected_keys or lost:
        sys.exit(
            f"{ck} does not match this model: {len(sd)} keys, unexpected {r.unexpected_keys[:5]}, trainable not loaded {lost[:5]}. "
            "Check MODE, RANK and QWEN against the run that wrote it."
        )


QWEN = hub_snapshot(os.environ.get("QWEN", "Qwen/Qwen2.5-0.5B"))
cfg = json.load(open(f"{QWEN}/config.json"))
D, L, H, KV = (
    cfg["hidden_size"],
    cfg["num_hidden_layers"],
    cfg["num_attention_heads"],
    cfg["num_key_value_heads"],
)
HD, EPS, THETA = D // H, cfg["rms_norm_eps"], cfg["rope_theta"]
dev, PAD_T = os.environ.get("DEV", "cuda"), len(TYPES)


class LoRA(nn.Module):  # frozen W (fp16) + trainable low-rank update
    def __init__(s, W, b=None):
        super().__init__()
        s.register_buffer("W", W.half())
        s.register_buffer("b", None if b is None else b.half())
        s.A = nn.Parameter(torch.randn(R, W.shape[1]) * W.shape[1] ** -0.5)
        s.B = nn.Parameter(torch.zeros(W.shape[0], R))

    def forward(s, x):
        return F.linear(x, s.W, s.b) + F.linear(
            F.linear(x, s.A.to(x.dtype)), s.B.to(x.dtype)
        )


class QwenSys(nn.Module):
    def __init__(s):
        super().__init__()
        w = {}
        for f in glob.glob(f"{QWEN}/*.safetensors"):
            w.update(load_file(f))
        w = {k.removeprefix("model."): v for k, v in w.items()}
        s.layers = nn.ModuleList()
        for i in range(L):
            p = f"layers.{i}."
            m = nn.Module()
            for n in ("q", "k", "v"):
                setattr(
                    m,
                    n,
                    LoRA(
                        w[p + f"self_attn.{n}_proj.weight"],
                        w.get(p + f"self_attn.{n}_proj.bias"),
                    ),
                )  # Llama-style models: no bias
            m.o = LoRA(w[p + "self_attn.o_proj.weight"])
            for n in ("gate", "up", "down"):
                setattr(m, n, LoRA(w[p + f"mlp.{n}_proj.weight"]))
            m.register_buffer("n1", w[p + "input_layernorm.weight"].half())
            m.register_buffer("n2", w[p + "post_attention_layernorm.weight"].half())
            s.layers.append(m)
        s.register_buffer("nf", w["norm.weight"].half())
        s.type_emb, s.next_emb = nn.Embedding(PAD_T + 1, D), nn.Embedding(PAD_T + 1, D)
        s.field_emb = nn.ModuleList(nn.Embedding(NULL + 1, D) for _ in range(4))
        for e in [s.type_emb, s.next_emb, *s.field_emb]:
            nn.init.normal_(e.weight, std=0.02)
        s.heads = nn.ModuleList(nn.Linear(D, NULL + 1) for _ in range(4))
        s.register_buffer(
            "inv", THETA ** (-torch.arange(0, HD, 2).float() / HD)
        )  # (HD/2,) Qwen's pair frequencies

    def rope(
        s, x, pos
    ):  # x (B,h,L,HD); pos (B,L,2) for sys (pair i: row if i even else col), (B,L) for std
        if MODE == "sys":
            p = torch.where(
                torch.arange(HD // 2, device=x.device) % 2 == 0,
                pos[..., 0:1].float(),
                pos[..., 1:2].float(),
            )
        else:
            p = pos[..., None].float()
        ang = (p * s.inv)[:, None]  # (B,1,L,HD/2)
        c, sn = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
        x1, x2 = x[..., : HD // 2], x[..., HD // 2 :]
        return x * c.to(x.dtype) + torch.cat([-x2, x1], -1) * sn.to(x.dtype)

    def forward(s, f, pos, nxt_t, nxt_p):
        B, T = f.shape[:2]
        x = (
            s.type_emb(f[..., 0])
            + s.next_emb(nxt_t)
            + sum(e(f[..., k + 1]) for k, e in enumerate(s.field_emb))
        ).float()
        causal = torch.ones(T, T, dtype=torch.bool, device=f.device).tril()
        if MODE == "sys":
            mask = ((nxt_p[:, :, None, 0] - pos[:, None, :, 0]).abs() <= WR) & (
                (nxt_p[:, :, None, 1] - pos[:, None, :, 1]).abs() <= WC
            )
            mask = (mask & causal)[:, None]
            qpos, kpos = nxt_p, pos
        else:
            mask = None
            idx = torch.arange(T, device=f.device).expand(B, T)
            qpos = kpos = idx
        rms = lambda x, w: (F.rms_norm(x.float(), (D,), eps=EPS) * w.float()).half()
        for m in s.layers:
            h = rms(x, m.n1)
            q = m.q(h).view(B, T, H, HD).transpose(1, 2)
            k = m.k(h).view(B, T, KV, HD).transpose(1, 2)
            v = m.v(h).view(B, T, KV, HD).transpose(1, 2)
            q, k = s.rope(q, qpos), s.rope(k, kpos)
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=mask is None, enable_gqa=True
            )
            x = x + m.o(y.transpose(1, 2).reshape(B, T, D)).float()
            h = rms(x, m.n2)
            x = x + m.down(F.silu(m.gate(h)) * m.up(h)).float()
        x = rms(x, s.nf).float()
        return torch.stack([hd(x) for hd in s.heads], 2)


@torch.no_grad()
def evaluate(model, n, k):
    rng, ok = random.Random(1000 + n), 0
    for _ in range(k):
        f, pos, nt, np_, tgt, lm = batch([task.instance_fixed(rng, n, n)])
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(f, pos, nt, np_)
        ok += int(((lg.argmax(-1) == tgt) | ~lm).all())
    return ok / k


if __name__ == "__main__":
    name = sys.argv[1]
    torch.manual_seed(0)
    rng = random.Random(0)
    model = QwenSys().to(dev)
    ck = os.environ.get("CKPT")  # evaluate a trained run only: CKPT=runs/x.pt
    if ck:
        load_trained(model, ck)
    params = [p for p in model.parameters() if p.requires_grad]
    print(
        f"{MODE}: trainable {sum(p.numel() for p in params) / 1e6:.2f}M of {sum(p.numel() for p in model.parameters()) / 1e6 + sum(b.numel() for b in model.buffers()) / 1e6:.0f}M",
        flush=True,
    )
    opt = torch.optim.AdamW(
        params, lr=float(os.environ.get("LR", 1e-3)), weight_decay=0.0
    )
    scaler = torch.amp.GradScaler()
    log = open(f"results/{name}.jsonl", "w")
    t0 = time.time()
    BS, TRAIN_MAX = int(os.environ.get("BS", 16)), int(os.environ.get("TRAIN_MAX", 10))
    for step in range(0 if ck else STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = (
                float(os.environ.get("LR", 1e-3))
                * min(1, step / 100)
                * max(0.05, 1 - step / STEPS)
            )
        f, pos, nt, np_, tgt, lm = batch(
            [task.instance(rng, 1, TRAIN_MAX) for _ in range(BS)]
        )
        if MODE == "std":
            pass  # positions are replaced by sequence indices inside forward
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(f, pos, nt, np_)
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
                em10=evaluate(model, 10, 4),
                em20=evaluate(model, 20, 4),
            )
            model.train()
            print(json.dumps(r), flush=True)
            log.write(json.dumps(r) + "\n")
            log.flush()
    ck or torch.save(
        {
            k: v
            for k, v in model.state_dict().items()
            if not k.endswith((".W", ".b", ".n1", ".n2")) and k != "nf"
        },
        f"runs/{name}.pt",
    )
    model.eval()
    for n in [
        int(x) for x in os.environ.get("EVALS", "10,15,20,30,50,75,100").split(",")
    ]:
        r = dict(
            eval=n,
            em=evaluate(model, n, int(os.environ.get("K", 16 if n <= 50 else 4))),
        )
        print(json.dumps(r), flush=True)
        log.write(json.dumps(r) + "\n")
        log.flush()
