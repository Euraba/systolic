"""Looped local transformer on LCS run as a cellular automaton: one loop is one beat of the systolic array (an
anti-diagonal wavefront, n+m-1 loops for an n x m grid, against n*m tokens for the scratchpad). Every loop applies the
same block: attention over the 3x3 neighbourhood (learned offset embeddings, no positions) and an MLP, re-reading the
input. A cell is blank until its left and upper neighbours are computed, then holds (dh, dv).
MODE: ca      = discrete state between loops (argmax, re-embedded), trained one loop at a time on true states;
      latent  = continuous state, backprop through all loops, a loss on every loop's state (step supervision);
      outcome = continuous state, a loss only on the last row's dh after the last loop (the answer: LCS = sum of dh);
            noisy   = latent plus state noise in training (the model must pull its own drift back).
FREEZE=0 (ca only): computed cells are re-predicted every loop too, so the model sees all 3x3 configurations.
Usage: MODE=ca python -m systolic.certify.looped   (CPU, a few minutes)"""

import os, random, time, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("THREADS", 4)))
torch.manual_seed(0)
MODE, STEPS, TM, D, H, B, NS = (
    os.environ.get("MODE", "ca"),
    int(os.environ.get("STEPS", 2000)),
    10,
    32,
    4,
    32,
    6,
)
FREEZE = (
    MODE == "ca" and os.environ.get("FREEZE", "1") == "1"
)  # ca: a computed cell is final (write-once, like a token)
# input classes: 0 pad, 1 corner, 2+b top row, 4+a left column, 6+2a+b interior; states: 0 pad, 1 blank, 2+2dh+dv


def instance(rng, n, m, G1, G2):
    """-> input classes, final states, loop at which each cell is computed (-1: fixed), LCS"""
    a, b = [rng.randrange(2) for _ in range(n)], [rng.randrange(2) for _ in range(m)]
    x, fin, t = (
        [[0] * G2 for _ in range(G1)],
        [[0] * G2 for _ in range(G1)],
        [[-1] * G2 for _ in range(G1)],
    )
    L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(m + 1):
            fin[i][j] = 2
            if i and j:
                L[i][j] = max(
                    L[i - 1][j], L[i][j - 1], L[i - 1][j - 1] + (a[i - 1] == b[j - 1])
                )
                x[i][j], t[i][j] = 6 + 2 * a[i - 1] + b[j - 1], i + j - 1
                fin[i][j] = 2 + 2 * (L[i][j] - L[i][j - 1]) + L[i][j] - L[i - 1][j]
            else:
                x[i][j] = 4 + a[i - 1] if i else 2 + b[j - 1] if j else 1
    return torch.tensor(x), torch.tensor(fin), torch.tensor(t), L[n][m]


def batch(rng, nb, G1, G2, n=None):
    z = [
        instance(rng, n or rng.randint(1, TM), n or rng.randint(1, TM), G1, G2)
        for _ in range(nb)
    ]
    return [torch.stack(c) for c in list(zip(*z))[:3]] + [
        torch.tensor([c[3] for c in z])
    ]


class Loop(nn.Module):
    def __init__(s):
        super().__init__()
        s.inp, s.st, s.head = nn.Embedding(10, D), nn.Embedding(NS, D), nn.Linear(D, NS)
        s.ok, s.ov = (
            nn.Parameter(torch.randn(9, D) * 0.3),
            nn.Parameter(torch.randn(9, D) * 0.3),
        )
        s.n1, s.n2, s.qkv, s.o = (
            nn.LayerNorm(D),
            nn.LayerNorm(D),
            nn.Linear(D, 3 * D),
            nn.Linear(D, D),
        )
        s.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(s, h, x):
        Bn, G1, G2, _ = h.shape
        q, k, v = s.qkv(s.n1(h + s.inp(x))).chunk(3, -1)
        nb = lambda z, off: (
            F.unfold(z.permute(0, 3, 1, 2), 3, padding=1)
            .view(Bn, D, 9, G1, G2)
            .permute(0, 3, 4, 2, 1)
            + off
        ).view(Bn, G1, G2, 9, H, D // H)
        w = (
            torch.einsum(
                "bijhd,bijohd->bijoh", q.view(Bn, G1, G2, H, D // H), nb(k, s.ok)
            )
            / (D // H) ** 0.5
        ).softmax(3)
        h = h + s.o(
            torch.einsum("bijoh,bijohd->bijhd", w, nb(v, s.ov)).reshape(Bn, G1, G2, D)
        )
        return h + s.mlp(s.n2(h))


def run(m, x, s0, fixed, K, h=None, s=None, noise=0.0, keep=False):
    """K loops from state s0 (or latent h / discrete s); fixed cells (pad, boundary) are reset every loop
    -> latent, discrete state (ca) or readout argmax, readouts"""
    h0 = m.st(s0)
    h, s, out = h0 if h is None else h, s0 if s is None else s, []
    for _ in range(K):
        h = torch.where(fixed[..., None], h0, m(h, x))
        if noise:
            h = h + noise * torch.randn_like(h)
        if MODE == "ca":
            p = m.head(h).argmax(-1)
            s = torch.where(fixed | (FREEZE & (s >= 2)), s, p)
            h = m.st(s)
        if keep:
            out.append(m.head(h))
    return h, s if MODE == "ca" else m.head(h).argmax(-1), out


def train(m):
    rng, opt = (
        random.Random(0),
        torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=0.0),
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, 3e-3, total_steps=STEPS, pct_start=0.05
    )
    for step in range(STEPS):
        x, fin, t, _ = batch(rng, B, TM + 2, TM + 2)
        fixed, inter = t < 0, t > 0
        Ki = t.flatten(1).max(1).values  # n + m - 1 per instance
        if (
            MODE == "ca"
        ):  # one loop from the true state at a random loop k (k = Ki: the fixed point)
            k = (torch.rand(B) * (Ki + 1)).long()[:, None, None]
            sk, sk1 = torch.where(t <= k, fin, 1), torch.where(t <= k + 1, fin, 1)
            sel = inter & (sk == 1) if FREEZE else inter
            loss = F.cross_entropy(m.head(m(m.st(sk), x))[sel], sk1[sel])
        else:
            K = int(Ki.max())
            _, _, out = run(
                m,
                x,
                torch.where(fixed, fin, 1),
                fixed,
                K,
                noise=0.3 * (MODE == "noisy"),
                keep=True,
            )
            if MODE == "outcome":  # marginal of dh on the last row
                n = (t.max(2).values > 0).sum(1)
                last = inter & (torch.arange(TM + 2)[None, :, None] == n[:, None, None])
                lp = out[-1].log_softmax(-1)
                lp = torch.stack(
                    [lp[..., 1:4].logsumexp(-1), lp[..., 4:6].logsumexp(-1)], -1
                )
                loss = F.nll_loss(lp[last], (fin[last] >= 4).long())
            else:
                loss = (
                    sum(
                        F.cross_entropy(
                            o[inter], torch.where(t <= k + 1, fin, 1)[inter]
                        )
                        for k, o in enumerate(out)
                    )
                    / K
                )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == STEPS - 1:
            print(f"step {step} loss {loss.item():.4f}", flush=True)


@torch.no_grad()
def evaluate(m, N, nb, twice=True):
    x, fin, t, L = batch(random.Random(1000 + N), nb, N + 2, N + 2, n=N)
    res, ch = [], 8 if N <= 64 else 1
    for c in range(0, nb, ch):
        sl = slice(c, c + ch)
        fixed = t[sl] < 0
        h, p, _ = run(m, x[sl], torch.where(fixed, fin[sl], 1), fixed, 2 * N - 1)
        r = [p]
        if twice:  # as many loops again: does the computed grid stay put?
            r.append(
                run(
                    m, x[sl], torch.where(fixed, fin[sl], 1), fixed, 2 * N - 1, h=h, s=p
                )[1]
            )
        res.append(r)
    out = []
    for p in [torch.cat(z) for z in zip(*res)]:
        inter, dh = t > 0, (p >= 4).long()[:, N, 1 : N + 1]
        out.append(
            f"cell err {(p != fin)[inter].float().mean():.2e}, last-row dh err {(dh != (fin[:, N, 1 : N + 1] >= 4).long()).float().mean():.2e}, "
            f"LCS exact {(dh.sum(1) == L).sum()}/{nb}"
        )
    print(
        f"{MODE}{'' if FREEZE or MODE != 'ca' else '-nofreeze'} n = m = {N:3d} ({2 * N - 1} loops): "
        + out[0]
        + (f" | after {2 * (2 * N - 1)} loops: " + out[1] if twice else ""),
        flush=True,
    )


@torch.no_grad()
def certify(m):
    """every 3x3 neighbourhood (state, input) of an interior cell on true trajectories -> next state; check the model on each"""

    def hoods(x, fin, t):
        K = int(t.max())
        S = torch.stack(
            [torch.where(t <= k, fin, 1) for k in range(K + 1)]
        )  # (K+1, B, G, G)
        nx = lambda z: (
            F.unfold(z.float().flatten(0, -3)[:, None], 3, padding=1)
            .transpose(1, 2)
            .long()
        )  # (*, G*G, 9)
        hs, hx = nx(S), nx(x.expand(K + 1, *x.shape))
        nxt = (
            torch.stack([torch.where(t <= k + 1, fin, 1) for k in range(K + 1)])
            .flatten(0, 1)
            .flatten(1)
        )
        inter = (t > 0).expand(K + 1, *t.shape).flatten(0, 1).flatten(1) & (
            (hs[..., 4] == 1) if FREEZE else True
        )
        return torch.unique(torch.cat([hs, hx, nxt[..., None]], -1)[inter], dim=0)

    rng, sets = random.Random(7), []
    for _ in range(80):
        sets.append(hoods(*batch(rng, 250, TM + 2, TM + 2)[:3]))
    U = torch.unique(torch.cat(sets), dim=0)
    longU = torch.unique(
        torch.cat(
            [
                hoods(*batch(random.Random(9 + r), 2, 66, 66, n=64)[:3])
                for r in range(10)
            ]
        ),
        dim=0,
    )
    n0, U = len(U), torch.unique(torch.cat([U, longU]), dim=0)
    new, keys = len(U) - n0, torch.unique(U[:, :18], dim=0)
    lg = m.head(m(m.st(U[:, :9].view(-1, 3, 3)), U[:, 9:18].view(-1, 3, 3)))[:, 1, 1]
    y = U[:, 18]
    other = lg.clone()
    other[torch.arange(len(y)), y] = -1e9
    margin = lg[torch.arange(len(y)), y] - other.max(1).values
    print(
        f"certificate: {n0} neighbourhoods (20k instances, training range); 64x64 instances add {new}; {len(U) - len(keys)} conflicts; "
        f"model right on {(margin > 0).sum()}/{len(U)}, min logit margin {margin.min():.2f}",
        flush=True,
    )


if __name__ == "__main__":
    m = Loop()
    print(f"{MODE}: {sum(p.numel() for p in m.parameters())} parameters", flush=True)
    t0 = time.time()
    train(m)
    print(f"trained in {time.time() - t0:.0f} s", flush=True)
    os.makedirs("results", exist_ok=True)
    torch.save(
        m.state_dict(),
        f"results/looped_{MODE}{'' if FREEZE or MODE != 'ca' else '_nofreeze'}.pt",
    )
    for N, nb in [(10, 16), (16, 16), (32, 8), (64, 8), (128, 4)]:
        evaluate(m, N, nb)
    evaluate(m, 256, 2, twice=False)
    if MODE == "ca":
        certify(m)
