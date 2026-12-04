"""Certificate for the autoregressive scratchpad model (docs/CERTIFY.md, C3-C4). A one-layer windowed model's prediction for
token t is a function of pattern(t) = (token t-1, the earlier tokens at the 8 offsets of the 3x3 window around t): the
keys are input embeddings, the query is token t-1's, scores depend on the offsets only (C1a; with NOTYPE=1 the model is
told nothing about token t but its position, so the target's type, part of the stored pattern, is not an input).
patterns.cpp writes a sound superset S of the reachable patterns with their labels (results/lcs_patterns.bin). This
script shows the model every pattern as decoding would: the present neighbours as keys at their offsets, the previous
token as the query, outside the window (if it is also a neighbour the real sequence has it as that key, with the same
content, so the logits are the same), and checks argmax = label with the logit margin. All right => greedy decoding is
exact at every length: by induction on t the prefix is right, so pattern(t) is reachable, so in S, so token t is right.
Target at (P, P): P = 0 is the relative computation (angle = offset x frequency; what REL=1 evalgrid.py computes);
larger P measure the float32 drift of absolute positions.
Usage: TASK=lcsz python -m systolic.certify.certify_ar runs/lcsz1l.pt   (env defaults: TASK=lcs NL=1 D=128 NH=8 WIN=1,1 NOTYPE=1 DEV=cpu;
lcsz = lcs.py with a given zero token at column 0 of the counter rows, so every rule input is on an occupied slot)"""

import os, sys
from systolic import ckptcfg

ckptcfg.apply()  # the checkpoint's own settings first, then the defaults below for anything unset
for k, v in dict(
    TASK="lcs", NL="1", D="128", NH="8", WIN="1,1", NOTYPE="1", DEV="cpu", LOCAL="1"
).items():
    os.environ.setdefault(k, v)
import numpy as np, torch
from systolic import train
from systolic.train import Model, TYPES, FIELDS, NULL, PAD_T

OFFS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]


def load(path=f"results/{os.environ['TASK']}_patterns.bin"):
    rec = np.fromfile(path, dtype=np.uint8).reshape(-1, 52).astype(np.int64)
    rec[rec == 255] = -1  # absent
    return (
        rec[:, 0:5],
        rec[:, 5],
        rec[:, 6:46].reshape(-1, 8, 5),
        rec[:, 46:51],
        rec[:, 51],
    )  # prev, target type, nbrs, label, seen


def tensors(prev, tty, nbrs, P, far=50):
    """the pattern as a 9-token sequence (pads, neighbours, previous token) -> f, pos, nxt_t, nxt_p as train.py uses them"""
    N = len(prev)
    f = np.full((N, 9, 5), NULL, dtype=np.int64)
    f[:, :, 0] = PAD_T
    pos = np.full(
        (N, 9, 2), P - 100, dtype=np.int64
    )  # pads sit far outside every window
    for i in range(N):
        toks = [(nbrs[i, s], OFFS[s]) for s in range(8) if nbrs[i, s, 0] >= 0]
        assert toks, "a target with no key in its window"
        for j, (tok, (dr, dc)) in enumerate(toks):
            f[i, 8 - len(toks) + j], pos[i, 8 - len(toks) + j] = tok, (P + dr, P + dc)
        f[i, 8], pos[i, 8] = (
            prev[i],
            (P, P - far),
        )  # the query: the previous token, outside the window
    nxt_t = np.full((N, 9), PAD_T, dtype=np.int64)
    nxt_t[:, 8] = tty
    nxt_p = pos.copy()
    nxt_p[:, 8] = (
        P,
        P,
    )  # the last token predicts the target; the others attend to themselves
    return [torch.tensor(x) for x in (f, pos, nxt_t, nxt_p)]


@torch.no_grad()
def margins(model, f, pos, nxt_t, nxt_p, tty, label, bs=1024):
    """min over the target's fields of (logit of the label - best other logit)"""
    lg = torch.cat(
        [
            model(f[a : a + bs], pos[a : a + bs], nxt_t[a : a + bs], nxt_p[a : a + bs])[
                :, -1
            ]
            for a in range(0, len(f), bs)
        ]
    ).double()
    counted = torch.zeros(len(f), 4, dtype=torch.bool)
    for ty, fl in FIELDS.items():
        for k in fl:
            counted[torch.tensor(tty) == TYPES[ty], k - 1] = True
    y = torch.tensor(label[:, 1:5]).clamp(min=0)
    ly = lg.gather(2, y[..., None])[..., 0]
    other = lg.scatter(2, y[..., None], -1e9).amax(2)
    return (ly - other).masked_fill(~counted, float("inf")).amin(1)


if __name__ == "__main__":
    assert train.NOTYPE and train.NL == 1 and (train.WR, train.WC) == (1, 1), (
        "the pattern is for a one-layer 3x3 model not told the next type"
    )
    prev, tty, nbrs, label, seen = load()
    N = len(prev)
    assert (label[:, 0] == tty).all()
    key = np.concatenate(
        [prev, nbrs.reshape(N, -1)], 1
    )  # what the model is given: no target type
    u, inv = np.unique(key, axis=0, return_inverse=True)
    amb = sum(
        len(np.unique(label[inv.ravel() == g], axis=0)) > 1 for g in range(len(u))
    )
    names = {v: k for k, v in TYPES.items()}
    print(
        f"{N} patterns in the sound superset ({seen.sum()} seen on real instances); without the target type "
        f"{len(u)} distinct, {amb} with two labels; targets: "
        + ", ".join(f"{names[t]} {int((tty == t).sum())}" for t in np.unique(tty))
    )
    model = Model().eval()
    model.load_state_dict(
        torch.load(
            sys.argv[1] if len(sys.argv) > 1 else "runs/lcs1l.pt", map_location="cpu"
        )
    )
    for P in [
        int(x) for x in os.environ.get("P", "0,10,1000,10000,100000,1000000").split(",")
    ]:
        for dt in (torch.float64, torch.float32):
            m = margins(model.to(dt), *tensors(prev, tty, nbrs, P), tty, label)
            if dt == torch.float64:
                m64 = m
            bad = int((m <= 0).sum())
            print(
                f"target at ({P}, {P}) {str(dt)[6:]}: right on {N - bad} of {N}, min margin {m.min():.3f}"
                + "".join(
                    f", {names[t]} {m[torch.tensor(tty == t)].min():.2f}"
                    for t in np.unique(tty)
                )
                + (
                    f"; unseen-only min {m[torch.tensor(seen == 0)].min():.2f}"
                    if (seen == 0).any()
                    else ""
                )
                + ("" if bad else " -> exact at every length" if P == 0 else "")
                + (
                    ""
                    if dt == torch.float64
                    else f"; fp32 - fp64 margin: max |diff| {(m - m64).abs().max():.2e}"
                )
            )
            if bad:
                i = (m <= 0).nonzero()[:3, 0].tolist()
                print(
                    "  failures (prev, target type, label):",
                    [(prev[j].tolist(), int(tty[j]), label[j].tolist()) for j in i],
                )
