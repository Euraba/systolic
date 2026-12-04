"""Settings sidecars for checkpoints. The model's shape and behaviour come from environment variables (TASK, D, NL, WIN,
NOTYPE, ...) read when systolic.train is imported, and a .pt file stores only weights. A checkpoint loaded under the wrong
settings can still load and then fail without an error. So train.py writes runs/<name>.json next to runs/<name>.pt, the
released checkpoints have theirs in configs/, and apply() runs before systolic.train reads the environment. For every
.pt argument on the command line it finds the sidecar, sets each variable that is unset, and stops with a message on any
variable that is set to a different value."""

import os, sys, json

KEYS = (
    "TASK",
    "PROG",
    "LOCAL",
    "WIN",
    "D",
    "NL",
    "NH",
    "NOTYPE",
    "POS1D",
    "QOWN",
    "ROPE",
    "POSABS",
    "SSMAX",
    "ARCH",
    "HID",
)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sidecar(ckpt):
    """runs/x.pt -> runs/x.json if it exists, else configs/x.json in the repository, else None."""
    stem = ckpt[:-3]
    for p in (
        stem + ".json",
        os.path.join(ROOT, "configs", os.path.basename(stem) + ".json"),
    ):
        if os.path.exists(p):
            return p
    return None


def apply(argv=None):
    for a in sys.argv[1:] if argv is None else argv:
        if not a.endswith(".pt"):
            continue
        p = sidecar(a)
        if p is None:
            print(
                f"note: no settings file for {a}. Set its training variables by hand (see docs/EXPERIMENTS.md).",
                file=sys.stderr,
            )
            continue
        with open(p) as fh:
            cfg = json.load(fh)
        bad = [
            f"{k}={os.environ[k]} (trained with {k}={v})"
            for k, v in cfg.items()
            if k in os.environ and os.environ[k] != str(v)
        ]
        if bad:
            sys.exit(
                f"{a} was trained with different settings ({p}):\n  "
                + "\n  ".join(bad)
                + "\nUnset these variables or set them to the trained values."
            )
        for k, v in cfg.items():
            os.environ[k] = str(v)


def write(path, cfg):
    with open(path, "w") as fh:
        json.dump({k: str(v) for k, v in cfg.items() if k in KEYS}, fh, indent=2)
        fh.write("\n")
