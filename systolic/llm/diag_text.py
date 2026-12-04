"""Where does a qwen_text.py model go wrong? Window evaluator vs dense forward on n-by-n products, and every wrong
character with its (line, column), cell and field. Usage: CKPT=runs/qtext.pt python -m systolic.llm.diag_text 20 3"""

import os, sys, random, torch
from systolic.llm.qwen_sys import load_trained
from systolic.llm.qwen_text import QwenText, render, tensors, task, dev, CH

n, k = int(sys.argv[1]), int(sys.argv[2])
model = QwenText().to(dev).eval()
load_trained(model, os.environ["CKPT"])
rng = random.Random(1000 + n)
for _ in range(k):
    text, given = render(task.instance_fixed(rng, n, n))
    tok, pos, qpos, tgt, lm = (x.to(dev) for x in tensors(text, given))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        lw = model.window(tok, pos, qpos).float()
        ld = model(tok[None], pos[None], qpos[None])[0].float()
    for name, lg in (("window", lw), ("dense", ld)):
        bad = ((lg.argmax(-1) != tgt) & lm).nonzero().flatten().tolist()
        print(
            f"{name}: {len(bad)} wrong of {int(lm.sum())}",
            [
                (
                    *qpos[i].tolist(),
                    divmod(int(qpos[i, 1]), 5),
                    CH[tgt[i]],
                    CH[lg[i].argmax()],
                )
                for i in bad[:12]
            ],
        )
    print("max |window - dense| logit", (lw - ld).abs().max().item(), flush=True)
