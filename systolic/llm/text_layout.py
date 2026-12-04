"""The plain-text scratchpad shared by qwen_text.py and text_small.py: one grid row per line, each cell its four fields as
characters ('.' = unused) and a space, one token per character. No Qwen dependency, so the from-scratch control runs
without the Qwen weights. MODE=std: 1D positions (sequence index)."""

import os, torch
from systolic.train import task, WC

MODE = os.environ.get("MODE", "sys")
CH = "0123456789. \n"  # field values 0..9, NULL (10) = '.', cell separator, line break
WCC = 5 * WC + 4  # column window in characters


def render(T):
    """task tokens -> (text, given): one line per grid row from the task's leftmost column on. Given (not predicted):
    the prompt cells, the padding before a line's first cell (the grid's shape) and the line break after a prompt row."""
    c0, rows = min(t[6] for t in T), {}
    for t in T:
        rows.setdefault(t[5], {})[t[6]] = t
    assert sorted(rows) == list(range(min(rows), max(rows) + 1)), (
        "grid rows must be consecutive lines"
    )
    text, given = "", []
    for r in sorted(rows):
        cells = rows[r]
        for c in range(c0, max(cells) + 1):
            t = cells.get(c)
            text += "".join(CH[v] for v in t[1:5]) + " " if t else "     "
            given += [c < min(cells) if t is None else t[0] in task.PROMPT] * 5
        text += "\n"
        given.append(all(t[0] in task.PROMPT for t in cells.values()))
    return text, given


def tensors(text, given):
    """-> token (alphabet index), position, query position (the next character's), target, loss mask; 1D tensors"""
    tok = torch.tensor([CH.index(ch) for ch in text])
    pos, r, c = [], 0, 0
    for ch in text:
        pos.append((r, c))
        r, c = (r + 1, 0) if ch == "\n" else (r, c + 1)
    pos = torch.tensor(pos)
    qpos = torch.cat([pos[1:], torch.tensor([[r, c]])])
    tgt = torch.cat([tok[1:], tok[:1]])
    lm = torch.tensor(given[1:] + [True]).logical_not()
    if MODE == "std":
        pos = qpos = torch.arange(len(tok))
    return tok, pos, qpos, tgt, lm
