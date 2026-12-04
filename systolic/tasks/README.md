# Tasks

Each file is one scratchpad layout and its generator. `TASK=<file name without .py>` selects it in `systolic.train`,
`systolic.evalgrid` and the analysis scripts. `python -m systolic.tasks.<name>` runs the file's self-check (all but
`data_q`, which reuses `data`'s layout).

| file | `TASK=` | task and layout | window (rows, cols) |
|---|---|---|---|
| `data.py` | `data` (default) | multiplication, shift-and-add with a carry-save accumulator | 1, 2 |
| `data_q.py` | `data_q` | multiplication as `data`, with a skewed training length mix (`Q`, `QN`), for the exposure test | 1, 2 |
| `mulrc.py` | `mulrc` | multiplication, schoolbook with a ripple-carry accumulator (layout ablation) | 1, 1 |
| `mul1d.py` | `mul1d` | multiplication with both operands in one prompt row, moved into place by the model | 1, 2 |
| `add.py` | `add` | multi-operand addition (k numbers of up to N digits), carry-save accumulator | 2, 1 |
| `div.py` | `div` | binary restoring long division, quotient and remainder | 1, 2 |
| `lcs.py` | `lcs` | LCS length of two binary strings, difference DP plus a binary counter | 1, 2 |
| `lcs_dec.py` | `lcs_dec` | as `lcs`, with a decimal counter (the earlier layout, kept for the coverage failure) | 1, 2 |
| `lcsz.py` | `lcsz` | as `lcs`, with a given zero token at column 0 of every counter row (used by the certificate) | 1, 2 |
| `sortt.py` | `sortt` | sorting digits by odd-even transposition | 1, 1 |
| `b2d.py` | `b2d` | binary to decimal, generic space-time layout of a linear systolic array | 1, 1 |
| `loops.py` | `loops` | layouts compiled from loop code (`PROG=mul\|b2d\|d2b\|bsort`) | from the compiler |
| `multi.py` | `multi` | all five main tasks in one model with one generic window (`EVAL_TASK` picks the test task) | 2, 2 |

The window column is the task's own `WINDOW` (default 1, 2), which `WIN=r,c` overrides. `systolic.analysis.stencil`
reads a sufficient window off training-length instances with no model.
