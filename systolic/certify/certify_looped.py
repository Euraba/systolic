"""Sound certificate for the write-once looped CA (looped.py, MODE=ca): only blank interior cells are ever predicted, and a
blank cell's 3x3 neighbourhood is fixed except for its own and its neighbours' characters, which edges it touches, and the
states of the three cells it depends on (up-left, up, left). Those follow the wavefront (up-left is computed one loop
before up and left) and, once computed, the rule applied to values entering from outside the window, which are left
free (the cut values of patterns.cpp): a superset of the reachable set. Label each by the rule and check the model on
every one. If all pass, greedy looping is exact at every size: by induction on the loop, the true state at loop k is
reached, so every neighbourhood the model sees is in the set. Usage: python -m systolic.certify.certify_looped [results/looped_ca.pt]"""

import itertools, sys, torch
from systolic.certify import looped as L


def rule(up_dh, left_dv, eq):
    z = max(up_dh, left_dv, eq)
    return z - left_dv, z - up_dh


def superset():
    hs, hx, y = [], [], []
    for top, left, bottom, right in itertools.product(
        (0, 1), repeat=4
    ):  # center on row 1 / column 1 / row n / column m
        for a in itertools.product((0, 1), repeat=3):  # a_{i-1}, a_i, a_{i+1}
            for b in itertools.product((0, 1), repeat=3):
                x, s = [[0] * 3 for _ in range(3)], [[1] * 3 for _ in range(3)]
                for r, c in itertools.product(range(3), repeat=2):
                    i, j = r - 1, c - 1  # offsets from the center
                    if (i == 1 and bottom) or (j == 1 and right):
                        x[r][c], s[r][c] = 0, 0  # pad
                    elif i == -1 and top and j == -1 and left:
                        x[r][c], s[r][c] = 1, 2  # corner
                    elif i == -1 and top:
                        x[r][c], s[r][c] = 2 + b[c], 2  # top boundary row: b_j
                    elif j == -1 and left:
                        x[r][c], s[r][c] = 4 + a[r], 2  # left boundary column: a_i
                    else:
                        x[r][c] = 6 + 2 * a[r] + b[c]
                for d, f in itertools.product(
                    range(3), itertools.product((0, 1), repeat=4)
                ):  # loops before the center's turn, cut values
                    st = [row[:] for row in s]
                    eq = lambda r, c: int(a[r] == b[c])
                    ul = (
                        rule(f[0], f[1], eq(0, 0)) if st[0][0] == 1 else (0, 0)
                    )  # (dh, dv); boundary: 0, 0
                    if st[0][0] == 1 and d <= 1:
                        st[0][0] = 2 + 2 * ul[0] + ul[1]
                    if st[0][1] == 1 and d == 0:
                        up = rule(f[2], ul[1], eq(0, 1))
                        st[0][1] = 2 + 2 * up[0] + up[1]
                    if st[1][0] == 1 and d == 0:
                        lf = rule(ul[0], f[3], eq(1, 0))
                        st[1][0] = 2 + 2 * lf[0] + lf[1]
                    up, lf = st[0][1], st[1][0]
                    if up == 1 or lf == 1:
                        nxt = 1
                    else:
                        dh, dv = rule((up - 2) // 2, (lf - 2) % 2, eq(1, 1))
                        nxt = 2 + 2 * dh + dv
                    hs.append([v for row in st for v in row])
                    hx.append([v for row in x for v in row])
                    y.append(nxt)
    U = torch.unique(
        torch.cat([torch.tensor(hs), torch.tensor(hx), torch.tensor(y)[:, None]], 1),
        dim=0,
    )
    assert len(torch.unique(U[:, :18], dim=0)) == len(
        U
    )  # the rule is a function of the neighbourhood
    return U


@torch.no_grad()
def check(m, U):
    lg = m.head(m(m.st(U[:, :9].view(-1, 3, 3)), U[:, 9:18].view(-1, 3, 3)))[
        :, 1, 1
    ].double()
    y = U[:, 18]
    r = torch.arange(len(y))
    other = lg.clone()
    other[r, y] = -1e9
    return lg[r, y] - other.max(1).values


if __name__ == "__main__":
    assert L.MODE == "ca" and L.FREEZE
    m = L.Loop()
    m.load_state_dict(
        torch.load(sys.argv[1] if len(sys.argv) > 1 else "results/looped_ca.pt")
    )
    m.eval()
    U = superset()
    mg = check(m, U)
    bad = (mg <= 0).sum().item()
    print(
        f"sound superset: {len(U)} neighbourhoods of a blank cell; model right on {len(U) - bad}, min logit margin {mg.min():.3f}"
        + ("" if bad else " -> exact at every size")
    )
    if bad:
        print("first failures (states, inputs, label):", U[mg <= 0][:5].tolist())
