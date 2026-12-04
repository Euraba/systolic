"""Layouts compiled from loop code. A task is a doubly nested loop over digit arrays (programs below); a tracer runs it
and records, for every iteration point (j, i) (outer index j; statements before / after the inner loop at i = -1 / n),
the values it writes and the point that last wrote each value it reads. Point (j, i) becomes grid cell (j + 1, i), so
the loop's execution order is the raster order and every dependency points back in it; the window is the largest
offset. Inputs are pipelined (broadcast elimination, as in systolic arrays): an element read at several points is
carried by each and read from the previous one, the first reader reads it one chain step back (the array's own
dependency offset if it is also written, else (0, 1)), and if that cell is below the prompt row a diagonal conveyor of
copy cells (offset (-1, -1)) brings it down from row 0. Nothing in the layout is chosen per task.
Usage: PROG=<mul|b2d|d2b|bsort> TASK=loops python -m systolic.train name      (python -m systolic.tasks.loops: self-check of every program)"""

import os, random

NULL = 10


class Tracer:
    def __init__(s):
        object.__setattr__(
            s, "_st", dict(j=-1, i=0, n=None, cells={}, deps=[], last={}, vals={})
        )

    def outer(s, m):
        for j in range(m):
            s._st.update(j=j, i=-1)
            yield j

    def inner(s, n):
        for i in range(n):
            s._st["i"] = i
            yield i
        s._st.update(i=n, n=n)

    def _read(s, key, val, given):
        st = s._st
        p = (st["j"], st["i"])
        src = st["last"].get(key, ("in", key) if given else None)
        if src is not None and src != p:
            st["deps"].append((p, key, src))
        return val

    def _write(s, key, val):
        st = s._st
        p = (st["j"], st["i"])
        assert st["j"] >= 0 and 0 <= val < NULL, (key, val)
        st["cells"].setdefault(p, {})[key[0]] = val
        st["last"][key] = p

    def __getattr__(s, name):  # scalars: T.c = 0; v = T.c
        return s._read((name,), s._st["vals"][name], False)

    def __setattr__(s, name, val):
        s._st["vals"][name] = val
        s._write((name,), val)

    def array(s, name, vals, given=True):
        return Arr(s, name, vals, given)


class Arr:
    def __init__(s, T, name, vals, given):
        s.T, s.name, s.v, s.given = T, name, list(vals), given

    def __getitem__(s, k):
        return s.T._read((s.name, k), s.v[k], s.given)

    def __setitem__(s, k, x):
        s.v[k] = x
        s.T._write((s.name, k), x)

    def __len__(s):
        return len(s.v)


# ---- programs: digit arrays in, digit arrays out; loops via T.outer / T.inner, scalars as T.<name> ----
def mul(T, a, b):  # schoolbook a*b, digits least significant first
    n, m = len(a), len(b)
    a, b, r = T.array("a", a), T.array("b", b), T.array("r", [0] * (n + m), given=False)
    for j in T.outer(m):
        T.c = 0
        for i in T.inner(n):
            v = r[i + j] + a[i] * b[j] + T.c
            r[i + j] = v % 10
            T.c = v // 10
        r[n + j] = T.c
    return r.v


def b2d(
    T, bits
):  # binary (most significant bit first) to decimal (least significant digit first): d = 2d + bit
    N = len(bits)
    bits, d = T.array("x", bits), T.array("d", [0] * N, given=False)
    for t in T.outer(N):
        T.c = bits[t]
        for i in T.inner(N):
            v = 2 * d[i] + T.c
            d[i] = v % 10
            T.c = v // 10
    return d.v


def d2b(
    T, x
):  # decimal (most significant digit first) to binary (least significant bit first): halve, keep the rest
    n, out = len(x), []
    x = T.array("x", x)
    for t in T.outer((10**n).bit_length()):
        T.c = 0
        for i in T.inner(n):
            v = 10 * T.c + x[i]
            x[i] = v // 2
            T.c = v % 2
        T.o = T.c
        out.append(T.c)
    return out


def bsort(
    T, x
):  # bubble sort of digits: pass t carries the running maximum to the right
    n = len(x)
    x = T.array("x", x)
    for t in T.outer(n):
        T.m = x[0]
        for i in T.inner(n - 1):
            v = x[i + 1]
            x[i] = min(T.m, v)
            T.m = max(T.m, v)
        x[n - 1] = T.m
    return x.v


PROGS = {"mul": mul, "b2d": b2d, "d2b": d2b, "bsort": bsort}


def sample(prog, rng, n, m):
    lead = lambda k, base: (
        [rng.randint(1, base - 1)] + [rng.randint(0, base - 1) for _ in range(k - 1)]
    )
    if prog == "mul":
        return lead(n, 10)[::-1], lead(m, 10)[::-1]
    if prog == "bsort":
        return ([rng.randint(0, 9) for _ in range(n)],)
    return (lead(n, 2),) if prog == "b2d" else (lead(n, 10),)


def value(prog, args):
    if prog == "mul":
        return sum(d * 10**k for k, d in enumerate(args[0])) * sum(
            d * 10**k for k, d in enumerate(args[1])
        )
    return int("".join(map(str, args[0])), 2 if prog == "b2d" else 10)


# ---- the compiler ----
TYPES = {
    "P": 0,
    "Q": 1,
    "C": 2,
    "D": 3,
    "S": 4,
    "X": 5,
    "E": 6,
}  # prompt / copy cells per input; row start, body, row end
PROMPT_T, COPY_T = "PQ", "CD"


def compile_trace(st, plan=None):
    """tracer state -> cells {(row, col): (type, {name: value})}, dependency edges [(cell, source cell)], plan: the
    inputs, which are pipelined, and each one's chain step (taken from a 4x4 instance, so that small ones match)"""
    cells, n = (
        {
            p: ("S" if p[1] < 0 else "E" if p[1] == st["n"] else "X", dict(v))
            for p, v in st["cells"].items()
        },
        st["n"],
    )
    edges, readers, own = [], {}, {}
    for p, key, src in st["deps"]:
        if src[0] == "in":
            readers.setdefault(key, []).append(p)
        else:
            edges.append((p, src))
            own.setdefault(key[0], set()).add((p[0] - src[0], p[1] - src[1]))
    if plan is None:
        chain = {}
        for key, ps in readers.items():
            ps = sorted(set(ps))
            for a, b in zip(ps, ps[1:]):
                chain.setdefault(key[0], set()).add((b[0] - a[0], b[1] - a[1]))
        inputs = sorted({k[0] for k in readers})
        steps = {x: chain.get(x) or own.get(x) or {(0, 1)} for x in inputs}
        assert len(inputs) <= 2 and all(len(v) == 1 for v in steps.values()), (
            steps
        )  # uniform: one offset per array
        plan = inputs, set(chain), {x: next(iter(v)) for x, v in steps.items()}
    inputs, chain, steps = plan
    for key, ps in readers.items():
        name = key[0]
        ps = sorted(set(ps))
        dr, dc = steps[name]
        for a, b in zip(ps, ps[1:]):
            edges.append((b, a))
        if name in chain:
            for p in ps:
                cells[p][1][name] = st_input(st, key)
        q, first = (ps[0][0] - dr, ps[0][1] - dc), True
        edges.append((ps[0], q))
        while (
            q[0] >= 0
        ):  # below the prompt row: carried by the cell there, brought down by a diagonal conveyor
            if q in cells:
                assert first, ("conveyor crosses a computed cell", q)
                cells[q][1][name] = st_input(st, key)
            else:
                cells[q] = (COPY_T[inputs.index(name)], {name: st_input(st, key)})
            nq = (q[0] - 1, q[1] - 1)
            edges.append((q, nq))
            q, first = nq, False
        assert q not in cells, ("prompt cell collision", q)
        cells[q] = (PROMPT_T[inputs.index(name)], {name: st_input(st, key)})
    return (
        {(r + 1, c): v for (r, c), v in cells.items()},
        [((a + 1, b), (c + 1, d)) for (a, b), (c, d) in edges],
        plan,
    )


def st_input(st, key):
    return st["inputs"][key]


def trace(prog, args):
    T = Tracer()
    st = T._st
    st["inputs"] = {}
    orig = T.array

    def array(name, vals, given=True):  # remember input values
        if given:
            st["inputs"].update({(name, k): v for k, v in enumerate(vals)})
        return orig(name, vals, given)

    object.__setattr__(T, "array", array)
    out = PROGS[prog](T, *args)
    return st, out


def layout(prog, args):
    st, out = trace(prog, args)
    cells, edges, _ = compile_trace(st, PLAN.get(prog))
    return cells, edges, out


PLAN = {
    _p: compile_trace(trace(_p, sample(_p, random.Random(0), 4, 4))[0])[2]
    for _p in PROGS
}


def slots(prog):
    """fields: one slot (1..4) per variable name, distinct within every type (greedy colouring), from a sample layout"""
    cells, _, _ = layout(prog, sample(prog, random.Random(0), 3, 3))
    per_type = {}
    for ty, f in cells.values():
        per_type.setdefault(ty, set()).update(f)
    slot = {}
    for name in sorted({x for v in per_type.values() for x in v}):
        used = {slot[o] for v in per_type.values() if name in v for o in v if o in slot}
        slot[name] = min(set(range(1, 5)) - used)
    return slot, {ty: tuple(sorted(slot[x] for x in v)) for ty, v in per_type.items()}


PROG = os.environ.get("PROG", "mul")
SLOT, FIELDS = slots(PROG)
PROMPT = PROMPT_T


def tokens(cells):
    T = []
    for (r, c), (ty, f) in sorted(cells.items()):
        t = [NULL] * 4
        for x, v in f.items():
            t[SLOT[x] - 1] = v
        T.append((ty, *t, r, c))
    return T


def window(edges):
    return max(abs(a[0] - b[0]) for a, b in edges), max(
        abs(a[1] - b[1]) for a, b in edges
    )


WINDOW = window(layout(PROG, sample(PROG, random.Random(0), 4, 4))[1])


def instance_fixed(rng, n, m):
    return tokens(layout(PROG, sample(PROG, rng, n, m))[0])


def instance(rng, lo, hi):
    return instance_fixed(rng, rng.randint(lo, hi), rng.randint(lo, hi))


if (
    __name__ == "__main__"
):  # every program: right answer, every dependency earlier in raster order and inside WINDOW,
    # one field set per type, the same window at every size
    for prog in PROGS:
        PROG = prog
        SLOT, FIELDS = slots(prog)
        w0 = window(layout(prog, sample(prog, random.Random(0), 4, 4))[1])
        rng = random.Random(1)
        for _ in range(300):
            args = sample(prog, rng, rng.randint(1, 25), rng.randint(1, 25))
            cells, edges, out = layout(prog, args)
            if prog == "bsort":
                assert out == sorted(args[0]), args
            else:
                got = (
                    sum(d * 10**k for k, d in enumerate(out))
                    if prog != "d2b"
                    else sum(b << k for k, b in enumerate(out))
                )
                assert got == value(prog, args), (prog, args)
            assert all(b in cells and b < a for a, b in edges), (
                prog
            )  # raster order: (row, col) tuples
            assert window(edges) == w0 or max(len(a) for a in args) < 2, (
                prog,
                window(edges),
                w0,
            )
            for ty, f in cells.values():
                assert tuple(sorted(SLOT[x] for x in f)) == FIELDS[ty], (prog, ty, f)
        T = instance_fixed(random.Random(0), 100, 100)
        print(f"{prog}: window {w0}, fields {FIELDS}, {len(T)} tokens at 100 (x100)")
