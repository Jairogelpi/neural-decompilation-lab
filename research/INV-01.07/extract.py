"""INV-01.07, H4.6: from a network to a program that runs without it. See EXTRACT.md.
Usage: modal run research/INV-02/modal_exploratory.py --what extract_dev"""
import itertools
import json
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import order as O
import order_limits as L
import order_when as W

NEAR, KNOWN, MOST, CLOSE, TIMES, CERTIFY = 20, .1, .9, .01, 2, .05      # neighbours; one set knows another if it gives it with an error of 10 % of its size in 90 % of the inputs; share of the range of y to rebuild it, and at most so many times the error of the best set; share to certify
DOMAIN = [([-1., -1, .2], [1., 1, 1]), ([-1., -1, -1], [1., 1, -.2])]
OPS = {"+": np.add, "-": np.subtract, "*": np.multiply}


# ---------------------------------------------------------------- expressions: ("x", i), (op, e, e), ("sign", e)

def value(e, v):
    """Value for the columns v."""
    return v[:, e[1]] if e[0] == "x" else np.sign(value(e[1], v)) if e[0] == "sign" else OPS[e[0]](value(e[1], v), value(e[2], v))


def size(e):
    return 0 if e[0] == "x" else 1 + sum(size(q) for q in e[1:])


def show(e, names="abc"):
    return names[e[1]] if e[0] == "x" else f"sign({show(e[1], names)})" if e[0] == "sign" else f"({show(e[1], names)} {e[0]} {show(e[2], names)})"


def expressions(v, ops, same_scale):
    """All of at most `ops` operations, the shortest one of each value. With same_scale, e and k e + m are the same: they know the same."""
    seen, by = set(), [[] for _ in range(ops + 1)]

    def keep(e, n):
        y = value(e, v)
        if y.std() < 1e-9:
            return
        if same_scale:
            y = (y - y.mean()) / y.std()
            y = y * np.sign(y[abs(y).argmax()])
        key = np.round(y, 6).tobytes() if not same_scale else (np.round(y, 6) + 0.).tobytes()
        if key not in seen:
            seen.add(key)
            by[n].append(e)
    for i in range(v.shape[1]):
        keep(("x", i), 0)
    for n in range(1, ops + 1):
        for e in by[n - 1]:
            keep(("sign", e), n)
        for m in range(n):
            for e, f in itertools.product(by[m], by[n - 1 - m]):
                for o in OPS:
                    keep((o, e, f), n)
    return [e for q in by for e in q]


def join(e, parts):
    """The expression e of the variables, with each variable replaced by its own expression of the inputs."""
    return parts[e[1]] if e[0] == "x" else (e[0], *(join(q, parts) for q in e[1:]))


def program(e):
    """In the language of the verifier: sign(input) becomes an `if`. None if it needs the sign of something else."""
    def signs(q):
        return set() if q[0] == "x" else {q[1]} if q[0] == "sign" else signs(q[1]) | signs(q[2])

    def put(q, now):
        return q if q[0] == "x" else now[q[1]] if q[0] == "sign" else (q[0], put(q[1], now), put(q[2], now))

    def branch(left, now):
        return put(e, now) if not left else ("if", [(left[0][1], ">", 0.)], branch(left[1:], now | {left[0]: 1.}), branch(left[1:], now | {left[0]: -1.}))
    s = sorted(signs(e))
    return None if any(q[0] != "x" for q in s) else branch(s, {})


# ---------------------------------------------------------------- what a set of numbers knows

def neighbours(u, v, k):
    m, s = u.mean(0), u.std(0) + 1e-12
    return cKDTree((u - m) / s).query((v - m) / s, k=k)[1]


def given(u, v, k, true):
    """Which columns can be told from others, in most inputs. k and u: the bank; v and true: the inputs to test. A mean error would let a few special points decide."""
    est = k[neighbours(u, v, NEAR)].mean(1)
    return (abs(est - true) <= KNOWN * k.std(0)).mean(0) >= MOST


def rms(q):
    return float(np.sqrt((q ** 2).mean()))


class Net:
    """The network with a bank of inputs and other inputs to test, and the answers of every candidate expression in both."""

    def __init__(self, net, seed=0, ops=2, bank=100000, tests=1000, own_error=0.):
        rng = np.random.default_rng([seed, 604])
        self.net, self.bank, self.test = net, O.inputs(rng, bank), O.inputs(rng, tests)
        (self.h, yb), (_, self.y) = self.whole(self.bank), self.whole(self.test)
        self.range = float(np.ptp(yb))
        self.own_error = own_error / self.range
        self.exprs = expressions(O.inputs(rng, 500), ops, True)
        self.b = np.stack([value(e, self.bank) for e in self.exprs] + [yb], 1)                      # the last column is the output: only to compare, never in a program
        self.t = np.stack([value(e, self.test) for e in self.exprs] + [self.y], 1)
        self.sd = self.b.std(0)
        y = (yb - yb.mean()) / yb.std()
        self.final = {i for i in range(self.b.shape[1]) if rms(y - (q := (self.b[:, i] - self.b[:, i].mean()) / self.sd[i]) * np.sign(q @ y)) <= .05}      # columns that are the output itself
        x2, self.used = self.test[rng.permutation(tests)], []                                         # what the network uses of each input: nothing, its sign or its value
        moved = lambda i, q: rms(self.whole(np.where(np.arange(3) == i, q, self.test))[1] - self.y) > CLOSE * self.range
        for i in range(3):
            only_sign = ("sign", ("x", i)) in self.exprs and not moved(i, abs(x2) * np.sign(self.test))
            if moved(i, x2):
                self.used.append(self.exprs.index(("sign", ("x", i)) if only_sign else ("x", i)))

    def whole(self, x):
        """The hidden layers and the output."""
        hs, _, y = O.forward(self.net, x)
        return hs, y

    def rest(self, l, h):
        return O.forward(self.net[l + 1:], h)[2]

    def error(self, l, s, n=None, tests=None, k=NEAR):
        """Error of the output, as a share of its range, when layer l is rebuilt from the set s."""
        s = list(s)
        idx = neighbours(self.b[:n, s], self.t[:tests, s], k)
        return rms(self.rest(l, self.h[l][idx].mean(1)) - self.y[:tests]) / self.range

    def known(self, s):
        """Which columns can be told from the set s."""
        s = list(s)
        return given(self.b[:, s], self.t[:, s], self.b, self.t)


def middle(N, l):
    """(why, sets, finished?). Set P knows set Q if Q can be told from P. Among the sets that rebuild layer l, the one that all the others know: it is the least.
    It is not the shortest nor the one with fewest numbers. A set with the output inside is never chosen; but if it knows exactly the same, the layer may be already finished."""
    n = len(N.exprs)
    alone = N.error(l, [n])
    sets = [(i,) for i in range(n)] + list(itertools.combinations(range(n + 1), 2))
    rough = [(e, s) for s in sets if (e := N.error(l, s, 5000, 200, 5)) <= 4 * CLOSE]
    exact = [(N.error(l, s), s) for _, s in sorted(rough)[:3000]]
    limit = min(CLOSE, max(N.own_error, TIMES * min((e for e, s in exact if not N.final & set(s)), default=CLOSE)))      # a set clearly worse than the best one has lost something, unless it is only the errors of the network
    if alone <= limit:
        return "finished", [], None
    good = [s for e, s in exact if e <= limit]
    knows = {s: N.known(s) for s in good}
    has = lambda p, q: all(knows[p][i] for i in q)
    plain = [s for s in good if not N.final & set(s)]
    if not plain:
        return "no set", [], None
    less = [s for s in plain if not all(knows[s][i] for i in N.used)]                                 # they give back all that the network uses
    if not less:
        return "nothing joined", [], None
    first = next((s for s in less if all(has(q, s) for q in plain)), None)                          # also those that give back everything: a set may carry what the network does not use
    if first is None:
        return "no least set", [], None
    same = [s for s in good if has(s, first) and has(first, s)]
    return "found", same, any(N.final & set(s) for s in same)


def readable(N, l, sets):
    """Share of each set that a linear map of the layer does not give (worst member). The easiest to read first."""
    h = np.hstack([N.h[l][:20000], np.ones((20000, 1))])
    y = N.b[:20000] / N.sd
    r = ((y - h @ np.linalg.lstsq(h, y, rcond=None)[0]) ** 2).mean(0)
    return sorted((float(max(r[i] for i in s)), s) for s in sets)


def second_half(N, l, s):
    """The shortest expression of the set that does what the rest of the network does with the layer rebuilt from it."""
    s = list(s)
    idx = neighbours(N.b[:, s], N.t[:, s], NEAR)
    goal = N.rest(l, N.h[l][idx].mean(1))
    for e in expressions(N.t[:, s], 3, False):
        if rms(value(e, N.t[:, s]) - goal) <= CLOSE * N.range:
            return e


def plain(net):
    """[(W, b)] for the verifier."""
    out, R = [], np.eye(len(net[0][0]))
    for layer in net:
        out.append((R @ layer[0], np.asarray(layer[1], float)))
        R = layer[2] if len(layer) > 2 else None
    return out


def certify(net, whole, reach, seconds):
    """The program against the whole network, with the verifier of INV-02."""
    p = program(whole)
    if p is None:
        return dict(status="outside the verifier")
    sys.path.append(str(Path(__file__).resolve().parent.parent / "INV-02"))
    import verifier
    r = verifier.verify(plain(net), p, DOMAIN, CERTIFY * reach, seconds)
    return dict(status=r["status"], bound=r.get("bound"), certify_seconds=r["seconds"], counterexample=r.get("error"))


def again(N, M, l, s):
    """The middle step on inputs not used to choose it: error, largest error, and error of the best set, among the 30 closest ones, that does not know it."""
    at = [M.exprs.index(N.exprs[i]) for i in s]
    e = M.rest(l, M.h[l][neighbours(M.b[:, at], M.t[:, at], NEAR)].mean(1)) - M.y
    n = len(M.exprs)
    others = sorted((M.error(l, q, 5000, 200, 5), q) for q in itertools.combinations([i for i in range(n) if i not in M.final], 2))
    rival = [M.error(l, q) for _, q in others[:30] if not all(M.known(q)[i] for i in at)]
    return dict(error=rms(e) / M.range, largest=float(abs(e).max()) / M.range, other=min(rival, default=None))


def extract(net, seconds=600, **sizes):
    """One answer for each hidden layer. own_error: error of the network in its own task (root mean square), known to whoever has its data."""
    t = time.perf_counter()
    N, M, done, out = Net(net, **sizes), Net(net, seed=1, **sizes), {}, []
    names = lambda s: [show(N.exprs[i]) if i < len(N.exprs) else "y" for i in s]
    for l in range(len(net) - 1):
        why, sets, finished = middle(N, l)
        out.append(r := dict(layer=l + 1, why=why))
        if why != "found":
            continue
        s = min((s for s in sets if not N.final & set(s)), key=lambda q: (sum(size(N.exprs[i]) for i in q), q))
        r |= dict(middle=names(s), parts=[N.exprs[i] for i in s], may_be_finished=finished, readable=[(q, names(p)) for q, p in readable(N, l, sets)][:8], same=len(sets), fresh=again(N, M, l, s))
        e = second_half(N, l, s)
        if e is None:
            r["status"] = "no second half"
            continue
        whole = join(e, r["parts"])
        r |= dict(second=show(e, "uv"), program=show(whole), sampled=float(abs(value(whole, N.bank) - N.b[:, -1]).max()) / N.range)
        if whole not in done:
            done[whole] = certify(net, whole, N.range, seconds)
        r |= done[whole]
    return dict(used=[show(N.exprs[i]) for i in N.used], range=N.range, layers=out, seconds=time.perf_counter() - t)


def outside(net, seconds=600):
    """The rival: same operations, but it only sees inputs and outputs. The shortest expression, and as middle step the two halves of its last operation."""
    t = time.perf_counter()
    x = O.inputs(np.random.default_rng([2, 604]), 1000)
    y = O.forward(net, x)[2]
    e = next((e for e in expressions(x, 3, False) if rms(value(e, x) - y) <= CLOSE * np.ptp(y)), None)
    if e is None:
        return dict(status="no program", search_seconds=time.perf_counter() - t)
    out = dict(program=show(e), parts=list(e[1:]) if len(e) == 3 else None, search_seconds=time.perf_counter() - t)
    return out | certify(net, e, float(np.ptp(y)), seconds)


def same_knowledge(parts, true, x):
    """Does each side give the other one? `true` are the values of the known middle step at x."""
    u = np.stack([value(e, x) for e in parts], 1)
    n = len(x) - 1000
    return all(given(p[:n], p[n:], q[:n], q[n:]).all() for p, q in ((u, true), (true, u)))


# ---------------------------------------------------------------- development

def jobs():
    """(kind, seed, right middle step or None). 12 joined, the 10 narrow ones where the order holds for all inputs, and 8 wide ones."""
    why = json.loads((Path(__file__).parent / "results" / "h4_why.json").read_text(encoding="utf8"))
    clean = [(q["c"], q["i"], q["p"]) for q in why if all(v["over"] <= .05 for v in q["moves"].values())]
    return [("joined", i, t) for t in "ABC" for i in range(1000, 1004)] + clean + [("none", i, None) for i in range(1000, 1008)]


def run(job):
    kind, i, truth = job
    if kind == "case":
        net, state = joined(truth, i), CASES[truth][0]
    else:
        net, state = L.stitched(truth, i) if kind == "joined" else L.train(4, 64, i, **W.CHANGES[kind]), lambda q: L.state(truth, q)
    x = O.inputs(np.random.default_rng(19), 101000)
    goal = CASES[truth][1](state(x))[:, 0] if kind == "case" else O.target(x)
    own = rms(O.forward(net, x)[2] - goal)
    r, rival = extract(net, own_error=own), outside(net)
    right = lambda q: bool(truth and q.get("parts") and same_knowledge(q["parts"], state(x), x))
    for q in r["layers"] + [rival]:
        q["right"] = right(q)
    return dict(kind=kind, i=i, truth=truth, network_error=own / r["range"], rival=rival, **r)


# ---------------------------------------------------------------- evaluation of EXTRACT.md, sections 4 and 5

columns = lambda f: lambda x: np.stack(f(*x.T), 1)
CASES = {                                                           # middle step of layer 2, and last step
    "(a+b)c, sum first": (columns(lambda a, b, c: (a + b, c)), lambda u: u[:, :1] * u[:, 1:]),
    "(a+b)c, products first": (columns(lambda a, b, c: (a * c, b * c)), lambda u: u[:, :1] + u[:, 1:]),
    "abc, ab first": (columns(lambda a, b, c: (a * b, c)), lambda u: u[:, :1] * u[:, 1:]),
    "abc, bc first": (columns(lambda a, b, c: (a, b * c)), lambda u: u[:, :1] * u[:, 1:]),
    "aa-bb, squares": (columns(lambda a, b, c: (a * a, b * b)), lambda u: u[:, :1] - u[:, 1:]),
    "trap: a+b, a-b": (columns(lambda a, b, c: (a + b, a - b)), lambda u: u[:, :1] * u[:, 1:]),
    "trap: a, b, sign": (columns(lambda a, b, c: (a, b, np.sign(c))), lambda u: u.prod(1, keepdims=True))}
EVALUATION = [("case", i, c) for c in CASES for i in range(6000, 6010)] + [("none", i, None) for i in range(6000, 6010)] + [("narrow 2", i, None) for i in range(6000, 6060)]


def joined(case, seed, formulas=CASES):
    """As order_limits.stitched, for any middle step."""
    state, last = formulas[case]
    first = L.train(2, 64, seed, goal=state)
    second = L.train(2, 64, seed + 500, draw=lambda rng, n: state(O.inputs(rng, n)), goal=last)
    (V, c), (M, b, R) = first[-1], second[0]
    return first[:-1] + [(V @ M, c @ M + b, R)] + second[1:]


def reading(rows):
    """X1, X2 and X3. In the joined networks only layer 2 is judged. Every network counts, also if it learned badly."""
    known = [r for r in rows if r["kind"] == "case" and not r["truth"].startswith("trap")]
    traps = [r for r in rows if r["kind"] == "case" and r["truth"].startswith("trap")]
    full = lambda q: q["right"] and q.get("status") == "certified"
    ours, theirs = (sum(r["layers"][1]["right"] and not r["rival"]["right"] for r in known), sum(r["rival"]["right"] and not r["layers"][1]["right"] for r in known))
    return dict(X1=sum(full(r["layers"][1]) for r in known), of=len(known), middle=sum(r["layers"][1]["right"] for r in known), rival_middle=sum(r["rival"]["right"] for r in known),
                rival_certified=sum(r["rival"]["status"] == "certified" for r in known), X2=sum(r["layers"][1]["why"] == "found" for r in traps), traps=len(traps),
                X3=dict(only_ours=ours, only_rival=theirs, p=sum(comb(ours + theirs, k) for k in range(ours, ours + theirs + 1)) / 2 ** (ours + theirs)))


# ---------------------------------------------------------------- second attempt: development with several functions (EXTRACT.md, section 10)

ANSWER = {"(a+b)c, products first": "finished", "aa-bb, squares": "finished", "trap: a+b, a-b": "nothing joined", "trap: a, b, sign": "nothing joined"}   # a last step that is a sum cannot be seen


def jobs2():
    return jobs() + [("case", i, c) for c in FIRST for i in range(1000, 1004)]


def correct(r):
    """Is the answer for layer 2 the expected one? For the narrow networks, that of any layer. None if nobody knows."""
    if r["truth"] is None:
        return None
    if r["kind"].startswith("narrow"):
        return any(q["right"] for q in r["layers"])
    return r["layers"][1]["why"] == ANSWER[r["truth"]] if r["truth"] in ANSWER else r["layers"][1]["right"]


# ---------------------------------------------------------------- second evaluation (EXTRACT.md, section 11): functions never trained before

FIRST = tuple(CASES)
times, plus = lambda u: u[:, :1] * u[:, 1:], lambda u: u[:, :1] + u[:, 1:]
NEW = {
    "(a-b)s, difference first": (columns(lambda a, b, c: (a - b, np.sign(c))), times),
    "aab, aa first": (columns(lambda a, b, c: (a * a, b)), times),
    "(a-c)(b+c)": (columns(lambda a, b, c: (a - c, b + c)), times),
    "ab(b+c), ab first": (columns(lambda a, b, c: (a * b, b + c)), times),
    "ab(b+c), b(b+c) first": (columns(lambda a, b, c: (a, b * (b + c))), times),
    "ab(a-b), ab first": (columns(lambda a, b, c: (a * b, a - b)), times),
    "ab(a-b), b(a-b) first": (columns(lambda a, b, c: (a, b * (a - b))), times),
    "sum: (a-b)s, products first": (columns(lambda a, b, c: (a * np.sign(c), -b * np.sign(c))), plus),
    "sum: ab+c": (columns(lambda a, b, c: (a * b, c)), plus),
    "trap: (a-b)s": (columns(lambda a, b, c: (a, b, np.sign(c))), lambda u: (u[:, :1] - u[:, 1:2]) * u[:, 2:]),
    "trap: ab(b+c)": (columns(lambda a, b, c: (a, b, c)), lambda u: u[:, :1] * u[:, 1:2] * (u[:, 1:2] + u[:, 2:]))}
CASES |= NEW
ANSWER |= {c: "finished" if c.startswith("sum") else "nothing joined" for c in NEW if c.startswith(("sum", "trap"))}
EVALUATION2 = [("case", i, c) for c in NEW for i in range(7000, 7010)]


def reading2(rows):
    """Y1, Y2 and Y3, in layer 2. Every network counts."""
    known, other = [r for r in rows if r["truth"] not in ANSWER], [r for r in rows if r["truth"] in ANSWER]
    ours, theirs = (sum(r["layers"][1]["right"] and not r["rival"]["right"] for r in known), sum(r["rival"]["right"] and not r["layers"][1]["right"] for r in known))
    return dict(Y1=sum(r["layers"][1]["right"] and r["layers"][1].get("status") == "certified" for r in known), of=len(known), middle=sum(r["layers"][1]["right"] for r in known), rival_middle=sum(r["rival"]["right"] for r in known),
                Y2=sum(r["layers"][1]["why"] == "found" for r in other), others=len(other), expected_answer=sum(correct(r) for r in other),
                Y3=dict(only_ours=ours, only_rival=theirs, p=sum(comb(ours + theirs, k) for k in range(ours, ours + theirs + 1)) / 2 ** (ours + theirs)))
