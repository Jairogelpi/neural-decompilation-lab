"""INV-03, step 1 (TRAINED.md): find the program of a trained network from its answers, and try to prove that the network follows it for every length.
Usage: modal run research/INV-02/modal_exploratory.py --what prove_dev"""
import itertools
import json
import time
from pathlib import Path

import numpy as np

import one_step as O
import several_steps as Q
import trained as T
import verifier as V

ETA, BOUND, TIME = .05, .15, 1500.                                    # error of one step and of the output; bound of the design; seconds for each length when unrolling
O.INPUTS["small product"] = [([-.5], [.5])]
NAME = dict(average="average", product="small product")               # the names of the inputs in one_step.py
S, X = ("x", 0), ("x", 1)
TERMS = {"1": 1., "s": S, "x": X, "ss": ("*", S, S), "sx": ("*", S, X), "xx": ("*", X, X)}
KINDS = ("proof", "wrong coefficient", "other task", "without alone", "unroll 2", "unroll 4", "unroll 8")


def pieces(p):
    p = {k: np.array(v) for k, v in p.items()}
    return p, [(p["W"], p["b"]), (p["V"], p["c"])]


def features(s, x):
    return np.column_stack([np.ones(len(s)), s, x, s * s, s * x, x * x])


def program(coef):
    out = None
    for name, c in coef.items():
        term = float(c) if name == "1" else TERMS[name] if c == 1 else ("*", float(c), TERMS[name])
        out = term if out is None else ("+", out, term)
    return out


def find(p, task, rng):
    """The fewest terms that explain (output, next input) -> next output with error at most ETA. The network is only run."""
    x, s = T.draw(task, 1000, T.LENGTH, rng)
    y = T.forward(p, s[0], x)[0]
    F, z = features(y[:-1].ravel(), x.T.ravel()), y[1:].ravel()
    for size in (1, 2, 3):
        fits = []
        for pick in itertools.combinations(range(6), size):
            c = np.round(np.linalg.lstsq(F[:, pick], z, rcond=None)[0], 2)
            fits.append((float(abs(F[:, pick] @ c - z).max()), {list(TERMS)[i]: float(v) for i, v in zip(pick, c)}))
        error, coef = min(fits, key=lambda q: q[0])
        if error <= ETA:
            return coef, error
    return None, error


def bound(coef, low, high, top, begin):
    """rho on the states where the program can be, and the largest distance between network and program. None if it does not fade."""
    wide = ETA
    for _ in range(50):                                               # the program may be `wide` outside the readings of the box
        rho = max(abs(coef.get("s", 0) + 2 * coef.get("ss", 0) * s + coef.get("sx", 0) * x) for s in (low - wide, high + wide) for x in (-top, top))
        if rho >= 1:
            return rho, None
        need = max(begin, ETA / (1 - rho))
        if need <= wide:
            return rho, ETA + need
        wide = need * 1.001
    return rho, None


def far(p, coef, task, rng, runs=1000, length=1000):
    """Largest distance between the network and the program on long sequences."""
    f, top = program(coef), T.RULE[task][1]
    s = rng.uniform(-1, 1, runs)
    h, worst = s[:, None] * p["u"], 0.
    for _ in range(length + 1):
        worst = max(worst, float(abs(h @ p["r"] + p["d"] - s).max()))
        x = rng.uniform(-top, top, runs)
        h = np.maximum(np.column_stack([h, x]) @ p["W"] + p["b"], 0) @ p["V"] + p["c"]
        s = V.values(f, np.column_stack([s, x]))
        if not np.isfinite(h).all() or not abs(s).max() < 1e6:
            return float("inf")
    return worst


def attack(net, coef, top, proof, rng):
    """Largest error of one step found in the box where the relation was proved. Above ETA there is an error in our tools."""
    M, mid, r, C, v = (np.array(proof[k]) for k in ("M", "mid", "r", "C", "v"))
    n, f, back = len(mid), program(coef), np.linalg.inv(M)
    off = np.concatenate([[v], np.zeros(n - 1)])

    def error(t):
        h = (mid + t[:, :n] * C * r - off) @ back
        return abs(O.out(net, np.hstack([h, t[:, n:]])) @ M[:, 0] + v - V.values(f, np.column_stack([mid[0] + t[:, 0] * C[0] * r[0], t[:, n]])))

    hi = np.concatenate([np.ones(n), [top]])
    t = rng.uniform(-hi, hi, (100000, n + 1))
    t[::2] = np.sign(t[::2]) * hi
    best = t[np.argsort(error(t))[-100:]]
    box = np.tile(hi, (100, 1))
    return float(V.climb(error, best, -box, box, box / 2)[1].max())


def unroll(p, net, coef, task, k):
    """The rival: the whole network repeated k times against the program, without looking at the state."""
    f, top = program(coef), T.RULE[task][1]
    whole = O.after(O.before(np.block([[p["u"][None], np.zeros((1, k))], [np.zeros((k, len(p["u"]))), np.eye(k)]]), np.zeros(len(p["u"]) + k), Q.unroll(net, len(p["u"]), 1, k)), p["r"][:, None], p["d"])

    def put(e, state, x):
        return state if e == S else x if e == X else e if not isinstance(e, tuple) else (e[0], put(e[1], state, x), put(e[2], state, x))
    state = S
    for j in range(k):
        state = put(f, state, ("x", j + 1))
    hi = np.concatenate([[1.], np.full(k, top)])
    try:
        return V.verify(whole, state, [(-hi, hi)], BOUND, TIME)["status"]
    except ValueError as e:                                           # the program is larger than what the verifier accepts
        return "refused: " + str(e)


def run(job):
    row, kind = job
    t0, task = time.perf_counter(), row["task"]
    p, net = pieces(row["net"])
    seed = lambda i: np.random.default_rng([list(T.RULE).index(task), list(T.ARMS).index(row["arm"]), row["seed"], 910 + i])
    coef, error = find(p, task, seed(0))
    out = dict(task=task, arm=row["arm"], seed=row["seed"], kind=kind, program=coef, error_of_the_answers=error)
    if coef is None:
        return out | dict(proved=False, why="no program", seconds=time.perf_counter() - t0)
    if kind == "wrong coefficient":
        big = max(coef, key=lambda k: abs(coef[k]))
        coef = coef | {big: round(coef[big] + .3, 2)}
    if kind == "other task":
        coef = {"sx": 1.} if task == "average" else {"s": .5, "x": .5}
    if kind.startswith("unroll"):
        status = unroll(p, net, coef, task, int(kind.split()[1]))
        return out | dict(proved=status == "certified", why=status, seconds=time.perf_counter() - t0)
    if kind == "without alone":
        Q.frames = O.frames
    top = T.RULE[task][1]
    q = Q.check(net, p["u"], p["r"], (program(coef), None), NAME[task], seed(1), d=float(p["d"][0]), eta=ETA)
    out |= dict(tested=coef, tried=q["tried"], proved=q["every_length"], error_1000=far(p, coef, task, seed(2)))
    if q["every_length"]:
        proof = q["proof"]
        size = proof["C"][0] * proof["r"][0]
        rho, limit = bound(coef, proof["mid"][0] - size, proof["mid"][0] + size, top, q["tried"][-1]["start"])
        out |= dict(rho=rho, limit=limit, proved=limit is not None, attack=attack(net, coef, top, proof, seed(3)))
        out["broken"] = out["attack"] > ETA + 1e-9 or limit is not None and out["error_1000"] > limit
    return out | dict(seconds=time.perf_counter() - t0)


def dev():
    """The development networks with the chosen training. B16, the first arm B, stays as a control although its product is not good enough."""
    here = Path(__file__).resolve().parent / "results"
    load = lambda f: [r for r in json.loads((here / f).read_text(encoding="utf8")) if r["recipe"] == list(T.RECIPES[-1])]
    rows = [r | dict(arm="B16" if r["arm"] == "B" else r["arm"]) for r in load("trained_dev.json")] + load("trained_dev_b.json")
    return [(r, k) for r in rows for k in KINDS if k != "without alone" or r["arm"][0] == "B"]


def table(rows):
    for r in rows:
        last = r.get("tried", [])[-1:]
        text = r.get("why") or "; ".join(f"{q['steps']} steps {q['frame']} rel {q['relation'][:9]} start {q['start']:.0e} out {q['output']:.0e} box {q.get('box', '-')} {q.get('stopped_at', '')}" for q in last) or "no box"
        extra = f" | 1000 steps {r['error_1000']:.3f}" if "error_1000" in r else ""
        if "rho" in r:
            extra += f" | rho {r['rho']:.2f} limit {r['limit']} attack {r['attack']:.4f} broken {r['broken']}"
        print(f"{r['task']:8s} {r['arm']} {r['seed']} {r['kind']:18s} proved {str(r['proved']):5s} {r['seconds']:5.0f} s | {r.get('tested', r['program'])} | {text}{extra}")
