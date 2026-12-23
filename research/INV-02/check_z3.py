"""INV-02, step 2: does the verifier agree with Z3 (exact arithmetic) on 40 small random cases? Z3 is not a dependency of the repository: pip install z3-solver.
Networks of 2 inputs, 4 + 3 ReLU, weights in eighths; programs with one `if` and a product. eps is 5 % above or below the largest error found by search.
Writes results/verifier_z3.json."""
import json
from pathlib import Path

import numpy as np
import z3

import verifier as V

X, Y = ("x", 0), ("x", 1)
LO, HI = -np.ones(2), np.ones(2)


def case(i):
    rng = np.random.default_rng([20261222, 9, i])
    q = lambda *shape: np.round(rng.normal(size=shape) * 8) / 8
    net = [(q(2, 4), q(4)), (q(4, 3), q(3)), (q(3, 1), q(1))]
    c = [float(v) for v in q(4)]
    prog = ("if", [(0, ">", c[0] / 4)], ("+", c[1], ("*", X, Y)), ("-", ("*", c[2], Y), c[3]))
    best = 0
    for a, b, e in V.cells(prog, LO, HI):
        x = rng.uniform(a, b, (20000, 2))
        f = lambda z: abs(V.output(net, z) - V.values(e, z))
        x = x[np.argsort(-f(x))[:20]]
        best = max(best, V.climb(f, x, np.tile(a, (20, 1)), np.tile(b, (20, 1)), np.full((20, 2), .1))[1].max())
    return net, prog, float(best * (1.05 if i % 2 else .95))


def z3_answer(net, prog, eps, seconds=60):
    exact = lambda v: z3.Q(*float(v).as_integer_ratio())
    x = z3.Reals("a b")
    s = z3.Solver()
    s.set("timeout", seconds * 1000)
    s.add(*[z3.And(v >= -1, v <= 1) for v in x])
    h = x
    for k, (W, b) in enumerate(net):
        h = [exact(b[j]) + sum(h[i] * exact(W[i, j]) for i in range(len(h))) for j in range(len(b))]
        if k < len(net) - 1:
            new = [z3.Real(f"h{k}_{j}") for j in range(len(h))]
            s.add(*[n == z3.If(v > 0, v, 0) for n, v in zip(new, h)])
            h = new

    def term(e):
        if not isinstance(e, tuple):
            return exact(e)
        if e[0] == "x":
            return x[e[1]]
        a, b = term(e[1]), term(e[2])
        return a + b if e[0] == "+" else a - b if e[0] == "-" else a * b

    _, [(i, _, t)], then, other = prog
    d = h[0] - z3.If(x[i] > exact(t), term(then), term(other))
    s.add(z3.Or(d > exact(eps), d < -exact(eps)))
    return {"unsat": "certified", "sat": "counterexample"}.get(str(s.check()), "undetermined")


def solve(i):
    net, prog, eps = case(i)
    r = V.verify(net, prog, [(LO, HI)], eps)
    return dict(case=i, eps=eps, ours=r["status"], z3=z3_answer(net, prog, eps), seconds=r["seconds"])


if __name__ == "__main__":
    rows = []
    for i in range(40):
        rows.append(solve(i))
        print(rows[-1], flush=True)
    Path(__file__).with_name("results").mkdir(exist_ok=True)
    (Path(__file__).with_name("results") / "verifier_z3.json").write_text(json.dumps(rows, indent=0), encoding="utf8", newline="\n")
    print("disagree", sum("undetermined" not in (r["ours"], r["z3"]) and r["ours"] != r["z3"] for r in rows), "undetermined ours", sum(r["ours"] == "undetermined" for r in rows), "z3", sum(r["z3"] == "undetermined" for r in rows))
