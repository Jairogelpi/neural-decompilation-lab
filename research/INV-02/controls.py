"""INV-02, step 2: 1,000 cases with a known maximum error (DESIGN.md, section 6). Writes results/verifier_controls.json."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from math import factorial
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "INV-01.07")]
import nets as N  # noqa: E402
import verifier as V  # noqa: E402

SIZES = {"V1": 300, "V2": 200, "V3": 200, "V4": 300}
SEAT = {"V1": 1, "V2": 2, "V3": 3, "V4": 4}
CUBE = lambda d: [(-np.ones(d), np.ones(d))]
OUTSIDE = [(np.array([-1, -1, -1.]), np.array([1, 1, -.2])), (np.array([-1, -1, .2]), np.array([1, 1, 1.]))]


def linear(w, b):
    e = float(b)
    for i, v in enumerate(w):
        e = ("+", e, ("*", float(v), ("x", i)))
    return e


def bump(rng, d, k):
    """Affine network plus height * relu(1 - |x - centre|_1 / radius) on k inputs; the bump occupies 10^-6 of the cube."""
    radius = (factorial(k) * 1e-6) ** (1 / k)
    used = rng.choice(d, k, replace=False)
    centre = rng.uniform(-1 + radius, 1 - radius, k)
    height, w, b = rng.uniform(.1, 2) * rng.choice([-1, 1]), rng.normal(size=d), rng.normal()
    n = 2 * k + 2
    W1, b1, W2, b2 = np.zeros((d, n)), np.zeros(n), np.zeros((n, 3)), np.zeros(3)
    for j, i in enumerate(used):
        W1[i, 2 * j], b1[2 * j], W1[i, 2 * j + 1], b1[2 * j + 1] = 1, -centre[j], -1, centre[j]
        W2[2 * j:2 * j + 2, 0] = -1 / radius
    b2[0] = 1
    W1[:, -2], W1[:, -1], W2[-2, 1], W2[-1, 2] = w, -w, 1, 1
    net = [(W1, b1), (W2, b2), (np.array([[height], [1.], [-1.]]), np.array([b]))]
    return net, linear(w, b), CUBE(d), abs(height)


def product(rng):
    """scale * a * b through squares interpolated with step h: maximum error scale * h^2 / 16."""
    m, scale = int(rng.integers(2, 9)), rng.uniform(.5, 3)
    h = 2 / m
    W, b, v = [], [], []
    for s, q in ((1, 1), (-1, -1)):
        for sign in (1, -1):
            for t in range(m):
                W.append((sign, sign * s, 0)), b.append(-t * h), v.append(scale * q * (h if t == 0 else 2 * h) / 4)
    return [(np.array(W, float).T, np.array(b)), (np.array(v)[:, None], np.zeros(1))], ("*", float(scale), ("*", ("x", 0), ("x", 1))), CUBE(3), scale * h * h / 16


def branches(rng):
    """K1-K6. Their product branch has a maximum error of 1/64 on both sides and their sum branch is exact."""
    net = N.hand_built(f"K{rng.integers(1, 7)}")[0]
    shift, t, kind = float(rng.uniform(.02, .5)), 0.0, rng.integers(4)
    s, p, truth = ("+", ("x", 0), ("x", 1)), ("*", ("x", 0), ("x", 1)), 1 / 64
    if kind == 1:
        s, truth = ("+", s, shift), shift
    if kind == 2:
        p, truth = ("+", p, shift), 1 / 64 + shift
    if kind == 3:
        t, truth = .3, 3.0          # at a = b = -1 and .2 <= c <= .3 the network gives -2 and the program 1
    return net, ("if", [(2, ">", t)], s, p), OUTSIDE, truth


def case(family, i):
    rng = np.random.default_rng([20261222, SEAT[family], i])
    net, prog, dom, truth = {"V1": lambda: bump(rng, 3, 3), "V2": lambda: bump(rng, 10, 6), "V3": lambda: product(rng), "V4": lambda: branches(rng)}[family]()
    return net, prog, dom, truth, truth * (1.05 if i % 2 else .95)


def solve(job):
    net, prog, dom, truth, eps = case(*job)
    r = V.verify(net, prog, dom, eps)
    right = "certified" if eps > truth else "counterexample"
    figure = r.get("error", r["bound"] if "bound" in r else None)                      # a bound below the truth, or an error above it, is also a wrong answer
    sound = figure <= truth * (1 + 1e-9) if r["status"] == "counterexample" else figure >= truth * (1 - 1e-9)
    return dict(family=job[0], case=job[1], truth=float(truth), eps=float(eps), right=right, sound=bool(sound), **r)


if __name__ == "__main__":
    jobs = [(f, i) for f, n in SIZES.items() for i in range(n)]
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(solve, jobs))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "verifier_controls.json").write_text(json.dumps(rows, indent=0), encoding="utf8", newline="\n")
    ok = True
    for f in SIZES:
        q = [r for r in rows if r["family"] == f]
        wrong = sum(r["status"] not in (r["right"], "undetermined") or not r["sound"] for r in q)
        und = sum(r["status"] == "undetermined" for r in q)
        ok &= wrong == 0 and und <= .05 * len(q)
        t = [r["seconds"] for r in q]
        print(f, len(q), "wrong", wrong, "undetermined", und, "seconds median %.3f max %.1f" % (np.median(t), max(t)), "regions max", max(r["boxes"] for r in q))
    print("PASS" if ok else "FAIL")
