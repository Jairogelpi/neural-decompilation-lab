"""INV-01.07: the method of extract.py on layers and rests given by formulas, without any network. It checks LIMITS_OF_USE.md.
Usage: modal run research/INV-02/modal_exploratory.py --what limits | limits_trained"""
import collections

import numpy as np

import extract as X
import order as O
import order_limits as L

columns, times = X.columns, X.times
FORMULAS = {q: (lambda x, q=q: L.state(q, x), times) for q in "ABC"} | X.CASES | {                       # what the layer keeps, and what the rest does with it
    "new: a, b; exp(a+b)": (columns(lambda a, b, c: (a, b)), lambda u: np.exp(u.sum(1, keepdims=True))),
    "new: a, b; (a+b)^2": (columns(lambda a, b, c: (a, b)), lambda u: u.sum(1, keepdims=True) ** 2),
    "new: exp a, exp b; a+b": (columns(lambda a, b, c: (np.exp(a), np.exp(b))), lambda u: np.log(u).sum(1, keepdims=True)),
    "new: ab, c, a; abc": (columns(lambda a, b, c: (a * b, c, a)), lambda u: u[:, :1] * u[:, 1:2]),
    "new: a, b, c; ab+c": (columns(lambda a, b, c: (a, b, c)), lambda u: u[:, :1] * u[:, 1:2] + u[:, 2:])}
KEEPS = {"trap: (a-b)s": columns(lambda a, b, c: (a - b, np.sign(c))), "new: a, b; (a+b)^2": columns(lambda a, b, c: (a + b,)), "new: ab, c, a; abc": columns(lambda a, b, c: (a * b, c))}      # where the theory says that the answer is not all that the layer keeps
THEORY = dict.fromkeys(FORMULAS, "right") | {c: "finished" for c in X.ANSWER if X.ANSWER[c] == "finished"} | {
    "trap: a+b, a-b": "nothing joined", "trap: a, b, sign": "nothing joined", "trap: ab(b+c)": "no set",
    "new: a, b; exp(a+b)": "finished", "new: exp a, exp b; a+b": "nothing joined", "new: a, b, c; ab+c": "no set"}
JOBS = [(c, seed, own) for c in FORMULAS for seed in range(3) for own in (0., .001)]                      # own: error allowed to the network, as a share of the range; the real ones had about 0.001


class Ideal(X.Net):
    """A layer that keeps exactly the state, and a rest that does exactly the last step."""

    def whole(self, x):
        state, last = self.net
        return [state(x)], last(state(x))[:, 0]

    def rest(self, l, h):
        return self.net[1](h)[:, 0]


def run(job):
    case, seed, own = job
    N = Ideal(FORMULAS[case], seed=seed)
    N.own_error = own
    return dict(case=case, seed=seed, own=own) | judge(N, 0, case)


TRAINED = [(c, i) for c in FORMULAS if c.startswith("new") for i in range(8000, 8010)]


def trained(job):
    """A joined network, layer 2, with its own sample of inputs. Section 8 of LIMITS_OF_USE.md."""
    case, i = job
    net, (state, last) = X.joined(case, i, FORMULAS), FORMULAS[case]
    x = O.inputs(np.random.default_rng([i, 19]), 100000)
    own = X.rms(O.forward(net, x)[2] - last(state(x))[:, 0])
    N = X.Net(net, seed=i, own_error=own)
    return dict(case=case, seed=i, own=N.own_error) | judge(N, 1, case)


def judge(N, l, case):
    why, sets, _ = X.middle(N, l)
    x = O.inputs(np.random.default_rng(19), 101000)
    true = KEEPS.get(case, FORMULAS[case][0])(x)
    plain = [s for s in sets if not N.final & set(s)]
    names = lambda s: [X.show(N.exprs[i]) if i < len(N.exprs) else "y" for i in s]
    right = bool(plain) and X.same_knowledge([N.exprs[i] for i in plain[0]], true, x)
    y, a, b = len(N.exprs), N.exprs.index(("x", 0)), N.exprs.index(("x", 1))
    return dict(why=why, middle=names(plain[0]) if plain else None, right=right, theory=THEORY[case], agrees=(right if THEORY[case] == "right" else why == THEORY[case]),
                error={"y": N.error(l, [y]), "a, y": N.error(l, [a, y]), "b, y": N.error(l, [b, y])})


def reading(rows):
    out = collections.defaultdict(list)
    for r in rows:
        out[r["case"], r["own"]].append(r)
    return "\n".join(f"{c} | {own} | theory {q[0]['theory']} | agrees {sum(r['agrees'] for r in q)} of {len(q)} | {[(r['why'], r['middle']) for r in q]} | y {q[0]['error']['y']:.4f}" for (c, own), q in out.items())


def verdict(rows):
    """How many of the 10 networks of each prediction agree with it; 8 are needed. Every network counts, also if it learned badly."""
    return {c: sum(r["agrees"] for r in rows if r["case"] == c) for c in FORMULAS if c.startswith("new")}


def why_unused(i):
    """Diagnosis after the test, prediction 4. The layer keeps a·b, c and a, and a is not needed. What happens to the rest when a is moved to values that no input has?"""
    case = "new: ab, c, a; abc"
    state, last = FORMULAS[case]
    net = X.joined(case, i, FORMULAS)
    N = X.Net(net, seed=i, tests=1000)
    pick = lambda *names: [[X.show(e) for e in N.exprs].index(q) for q in names]
    s = pick("c", "(a * b)")
    sign = np.sign(N.bank[:, :1]), np.sign(N.test[:, :1])
    with_sign = X.neighbours(np.hstack([N.b[:, s], 9 * sign[0]]), np.hstack([N.t[:, s], 9 * sign[1]]), X.NEAR)
    second = L.train(2, 64, i + 500, draw=lambda rng, n: state(O.inputs(rng, n)), goal=last)             # the rest alone: it can be given any a
    u = state(N.test)
    at = lambda a: X.rms(O.forward(second, np.stack([u[:, 0], u[:, 1], a], 1))[2] - last(u)[:, 0]) / N.range
    rng = np.random.default_rng(i)
    p, a = abs(u[:, 0]), u[:, 2]
    possible = rng.uniform(p, 1) * rng.choice([-1, 1], len(p))                                          # |a| is at least |a·b| in every real input
    return dict(i=i, error=N.error(1, s), error_with_sign=X.rms(N.rest(1, N.h[1][with_sign].mean(1)) - N.y) / N.range, a_same=at(a), a_other_possible=at(possible), a_half=at(a / 2), a_zero=at(0 * a),
                a_zero_by_size=[X.rms((O.forward(second, np.stack([u[:, 0], u[:, 1], 0 * a], 1))[2] - last(u)[:, 0])[(p >= lo) & (p < hi)]) / N.range for lo, hi in ((0, .1), (.1, .3), (.3, 1))])
