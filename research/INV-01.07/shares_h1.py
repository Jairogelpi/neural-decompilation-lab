"""INV-01.07, H1: do the bounds of shares.py refute false mechanisms without refuting the true one? See SHARES_H1.md.
Usage: modal run research/INV-02/modal_exploratory.py --what h1"""
import numpy as np

import nets as N
import shares as S

LIMIT, NOISE = 0.2, 0.01
OPS = {"a+b": [1, 0, 0], "a-b": [0, 1, 0], "a*b": [0, 0, 1]}                       # coefficients on a + b, a - b, a * b
ARMS = {"main": 100, "pairs16": 20, "pairs32": 20, "pairs64": 20, "rotated": 20}
JOBS = [(arm, i) for arm, n in ARMS.items() for i in range(n)]                    # development: indices from 1000


def build(arm, i, attempt=0):
    """A network whose last step is part + rest, with the mechanism A, B or C, and what could confuse the analysis:
    copies of units, scales, unused units, pairs of units that cancel each other, a random order and noise in every weight. A new attempt only draws the noise again, 20 % smaller."""
    rng, noise = np.random.default_rng([20261223, list(ARMS).index(arm), i]), np.random.default_rng([20261223, list(ARMS).index(arm), i, 1 + attempt])
    level = NOISE * .8 ** attempt
    f1, f0 = rng.choice(list(OPS), 2, replace=False)                               # c > 0, c < 0
    truth, u1, u0 = "ABC"[i % 3], np.array(OPS[f1], float), np.array(OPS[f0], float)
    steps = {"A": [(u1, 1), (u0, -1)], "B": [(u0, 0), (u1 - u0, 1)], "C": [(u1, 0), (u0 - u1, -1)]}[truth]     # (expression, 0 always, 1 while c > 0, -1 while c < 0)
    W1, b1 = np.zeros((3, 18)), np.zeros(18)
    b1[:2], W1[2, :2] = (.5, -.5), 2.5                                             # g = relu(2.5c + .5) - relu(2.5c - .5)
    read, k = np.zeros((18, 3)), 2                                                 # a + b, a - b and a * b from layer 1, as in nets.hand_built
    for q, sb in enumerate((1, -1)):
        for sign in (1, -1):
            for t, slope in ((0, .5), (.5, 1), (1, 1), (1.5, 1)):
                W1[:2, k], b1[k], read[k, 2] = (sign, sign * sb), -t, sb * slope / 4
                if t == 0:
                    read[k, q] = sign
                k += 1
    col, bias, out = [], [], []
    for e, when in steps:
        for sign in (1, -1):
            w = sign * read @ e
            w[0], w[1] = 4 * when, -4 * when
            for share in rng.dirichlet(np.ones(rng.integers(1, 4))):
                col.append(w), bias.append(-4. if when == 1 else 0.), out.append(sign * share)
    x = N.inputs(rng, 2000)
    h1 = np.maximum(x @ W1 + b1, 0)

    def random_unit():
        w = rng.normal(size=18)
        c = -float(np.quantile(h1 @ w, rng.uniform(.1, .7)))
        top = np.maximum(h1 @ w + c, 0).max()
        return w / top, c / top                                                    # its largest activation is about 1

    for _ in range(rng.integers(0, 9)):                                            # units with no effect on the output
        w, c = random_unit()
        col.append(w), bias.append(c), out.append(0.)
    for _ in range(int(arm[5:]) if arm.startswith("pairs") else rng.integers(0, 9)):     # pairs that cancel
        (w, c), v = random_unit(), rng.uniform(.1, 1)
        col += [w, w]
        bias += [c, c]
        out += [v, -v]
    order, scale = rng.permutation(len(col)), np.exp(rng.normal(0, .5, len(col)))
    W2, b2, V = (np.array(col).T * scale)[:, order], (np.array(bias) * scale)[order], (np.array(out) / scale)[order][:, None]
    net = [(W1, b1), (W2, b2), (V, np.zeros(1))]
    net = [(W * (1 + level * noise.normal(size=W.shape)), b * (1 + level * noise.normal(size=b.shape))) for W, b in net]
    if arm == "rotated":                                                           # as K3: the same mechanism behind a rotation
        n = W2.shape[1]
        R, shift = np.linalg.qr(rng.normal(size=(n, n)))[0], np.full(n, 60.)
        net = net[:2] + [(R, shift), (R.T @ net[2][0], net[2][1] - shift @ R.T @ net[2][0])]
    return net, truth, str(f1), str(f0)


def analyse(net, f1, f0):
    """Sees the network and the function it computes, never the mechanism."""
    x = S.points(np.random.default_rng(12))
    a, b, g = x[:, 0], x[:, 1], (x[:, 2] > 0) * 1.
    y1, y0 = N.LIB[f1](a, b), N.LIB[f0](a, b)
    h, v = N.hidden(net, x)[-1], net[-1][0][:, 0]
    return float(abs(N.output(net, x) - np.where(g > 0, y1, y0)).max()), {k: S.fit(h * v, p, 0, 1) for k, p in {"A": g * y1, "B": y0, "C": y1}.items()}


def run(job):
    arm, i = job
    for attempt in range(50):                                                      # noise can spoil a network: it must compute its function
        net, truth, f1, f0 = build(arm, i, attempt)
        error, bound = analyse(net, f1, f0)
        if error <= LIMIT / 2:
            break
    else:
        raise RuntimeError(f"no valid network for {job}")
    return dict(arm=arm, i=i, attempts=attempt + 1, truth=truth, f1=f1, f0=f0, units=len(net[-1][0]), error=error, bound=bound,
                true_refuted=bound[truth] > LIMIT, false_kept=[k for k, q in bound.items() if k != truth and q <= LIMIT])
