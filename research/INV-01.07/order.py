"""INV-01.07, H4: in which order does a network compute y = s a b, with s = sign(c)? See H4.md.
At each layer, which inputs with the same output have already become the same for the rest of the network?
Usage: modal run research/INV-02/modal_exploratory.py --what h4_dev | h4"""
import numpy as np

NOISE, FLOOR, KEEP, REFUTE = 0.005, 0.02, 0.25, 0.5
MOVES = ("flip_b", "flip_a", "flip_ab", "stretch")                  # all keep y: (a,-b,-s), (-a,b,-s), (-a,-b,s), (ta,b/t,s)
PROGRAMS = {                                                        # moves that do not change the state of the program at its middle step
    "A": ("flip_b",),                                               # (a, s b): choose the sign of b, then multiply
    "B": ("flip_ab", "stretch"),                                    # (a b, s): multiply, then choose the sign
    "C": ("flip_a",),                                               # (s a, b): choose the sign of a, then multiply
    "D": ("flip_b", "flip_a", "flip_ab")}                           # (|a|, |b|, sign of y): remove the signs. Never the true one
MAIN = ("base", "rotated", "redundant", "both", "extra")
ARMS = MAIN + ("mixture", "random", "folded", "early", "noisy")
LIMIT = dict.fromkeys(ARMS, .015) | {"random": .05, "noisy": .05}      # largest error allowed in a network (y has standard deviation 0.33)
JOBS = [(arm, i) for arm in ARMS for i in range(30)]                # development: indices from 1000


def target(x):
    return np.sign(x[:, 2]) * x[:, 0] * x[:, 1]


def inputs(rng, n):
    return np.stack([rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), rng.uniform(.2, 1, n) * rng.choice([-1, 1], n)], 1)


def pairs(rng, move, n):
    """Pairs of inputs with the same y. The size of c is drawn again, so it never tells them apart by itself."""
    x = np.zeros((0, 4))
    while len(x) < n:
        a, b = rng.uniform(.3, 1, (2, 4 * n))
        q = rng.uniform(.3, 1, 4 * n)
        r = a * b / q
        x = np.vstack([x, np.stack([a, b, q, r], 1)[(r >= .3) & (r <= 1) & (abs(np.log(q / a)) > np.log(1.5))]])
    a, b, q, r = x[:n].T
    a, b, s = a * (i := rng.choice([-1, 1], n)), b * (j := rng.choice([-1, 1], n)), rng.choice([-1, 1], n)
    a2, b2, s2 = {"flip_b": (a, -b, -s), "flip_a": (-a, b, -s), "flip_ab": (-a, -b, s), "stretch": (i * q, j * r, s)}[move]
    return np.stack([a, b, s * rng.uniform(.2, 1, n)], 1), np.stack([a2, b2, s2 * rng.uniform(.2, 1, n)], 1)


# ---------------------------------------------------------------- networks: hidden layers (W, b, R) with h = relu(h W + b) R, and (W, b)

def forward(net, x):
    hs, on = [], []
    for W, b, R in net[:-1]:
        z = x @ W + b
        on.append(z > 0)
        x = np.maximum(z, 0) @ R
        hs.append(x)
    return hs, on, (x @ net[-1][0] + net[-1][1])[:, 0]


def gradients(net, x):
    """Gradient of the output with respect to each hidden layer, at the points x."""
    _, on, _ = forward(net, x)
    g, out = np.tile(net[-1][0][:, 0], (len(x), 1)), []
    for (W, _, R), o in zip(net[-2::-1], on[::-1]):
        out.append(g)
        g = (g @ R.T * o) @ W.T
    return out[::-1]


KNOTS = np.arange(0, 2, .25)


def product(read_p, read_q):
    """Units for p q = ((p + q)^2 - (p - q)^2) / 4, each square by straight pieces of width 1/4. Returns input weights, biases and output weights."""
    W, b, v = [], [], []
    for sq in (1, -1):
        for sign in (1, -1):
            for t in KNOTS:
                W.append(sign * (read_p + sq * read_q)), b.append(-t), v.append(sq * (.25 if t == 0 else .5) / 4)
    return np.array(W).T, np.array(b), np.array(v)


def gate(read_v, read_g, M):
    """s v from v and g in {0, 1}, with s = 2 g - 1 and |v| < M."""
    W = np.stack([read_v - 0 * read_g, -read_v, read_v, -read_v], 1) + M * np.stack([read_g, read_g, -read_g, -read_g], 1)
    return W, np.array([-M, -M, 0., 0.]), np.array([1., -1, -1, 1])


def plain(truth, rng):
    """The three orders, by hand. C is A with a and b exchanged."""
    M = rng.uniform(1.5, 3)
    if truth == "B":
        W, b, v = product(np.eye(3)[0], np.eye(3)[1])
        n = len(v)
        W1, b1 = np.hstack([W, np.outer(np.eye(3)[2], [5, 5])]), np.append(b, [.5, -.5])
        W2, b2, v2 = gate(np.append(v, [0, 0]), np.append(np.zeros(n), [1, -1]), M)
        return [(W1, b1), (W2, b2), (v2[:, None], np.zeros(1))]
    W1, b1 = np.zeros((3, 6)), np.array([0, 0, 0, 0, .5, -.5])
    first, second = (0, 1) if truth == "A" else (1, 0)
    W1[first, :2], W1[second, 2:4], W1[2, 4:] = (1, -1), (1, -1), 5
    G, bg, vg = gate(np.array([0, 0, 1., -1, 0, 0]), np.array([0, 0, 0, 0, 1., -1]), M)
    keep = np.array([[1., -1], [-1, 1], [0, 0], [0, 0], [0, 0], [0, 0]])           # both signs of the first input: no unit sits exactly at its corner
    W2, b2 = np.hstack([keep, G]), np.append([0, 0], bg)
    W3, b3, v3 = product(np.array([1., -1, 0, 0, 0, 0]), np.append([0, 0], vg))
    return [(W1, b1), (W2, b2), (W3, b3), (v3[:, None], np.zeros(1))]


def late_b(rng):
    """B one layer later: layer 1 only copies, layer 2 multiplies and keeps the gate, layer 3 chooses the sign."""
    W1, b1 = np.zeros((3, 6)), np.array([0, 0, 0, 0, .5, -.5])
    W1[0, :2], W1[1, 2:4], W1[2, 4:] = (1, -1), (1, -1), 5
    W, b, v = product(np.array([1., -1, 0, 0, 0, 0]), np.array([0, 0, 1., -1, 0, 0]))
    W2, b2 = np.hstack([W, np.array([[0, 0, 0, 0, 1., -1]]).T]), np.append(b, .5)                          # the gate plus .5, away from its corner
    G = np.append(np.zeros(len(v)), 1.)
    W3, b3, v3 = gate(np.append(v, 0), G, rng.uniform(1.5, 3))
    return [(W1, b1), (W2, b2), (W3, b3 - .5 * W3[-1]), (v3[:, None], np.zeros(1))]


def side_by_side(p, q):
    """The mean of two networks. The shorter one gets a layer that only passes its output on."""
    p, q = list(p), list(q)
    for n in (p, q):
        if len(n) < max(len(p), len(q)):
            W, b = n.pop()
            n += [(np.hstack([W, -W]), np.zeros(2)), (np.array([[1.], [-1]]), np.zeros(1))]
    out = []
    for i, ((W, b), (U, c)) in enumerate(zip(p, q)):
        if i == 0:
            out.append((np.hstack([W, U]), np.append(b, c)))
        elif i == len(p) - 1:
            out.append((np.vstack([W, U]) / 2, (b + c) / 2))
        else:
            out.append((np.block([[W, np.zeros((len(W), U.shape[1]))], [np.zeros((len(U), W.shape[1])), U]]), np.append(b, c)))
    return out


def with_pairs(net, count, rng):
    """In every hidden layer, `count` pairs of equal units with opposite weights."""
    net, x = [list(q) for q in net], inputs(rng, 2000)
    for l in range(len(net) - 1):
        h = x
        for W, b in net[:l]:
            h = np.maximum(h @ W + b, 0)
        w = rng.normal(size=(h.shape[1], count))
        c = -np.array([np.quantile(q, rng.uniform(.1, .7)) for q in (h @ w).T])
        top = np.maximum(h @ w + c, 0).max(0) + 1e-9
        v = rng.uniform(.1, 1, (count, net[l + 1][0].shape[1])) * rng.choice([-1, 1], (count, net[l + 1][0].shape[1]))
        net[l] = [np.hstack([net[l][0], w / top, w / top]), np.concatenate([net[l][1], c / top, c / top])]
        net[l + 1][0] = np.vstack([net[l + 1][0], v, -v])
    return net


def folded(net):
    """Only for B. The same function r = relu(a + b - .3) reaches the output twice, one from layer 1 and one computed again in layer 2, and cancels.
    The pair is related by a curve and not by a line, so gradients at layer 1 see it although it has no effect."""
    (W1, b1), (W2, b2), (W3, b3) = net
    n = W2.shape[0]
    W1, b1 = np.hstack([W1, np.array([[1, 1, 0.]]).T]), np.append(b1, -.3)
    k = len(KNOTS)                                                  # a + b is relu(a + b) - relu(-a - b), the first unit of the first two groups
    again = np.zeros(n + 1)
    again[0], again[k] = 1, -1
    W2 = np.hstack([np.vstack([W2, np.zeros(W2.shape[1])]), np.eye(n + 1)[:, -1:], again[:, None]])
    return [(W1, b1), (W2, np.append(b2, [0, -.3])), (np.vstack([W3, [[1.], [-1]]]), b3)]


def random_network(rng):
    """Random hidden layers; only the last weights are fitted. It computes y without any designed order."""
    sizes, net, x = (3, 300, 300, 300), [], inputs(rng, 6000)
    h = x
    for n, m in zip(sizes, sizes[1:]):
        W, b = rng.normal(0, np.sqrt(2 / n) if n > 3 else 1.5, (n, m)), rng.uniform(-1, 1, m)
        net.append((W, b))
        h = np.maximum(h @ W + b, 0)
    H = np.hstack([h, np.ones((len(h), 1))])
    v = np.linalg.solve(H.T @ H + 1e-3 * np.eye(H.shape[1]), H.T @ target(x))
    return net + [(v[:-1, None], v[-1:])]


def build(arm, i, attempt=0):
    rng, noise = np.random.default_rng([20261224, ARMS.index(arm), i]), np.random.default_rng([20261224, ARMS.index(arm), i, 1 + attempt])
    truth = "ABC"[i % 3]
    if arm == "random":
        truth, net = None, random_network(np.random.default_rng([20261224, i, 7 + attempt]))
    elif arm in ("mixture", "early"):                               # half of the output by each of two orders, at the same layer; `early`: B ends one layer before
        make = lambda t: late_b(rng) if t == "B" and arm == "mixture" else plain(t, rng)
        truth, net = None, side_by_side(*(make(t) for t in {"A": "AB", "B": "BC", "C": "AC" if arm == "mixture" else "AB"}[truth]))
    else:
        net = plain("B" if arm == "folded" else truth, rng)
        truth = "B" if arm == "folded" else truth
        if arm == "folded":
            net = folded(net)
    if arm in ("redundant", "both", "noisy"):
        net = with_pairs(net, 64, rng)
    net = [[W.copy(), b.copy()] for W, b in net]
    for l in range(len(net) - 1):                                   # random order and scale of the units
        m = net[l][0].shape[1]
        order, scale = rng.permutation(m), np.exp(rng.normal(0, .5, m))
        net[l] = [(net[l][0] * scale)[:, order], (net[l][1] * scale)[order]]
        net[l + 1][0] = (net[l + 1][0] / scale[:, None])[order]
    level = 0 if arm == "random" else NOISE * .8 ** attempt         # the random network is not touched after the fit
    net = [(W * (1 + level * noise.normal(size=W.shape)), b * (1 + level * noise.normal(size=b.shape))) for W, b in net]
    if arm == "extra":                                              # after every hidden layer, another one that only mixes and shifts
        out, x = [net[0]], inputs(rng, 2000)
        for l in range(1, len(net)):
            m = net[l][0].shape[0]
            h = x
            for W, b in net[:l]:
                h = np.maximum(h @ W + b, 0)
            Q = np.linalg.qr(rng.normal(size=(m, m)))[0]
            shift = np.full(m, 1.5 * abs(h @ Q).max() + 1)
            W, b = net[l]
            out += [(Q, shift), (Q.T @ W, b - shift @ Q.T @ W)]
        net = out
    hidden = [(W, b, np.eye(W.shape[1])) for W, b in net[:-1]]
    last = net[-1]
    if arm in ("rotated", "both"):                                  # any invertible change of coordinates with condition number up to 9
        hidden, before = [], None
        for W, b in net[:-1]:
            m = W.shape[1]
            Q, P, d = np.linalg.qr(rng.normal(size=(m, m)))[0], np.linalg.qr(rng.normal(size=(m, m)))[0], 3 ** rng.uniform(-1, 1, m)
            hidden.append((W if before is None else before @ W, b, Q * d @ P))
            before = P.T / d @ Q.T
        last = (before @ last[0], last[1])
    return hidden + [last], truth


# ---------------------------------------------------------------- analysis: sees the network and the four programs, never the truth

def fingerprint(net, kind="step", n=150, inputs=inputs, pairs=pairs, moves=MOVES):
    """For each layer and move: how far apart the two inputs of a pair (x, x') still are for the rest of the network, 1 = as two random inputs.
    step      root mean square, over points z, of T(h(z) + h(x) - h(x')) - T(h(z)), where T is the rest of the network
    gradient  the same with the gradient of T at h(z). It is the space U of INVARIANCE.md
    stored    plain distance between activations, whatever the network does with them"""
    rng = np.random.default_rng(12)
    z, x, x2 = inputs(rng, n), inputs(rng, n), inputs(rng, n)
    hz, _, y = forward(net, z)
    grads = gradients(net, z)

    def far(p, q):
        out = []
        for l, (u, v) in enumerate(zip(forward(net, p)[0], forward(net, q)[0])):
            d = u - v
            if kind == "step":
                r = forward(net[l + 1:], (hz[l][:, None] + d[None]).reshape(-1, d.shape[1]))[2].reshape(len(z), -1) - y[:, None]
            else:
                r = d.T if kind == "stored" else grads[l] @ d.T
            out.append(float(np.median(np.sqrt((r ** 2).mean(0)))))
        return np.array(out)
    unit = far(x, x2)
    out = {m: far(*pairs(rng, m, n)) / unit for m in moves}
    return [{m: float(out[m][l]) for m in moves} for l in range(len(unit))]


def scores(prints):
    """For each program, the best layer: moves it says are forgotten against moves it says are still visible. 0 = exactly its middle step, 1 = nothing like it.
    Differences no larger than those of the last layer, where only y is read, are the error of the network and count as nothing."""
    floor = max(FLOOR, *prints[-1].values())
    return {p: min((max(f[m] for m in same) + floor) / (min(f[m] for m in MOVES if m not in same) + floor) for f in prints) for p, same in PROGRAMS.items()}


def verdict(score):
    return {p: "kept" if s <= KEEP else "refuted" if s >= REFUTE else "undecided" for p, s in score.items()}


def run(job):
    arm, i = job
    for attempt in range(50):
        net, truth = build(arm, i, attempt)
        x = inputs(np.random.default_rng(5), 20000)
        error = float(np.sqrt(((forward(net, x)[2] - target(x)) ** 2).mean()))
        if error <= LIMIT[arm]:
            break
    else:
        raise RuntimeError(f"no valid network for {job}")
    row = dict(arm=arm, i=i, truth=truth, attempts=attempt + 1, rms=error, widths=[len(q[1]) for q in net[:-1]])
    for name in ("step", "gradient", "stored"):
        f = fingerprint(net, name)
        s = scores(f)
        row[name] = dict(layers=f, score=s, verdict=verdict(s))
    return row
