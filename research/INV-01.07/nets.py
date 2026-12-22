"""INV-01.07: tasks, hand-built networks with a known mechanism, and training. A network is a list of (W, b): ReLU hidden layers and a linear output."""
import numpy as np

LIB = {"a+b": lambda a, b: a + b, "a-b": lambda a, b: a - b, "b-a": lambda a, b: b - a, "a*b": lambda a, b: a * b,
       "max": np.maximum, "min": np.minimum, "a": lambda a, b: a, "b": lambda a, b: b}
TASKS = {"T1": ("a+b", "a*b"), "T2": ("a-b", "max")}  # (c > 0, c < 0)
WIDTH = 32


def inputs(rng, m):
    x = rng.uniform(-1, 1, (m, 3))
    x[:, 2] = rng.uniform(0.2, 1, m) * rng.choice([-1, 1], m)
    return x


def target(task, x):
    f1, f0 = (LIB[k](x[:, 0], x[:, 1]) for k in TASKS[task])
    return np.where(x[:, 2] > 0, f1, f0)


def hidden(net, x):
    """Activations of every hidden layer."""
    out = []
    for W, b in net[:-1]:
        x = np.maximum(x @ W + b, 0)
        out.append(x)
    return out


def tail(net, layer, h):
    """Output of the network from the activations h of hidden layer `layer`; h may have extra leading axes."""
    for W, b in net[layer + 1:-1]:
        h = np.maximum(h @ W + b, 0)
    W, b = net[-1]
    return (h @ W + b)[..., 0]


def output(net, x):
    return tail(net, 0, hidden(net, x)[0])


# ---------------------------------------------------------------- known mechanisms (task T1)

def hand_built(kind):
    """Returns (net, true label of each unit per layer). K1: one role per unit. K2: two units serve both branches. K3: K1 plus a layer that mixes the branches.
    K4: the second layer always holds the product and adds a gated correction (its labels are those of K1 and do not apply to layer 2).
    K5: layer 2 holds the condition, the sum always and the product only while in use. K6: the reverse. Neither has labels.

    a*b = ((a+b)^2 - (a-b)^2) / 4, each square interpolated linearly between 0, .5, 1, 1.5 and 2.
    Second layer: relu(±sum + 2(g-1)) and relu(±product - 2g), with g = 1 if c > 0 and 0 otherwise.
    """
    W1, b1, W2 = np.zeros((3, WIDTH)), np.zeros(WIDTH), np.zeros((WIDTH, WIDTH))
    b2 = np.zeros(WIDTH)
    lab1, lab2 = ["none"] * WIDTH, ["none"] * WIDTH
    SP, SM, PP, PM = 0, 1, 2, 3  # second-layer units: + and - part of the sum, + and - part of the product
    b1[:2], W1[2, :2] = (0.5, -0.5), 2.5  # g = relu(2.5c + .5) - relu(2.5c - .5)
    for i, s in ((0, 1), (1, -1)):
        lab1[i] = "gate"
        W2[i, [SP, SM]] = 2 * s
        W2[i, [PP, PM]] = -2 * s
    b2[[SP, SM]] = -2
    k = 2
    for sb, sq in ((1, 1), (-1, -1)):           # (a+b)^2 and -(a-b)^2
        for sign in (1, -1):
            for t, slope in ((0, 0.5), (0.5, 1), (1, 1), (1.5, 1)):
                W1[:2, k], b1[k], lab1[k] = (sign, sign * sb), -t, "neg"
                W2[k, PP], W2[k, PM] = sq * slope / 4, -sq * slope / 4
                if t == 0 and sb == 1:
                    j = k
                    if kind != "K2":            # K1 computes the sum with its own copy of these units
                        j = WIDTH - (1 if sign == 1 else 2)
                        W1[:2, j], b1[j], lab1[j] = (sign, sign), 0, "pos"
                    else:
                        lab1[k] = "shared"
                    W2[j, SP] += sign
                    W2[j, SM] -= sign
                k += 1
    if kind == "K4":                            # product always computed, plus a gated correction: relu(±product) and relu(±(sum - product) + 4(g-1))
        prod, plus = W2[:, PP].copy(), W2[:, SP].copy()
        prod[:2], plus[:2] = 0, 0
        W2[:] = 0
        W2[:, SP], W2[:, SM], W2[:, PP], W2[:, PM] = prod, -prod, plus - prod, prod - plus
        W2[0, [PP, PM]], W2[1, [PP, PM]] = 4, -4
        b2[:] = 0
        b2[[PP, PM]] = -4
    if kind in ("K5", "K6"):                    # the condition and both branches reach layer 2, but one branch is switched off when unused; layer 3 selects
        G, prod, plus = 4, W2[:, PP].copy(), W2[:, SP].copy()
        prod[:2], plus[:2] = 0, 0
        W2[:], b2[:] = 0, 0
        W2[[0, 1], G] = 1, -1
        W2[:, SP], W2[:, SM], W2[:, PP], W2[:, PM] = plus, -plus, prod, -prod
        W3, b3 = np.zeros((WIDTH, WIDTH)), np.zeros(WIDTH)
        W3[SP, [SP, SM]] = W3[PP, [PP, PM]] = 1, -1
        W3[SM, [SP, SM]] = W3[PM, [PP, PM]] = -1, 1
        W3[G, [SP, SM, PP, PM]], b3[[SP, SM]] = (2, 2, -2, -2), -2
        if kind == "K5":
            W2[0, [PP, PM]], W2[1, [PP, PM]] = -2, 2
        else:
            W2[0, [SP, SM]], W2[1, [SP, SM]], b2[[SP, SM]] = 2, -2, -2
        V = np.zeros((WIDTH, 1))
        V[[SP, SM, PP, PM], 0] = 1, -1, 1, -1
        return [(W1, b1), (W2, b2), (W3, b3), (V, np.zeros(1))], None
    lab2[SP] = lab2[SM] = "pos"
    lab2[PP] = lab2[PM] = "neg"
    V = np.zeros((WIDTH, 1))
    V[[SP, SM, PP, PM], 0] = 1, -1, 1, -1
    net = [(W1, b1), (W2, b2)]
    if kind != "K3":
        return net + [(V, np.zeros(1))], [lab1, lab2]
    Q = np.linalg.qr(np.random.default_rng(7).normal(size=(WIDTH, WIDTH)))[0]
    bias = np.full(WIDTH, 5.0)                  # keeps every unit in its linear range: the layer is an exact rotation
    return net + [(Q, bias), (Q.T @ V, -(bias @ Q.T @ V))], [lab1, lab2, ["mixed"] * WIDTH]


# ---------------------------------------------------------------- training

def init(rng):
    sizes = (3, WIDTH, WIDTH, 1)
    return [(rng.normal(0, np.sqrt(2 / n), (n, m)), np.zeros(m)) for n, m in zip(sizes, sizes[1:])]


def train(task, seed, steps=20000, batch=512, lr=3e-3):
    """Adam on squared error with a cosine learning rate."""
    rng = np.random.default_rng([seed, 107])
    net = init(rng)
    p = [q for layer in net for q in layer]
    m, v = [np.zeros_like(q) for q in p], [np.zeros_like(q) for q in p]
    for t in range(1, steps + 1):
        x = inputs(rng, batch)
        h = [x] + hidden(net, x)
        g = 2 * (h[-1] @ p[-2] + p[-1] - target(task, x)[:, None]) / batch
        grads = []
        for i in range(len(net) - 1, -1, -1):
            grads = [h[i].T @ g, g.sum(0)] + grads
            if i:
                g = (g @ net[i][0].T) * (h[i] > 0)
        rate = lr * 0.5 * (1 + np.cos(np.pi * t / steps))
        for q, d, mi, vi in zip(p, grads, m, v):   # in place: net shares these arrays
            mi += 0.1 * (d - mi)
            vi += 0.001 * (d * d - vi)
            q -= rate * (mi / (1 - 0.9 ** t)) / (np.sqrt(vi / (1 - 0.999 ** t)) + 1e-8)
    return net


def rmse(net, task, seed=1):
    x = inputs(np.random.default_rng([seed, 1070]), 20000)
    return float(np.sqrt(np.mean((output(net, x) - target(task, x)) ** 2)))
