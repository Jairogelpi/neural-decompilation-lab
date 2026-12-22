"""INV-01.07 diagnosis: low-dimensional orthogonal directions for each program variable, learned by interchange (as in DAS), in plain numpy."""
from itertools import combinations

import numpy as np

import method as M
import nets as N

ORDER = {f: list(v.values()) for f, v in M.FORMS.items() if v}


def reflected(side, mirror):
    """Rival with another condition: each branch is the output at x or at its mirror image, whichever lies on that branch's side."""
    def rival(x, y, f1, f0):
        s = side(x) > 0
        yx, ym = y(x), y(mirror(x))
        return np.where(s, yx, ym), np.where(s, ym, yx), s.astype(float)
    return rival


# Functionally exact, like the right program, but with a different condition or different unused branches, and branches that really differ.
RIVALS = {
    "a>0": reflected(lambda x: x[:, 0], lambda x: x * [-1, 1, 1]),
    "b>0": reflected(lambda x: x[:, 1], lambda x: x * [1, -1, 1]),
    "a+b>0": reflected(lambda x: x[:, 0] + x[:, 1], lambda x: np.stack([-x[:, 1], -x[:, 0], x[:, 2]], 1)),
    "unused": lambda x, y, f1, f0: (np.where(x[:, 2] > 0, f1, x[:, 0] - x[:, 1]), np.where(x[:, 2] > 0, np.maximum(x[:, 0], x[:, 1]), f0), (x[:, 2] > 0).astype(float)),
}


def program(net, ops=None, wrong=False):
    """x -> values of every variable. ops=None: exact program built from the network's own outputs (for untrained networks).
    wrong=True: the condition is a > 0 and each branch is the whole output, which is also functionally exact. wrong=name: one of RIVALS."""
    def f(x):
        if ops is None:
            up, down = x.copy(), x.copy()
            up[:, 2], down[:, 2] = np.abs(x[:, 2]), -np.abs(x[:, 2])
            f1, f0, g = N.output(net, up), N.output(net, down), (x[:, 2] > 0).astype(float)
        else:
            f1, f0 = (N.LIB[k](x[:, 0], x[:, 1]) for k in ops)
            g = (x[:, 2] > 0).astype(float)
        if wrong in RIVALS:
            y = (lambda z: N.output(net, z)) if ops is None else (lambda z: M.readout("select", M.variables(z, ops)))
            f1, f0, g = RIVALS[wrong](x, y, f1, f0)
        elif wrong:
            f1 = f0 = g * f1 + (1 - g) * f0
            g = (x[:, 0] > 0).astype(float)
        return {"g": g, "f1": f1, "f0": f0, "d1": f1 - f0, "d0": f0 - f1, "g*f1": g * f1, "(1-g)*f0": (1 - g) * f0, "g*d1": g * (f1 - f0), "(1-g)*d0": (1 - g) * (f0 - f1)}
    return f


def tail_grad(net, layer, h):
    """Output from hidden layer `layer` and a function that maps d loss / d output to d loss / d h."""
    on = []
    for W, b in net[layer + 1:-1]:
        h = h @ W + b
        on.append(h > 0)
        h = np.maximum(h, 0)
    V, d = net[-1]

    def back(g):
        g = g[:, None] * V[:, 0]
        for (W, _), s in zip(net[layer + 1:-1][::-1], on[::-1]):
            g = (g * s) @ W.T
        return g
    return (h @ V + d)[:, 0], back


def retract(R):
    Q, r = np.linalg.qr(R)
    return Q * np.where(np.diag(r) < 0, -1, 1)


def optimise(loss_grad, shape, rng, starts, steps, lr):
    """Adam on orthonormal matrices; keeps the start with the lowest loss over the last 200 steps. loss_grad(R) -> loss, gradient."""
    best = (np.inf, None)
    for _ in range(starts):
        R = retract(rng.normal(size=shape))
        m, v, trace = np.zeros_like(R), 0.0, []
        for t in range(1, steps + 1):
            total, grad = loss_grad(R)
            sym = R.T @ grad
            grad = grad - R @ (sym + sym.T) / 2                    # component tangent to the orthonormal matrices
            m += 0.1 * (grad - m)
            v += 0.001 * (np.mean(grad * grad) - v)                # one step size for all entries, so rotated problems are equally hard
            rate = lr * 0.5 * (1 + np.cos(np.pi * t / steps))
            R = retract(R - rate * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8))
            trace.append(total)
        loss = float(np.mean(trace[-200:]))
        if loss < best[0]:
            best = loss, R
    return best[1], best[0]


def learn(net, layer, form, prog, k, rng, starts=3, steps=2000, batch=512, pool=4000, lr=0.03):
    """Orthonormal R (units, variables * k). Learns only from single-variable interchanges and from replacing the rest of the space."""
    names, nv = ORDER[form], len(ORDER[form])
    x = N.inputs(rng, pool)
    H, var = N.hidden(net, x)[layer], prog(x)
    base = N.tail(net, layer, H)
    y0 = M.readout(form, var)

    def loss_grad(R):
        i, j = rng.integers(0, pool, (2, batch))
        D, grad, total = H[j] - H[i], np.zeros_like(R), 0.0
        for q in range(nv + 1):
            rest = q == nv
            cols = slice(None) if rest else slice(q * k, (q + 1) * k)
            B = R[:, cols]
            part = (D @ B) @ B.T
            out, back = tail_grad(net, layer, H[i] + (D - part if rest else part))
            goal = base[i]
            if not rest:
                goal = goal + M.readout(form, {a: (b[j] if a == names[q] else b[i]) for a, b in var.items()}) - y0[i]
            err = out - goal
            total += np.mean(err ** 2)
            G = back(2 * err / batch)
            grad[:, cols] += (-1 if rest else 1) * (D.T @ (G @ B) + G.T @ (D @ B))
        return total, grad
    return optimise(loss_grad, (H.shape[1], nv * k), rng, starts, steps, lr)


def test(net, layer, form, prog, R, k, rng, n=2000):
    """New inputs. 'single': one variable, or the rest of the space. 'pair': two variables from two different sources (never used in learning)."""
    names, nv = ORDER[form], len(ORDER[form])
    out = {}
    for kind, sets in (("single", [(q,) for q in range(nv)] + [()]), ("pair", list(combinations(range(nv), 2)))):
        rows = []
        for s in sets:
            x = N.inputs(rng, n)
            h, var = N.hidden(net, x)[layer], prog(x)
            new, swapped = h.copy(), dict(var)
            if not s:                                              # everything outside the blocks
                D = N.hidden(net, N.inputs(rng, n))[layer] - h
                new = h + D - (D @ R) @ R.T
            for q in s:
                src = N.inputs(rng, n)
                B = R[:, q * k:(q + 1) * k]
                new = new + ((N.hidden(net, src)[layer] - h) @ B) @ B.T
                swapped[names[q]] = prog(src)[names[q]]
            base = N.tail(net, layer, h)
            rows.append((base, N.tail(net, layer, new), base + M.readout(form, swapped) - M.readout(form, var)))
        out[kind] = M.score(*(np.concatenate(c) for c in zip(*rows)))
    return out
