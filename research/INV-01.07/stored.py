"""INV-01.07 revision 4: is the unused branch stored in a layer? Two-step interchange with learned directions (see DESIGN_R4.md)."""
import numpy as np

import directions as D
import method as M
import nets as N

# What the output must become in step 2. "right": the network's own output for s with the condition flipped. The others are false contents.
CONTENT = {"right": None, "a-b": N.LIB["a-b"], "max": N.LIB["max"], "a": N.LIB["a"], "b": N.LIB["b"]}


def side(rng, n, sign):
    x = N.inputs(rng, n)
    x[:, 2] = sign * np.abs(x[:, 2])
    return x


def content(net, name, z, sign):
    """Value of the unused branch at z when the condition takes the other side."""
    if CONTENT[name] is not None:
        return CONTENT[name](z[:, 0], z[:, 1])
    z = z.copy()
    z[:, 2] = -sign * np.abs(z[:, 2])
    return N.output(net, z)


def learn(net, layer, sign, name, k, rng, starts=3, steps=2000, batch=512, pool=4000, lr=0.03):
    """R = [U, G], k columns each. x and s are on the side `sign`, t on the other one."""
    on, off = side(rng, pool, sign), side(rng, pool, -sign)
    H, T = N.hidden(net, on)[layer], N.hidden(net, off)[layer]
    y, goal = N.output(net, on), content(net, name, on, sign)

    def loss_grad(R):
        i, j, l = rng.integers(0, pool, (3, batch))
        U, G = R[:, :k], R[:, k:]
        Du, Dg, grad, total = H[j] - H[i], T[l] - H[i], np.zeros_like(R), 0.0
        one = H[i] + (Du @ U) @ U.T
        for h, target, both in ((one, y[i], False), (one + (Dg @ G) @ G.T, goal[j], True)):
            out, back = D.tail_grad(net, layer, h)
            err = out - target
            total += np.mean(err ** 2)
            g = back(2 * err / batch)
            grad[:, :k] += Du.T @ (g @ U) + g.T @ (Du @ U)
            if both:
                grad[:, k:] += Dg.T @ (g @ G) + g.T @ (Dg @ G)
        return total, grad
    return D.optimise(loss_grad, (H.shape[1], 2 * k), rng, starts, steps, lr)


def test(net, layer, sign, name, R, k, rng, n=20000):
    """Storage score on new inputs: share of the cases with a different content in which both steps are right."""
    x, s, t = side(rng, n, sign), side(rng, n, sign), side(rng, n, -sign)
    h, hs, ht = (N.hidden(net, z)[layer] for z in (x, s, t))
    U, G = R[:, :k], R[:, k:]
    W = net[layer + 1][0]
    left, sv, _ = np.linalg.svd(W)
    read = left[:, :len(sv)][:, sv > 1e-9 * sv[0]]                 # what the next layer reads
    want, far = content(net, name, s, sign), np.abs(content(net, name, s, sign) - content(net, name, x, sign)) > M.TOL
    out = dict(cases=float(far.mean()))
    for key, step in (("", (hs - h) @ U @ U.T), ("_read_only", (hs - h) @ read @ read.T @ U @ U.T)):   # read_only: the inserted value may not come from what the next layer ignores
        one = h + step
        ok1 = np.abs(N.tail(net, layer, one) - N.output(net, x)) <= M.TOL
        ok2 = np.abs(N.tail(net, layer, one + (ht - h) @ G @ G.T) - want) <= M.TOL
        out.update({"score" + key: float((ok1 & ok2)[far].mean()), "step1" + key: float(ok1[far].mean()), "step2" + key: float(ok2[far].mean())})
    return out
