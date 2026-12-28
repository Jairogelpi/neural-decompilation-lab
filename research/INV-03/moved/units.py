"""The operations inside a step, found by asking the step only (theory/Theory/Folds.lean; the method is that of Rolnick and Kording 2020).
On a line the step is made of straight parts, and each corner is one unit: the jump of the slopes there is a_j l_j', and the point gives b_j.
What it cannot say is the side on which the unit is on: relu(u) and relu(-u) + u have the same corner."""
import sys
import numpy as np

def step(net):
    W, X, b, V, o = (np.array(q, float) for q in net[:5]); W = np.c_[W, X]
    return (lambda y: np.maximum(y @ W.T + b, 0) @ V.T + o), (W, b, V)

def corners(f, y, d, lo, hi, tol=1e-7):
    """Places of the line y + t d where the slope changes."""
    g = lambda t: f(y + np.multiply.outer(np.atleast_1d(t), d)); out = []
    def look(lo, hi, deep):
        a, m, b, p, q = g([lo, (lo + hi) / 2, hi, lo + .3 * (hi - lo), lo + .77 * (hi - lo)]); size = abs(b - a).max() + 1e-9
        if max(abs(a + b - 2 * m).max(), abs(a + .3 * (b - a) - p).max(), abs(a + .77 * (b - a) - q).max()) < 1e-11 + 1e-12 * size: return
        if hi - lo < tol or deep > 60: out.append((lo + hi) / 2); return
        c = lo + (hi - lo) * .4871; look(lo, c, deep + 1); look(c, hi, deep + 1)
    look(lo, hi, 0); return out

def units(f, dim, rng, lines=40, wide=60.):
    """Each unit as direction, place and what it writes, if two different lines see it."""
    found = []
    slopes = lambda y, e: np.stack([(f(y + e * v) - f(y - e * v)) / (2 * e) for v in np.eye(dim)], 1)
    for _ in range(lines):
        y, d = rng.normal(0, 1, dim), rng.normal(0, 1, dim)
        for t in corners(f, y, d, -wide, wide):
            far = 2e-5; jump = slopes(y + (t + far) * d, 1e-6) - slopes(y + (t - far) * d, 1e-6); u, s, v = np.linalg.svd(jump)
            if s[0] < 1e-6 or s[1] > 1e-3 * s[0]: continue             # two folds too near: another line will see them apart
            l = v[0]; a = u[:, 0] * s[0]
            if l @ d < 0: l, a = -l, -a
            b = -l @ (y + t * d); k = np.argmax(abs(l)); q = np.sign(l[k]); l, b = l * q, b * q; a = a * q * np.sign(q)
            same = [i for i, (w, c, _, _) in enumerate(found) if abs(l - w).max() < 1e-3 and abs(b - c) < 1e-3 * (1 + abs(b))]
            if same: found[same[0]][3] += 1
            else: found.append([l, b, a, 1])
    return [q[:3] for q in found if q[3] > 1]                          # one line can be deceived by two folds together, and two lines not in the same way

def compare(net, rng):
    """How many units of the network were found, and how many found are not of the network. The weights are only looked at here."""
    f, (W, b, V) = step(net); got = units(f, W.shape[1], rng); size = np.linalg.norm(W, axis=1); L, B, A = W / size[:, None], b / size, V.T * size[:, None]; hit = set(); extra = 0
    for l, c, a in got:
        e = [min(max(abs(L[j] - s * l).max(), abs(B[j] - s * c) / (1 + abs(c)), abs(abs(A[j]) - abs(a)).max() / (abs(A[j]).max() + 1e-9)) for s in (1, -1)) for j in range(len(b))]; j = int(np.argmin(e))
        if e[j] < 1e-2: hit.add(j)
        else: extra += 1
    return len(hit), len(b), extra, int((abs(A).max(1) < 1e-5).sum())

if __name__ == "__main__":
    from evaluate import networks
    tot = np.zeros(4, int); full = 0; R = [r for g in sys.argv[1:] for r in networks(g)]
    for i, r in enumerate(R):
        q = compare(r["net"], np.random.default_rng(i)); tot += q; full += q[0] + q[3] >= q[1] and q[2] == 0; print(r["id"], "found %d of %d, not of the network %d, write nothing %d" % q, flush=True)
    print("networks", len(R), "all units found in", full, "| units", tot.tolist())
