"""INV-03 (theory/COMMON.md): the small program inside any smooth network, and its proof by a finite number of runs (enough.py).
What all networks share is not how they are made, but what they have to remember: the part of the memory that changes later answers. It is found by balancing (Moore 1981), from runs. A program of so few numbers is fitted, and proved for every input in [-1, 1] and every length from its input number b on.
Usage: python lens.py '{"nets": "sealed_eval", "first": 0, "last": 1}'"""
import json
import sys
import time

import numpy as np
from scipy.optimize import minimize

import decompile as D
from enough import SAFE, Jet, Near, Tube, cheb, code, enough, lengths, nodes, poly, table, value
from gates import full
from kinds import law_step, network

DEGREE = {1: 14, 2: 12, 3: 9, 4: 7, 5: 5}


def exponents(d, degree):
    rows = np.stack(np.meshgrid(*[np.arange(degree + 1)] * d, indexing="ij"), -1).reshape(-1, d)
    rows = rows[rows.sum(1) <= degree]
    return rows[np.argsort(rows.sum(1), kind="stable")]


def fitted(d, degree, z, y, force=1e-6):
    """A polynomial y(z) by least squares that prefers small numbers, more so in high degrees. As a table (rows, exponents of each variable)."""
    rows = exponents(d, degree)
    T = [cheb(np.clip(z[v], -1, 1), degree + 1) for v in range(d)]
    F = np.prod([T[v][rows[:, v]] for v in range(d)], 0)
    n = F.shape[1]
    A = F @ F.T / n + force * np.diag(4. ** np.maximum(rows.sum(1) - 1, 0) * (rows.sum(1) > 0)) + 1e-12 * np.eye(len(rows))
    C = np.zeros((len(y),) + (degree + 1,) * d)
    C[(slice(None),) + tuple(rows.T)] = np.linalg.solve(A, F @ y.T / n).T
    return C


def at(C, z):
    """A table at points z (variables, points)."""
    if C.ndim == 1:
        return np.repeat(C[:, None], np.shape(z)[1], 1)
    out = np.tensordot(C, cheb(z[-1], C.shape[-1]), (C.ndim - 1, 0))          # (rows, .., points)
    for v in range(C.ndim - 3, -1, -1):
        out = np.einsum("...kp,kp->...p", out, cheb(z[v], out.shape[-2]))
    return out


def pushes(rng, *shape):
    return rng.uniform(-1.5, 1.5, shape).clip(-1, 1)


def slope(step, h, x):
    """How the next memory moves with each number of the memory: (points, next, before). Exact to rounding: a step into the complex numbers."""
    return np.stack([step(h + 1e-30j * e[:, None], x).imag / 1e-30 for e in np.eye(len(h))], 1).transpose(2, 0, 1)


def matters(step, first, c, wide=1, many=16000, long=30, ahead=10, slope=slope):
    """Real memories, and the directions of the memory ordered by what they do to the next answers, in the size that the memories really have. Also that size: it does not change if the memory is written in other coordinates."""
    rng, m = np.random.default_rng(0), len(first)
    h = np.repeat(first[:, None], many, 1)
    for t in range(long):
        h = step(h, pushes(rng, wide, many))
    x, g = pushes(rng, ahead, wide, 2000), h[:, :2000]
    J, W = np.repeat(np.eye(m)[None], 2000, 0), 0.
    for t in range(ahead):
        J, g = slope(step, g, x[t]) @ J, step(g, x[t])
        a = np.einsum("oa,nab->nob", np.atleast_2d(c), J)
        W = W + np.einsum("noa,nob->ab", a, a) / 2000
    L = np.linalg.cholesky(np.cov(h) + 1e-10 * np.eye(m))
    w, U = np.linalg.eigh(L.T @ W @ L)
    order = np.argsort(-w)
    return h, np.linalg.solve(L.T, U[:, order]).T, np.sqrt(np.maximum(w[order], 0))


def program(step, h, V, force, wide=1, many=20000, cut=1e-3):
    """z' = law(z, x) for the numbers z = V h, and lift: a memory for each z. Fitted in all the box. None if the program does not stay in its box."""
    rng, d = np.random.default_rng(1), len(V)
    c = (h.max(1) + h.min(1)) / 2
    k, turned = abs(V @ (h - c[:, None])).max(1) * 1.01, d == 1
    for _ in range(20):
        see = lambda h: V @ (h - c[:, None]) / k[:, None]
        lift = fitted(d, DEGREE[d], see(h), h, force)
        z, x = pushes(rng, d, many), pushes(rng, wide, many)
        law = fitted(d + wide, DEGREE[d + wide], np.vstack([z, x]), see(step(at(lift, z), x)))
        law[abs(law) < cut] = 0.                                             # so that it can be read; the proof is of what is left
        if not turned:                                                       # in its own directions each number only forgets, and the box is easier to keep
            turned, A = True, np.array([law[(slice(None),) + tuple(int(v == q) for q in range(d + wide))] for v in range(d)]).T
            w, U = np.linalg.eig(A)
            if abs(w.imag).max() < 1e-6 and np.linalg.cond(U) < 20:
                V = np.linalg.solve(U.real, V / k[:, None])
                k = abs(V @ (h - c[:, None])).max(1) * 1.01
                continue
        top = np.array([lengths(law[i:i + 1], 1e-4, lambda v: abs(v[0]), 12)[0] for i in range(d)])
        if top.max() <= 1:
            return law, lift
        k = k * np.maximum(top * 1.005, 1)
    return None


def trimmed(C, least):
    """Without the last degrees that add up to less than `least`."""
    size = np.linalg.norm(C, axis=0)
    for j in range(size.ndim):
        s = np.cumsum(np.moveaxis(size, j, 0).reshape(size.shape[j], -1).sum(1)[::-1])[::-1]
        n = max(1, int((s > least / size.ndim).sum()))
        C, size = np.moveaxis(np.moveaxis(C, j + 1, 0)[:n], 0, j + 1), np.moveaxis(np.moveaxis(size, j, 0)[:n], 0, j)
    return C


def extend(step, lens, last, least):
    """The lens one input later, as a polynomial. Only a proposal: the proof measures how far it is."""
    M = [min(2 * n + 2, 20) for n in lens.shape[1:]] + [last]
    H = value(lens, [cheb(nodes(n), k) for n, k in zip(M, lens.shape[1:])])
    m = len(H)
    out = step(np.repeat(H.reshape(m, -1), last, 1), np.tile(nodes(last), H[0].size)[None])
    return trimmed(table(out.reshape([m] + M)), least)


def second(step, h, x, B, eps=1e-4):
    """The second slope of a step in the directions B: (points, next, i, j)."""
    m = len(h)
    out = np.zeros((h.shape[1], m, m, m))
    for i in range(m):
        for j in range(m):
            up, down = (step(h + eps * s * B[:, j:j + 1] + 1e-30j * B[:, i:i + 1], x).imag / 1e-30 for s in (1, -1))
            out[:, :, i, j] = ((up - down) / (2 * eps)).T
    return out


def bent(S):
    """At most the length of S[y, y] for |y| = 1, for each point."""
    S = S.reshape(len(S), S.shape[1], -1)
    return np.sqrt(np.linalg.eigvalsh(S @ S.transpose(0, 2, 1))[:, -1].clip(0))


def metric(R, J, S, c):
    """The norm |e| = |L' e| in which the rest ends smallest, for the answer c. From samples of the miss, the slope and the second slope; the proof measures it."""
    m = len(R)
    il = np.tril_indices(m)

    def low(q):
        L = np.zeros((m, m))
        L[il] = q
        L[np.arange(m), np.arange(m)] = np.exp(np.diag(L))
        return L
    soft = lambda v: np.exp(np.log(np.mean((v / v.max()) ** 24)) / 24) * v.max()

    def loss(q, part):
        L = low(q)
        L = L * np.linalg.norm(np.linalg.solve(L, c))                        # so that the answer moves at most |e|
        B = np.linalg.inv(L.T)
        turned = L.T @ J @ B
        a, b = 1.2 * soft(np.linalg.norm(L.T @ R, axis=0)) + 1e-3, 1.05 * soft(np.sqrt(np.linalg.eigvalsh(turned @ turned.transpose(0, 2, 1))[:, -1])) + .015  # what the proof adds to what is seen
        if b > .95:
            return 10 + 20 * b
        k = soft(bent(np.einsum('ea,nabc,bi,cj->neij', L.T, S, B, B, optimize=True))) / 1.7 * part
        room = (1 - b) ** 2 - 4 * k * a
        return np.log(2 * a / (1 - b + np.sqrt(room))) if room > 0 else 3 + np.log1p(-room / (1 - b) ** 2) * .5
    q = np.zeros(len(il[0]))
    for part in (.01, .1, 1, 1):
        q = minimize(loss, q, args=(part,), method="BFGS", options=dict(maxiter=20)).x
    L = low(q)
    return L * np.linalg.norm(np.linalg.solve(L, c)), float(np.exp(loss(q, 1)))


def seen(step, c, law, lens, many=1500):
    """From samples: the miss, the norm in which the rest is small, and how large the rest would be if the samples were all."""
    rng, d, q = np.random.default_rng(2), len(law), lens.ndim
    u = np.where(rng.random((q, many)) < .3, np.sign(pushes(rng, q, many)), pushes(rng, q, many))
    H = at(lens, u[:-1])
    R = step(H, u[-1:]) - at(lens, np.vstack([at(law, u[:d + 1]), u[d + 1:]]))
    return (R, u) + metric(R[:, :400], slope(step, H[:, :150], u[-1:, :150]), second(step, H[:, :40], u[-1:, :40], np.eye(len(c))), c)


def certificate(step, first, c, off, law, chain, u, L, out=None):
    """Everything that is proved, for one program and its lenses of 0 .. b inputs. One input at a time; its size is 1."""
    said, d, m, b, lens = dict(runs=0), len(law), len(first), len(chain) - 1, chain[-1]
    B = np.linalg.inv(L.T)                                                   # memory = lens + B y, |y| = |e|
    length, each = lambda v: np.linalg.norm(v, axis=0), lambda v: abs(v[0])

    def largest(f, M, least, norm, most=1e6, fine=10):
        """At most the length of the vector f of as many variables as M, in all their box, and the largest one seen at the nodes."""
        def at_grid(M):
            F = f([Near.variable(M, j) for j in range(len(M))])
            return F, np.linalg.norm(F.e.reshape(-1, len(M)), axis=0)
        found = enough(at_grid, M, least, most)
        if found is None:
            return np.inf, np.inf
        F, far, runs = found
        said["runs"] += runs
        V = F.V.reshape((-1,) + F.V.shape[-len(M):])
        return lengths(table(V), least / 2, norm, fine)[0] + far, float(norm(V.reshape(len(V), -1)).max())

    def play(z, x):
        for v in x:
            z = poly(law, z + [v])
            z = [z[i:i + 1] for i in range(d)]
        return z

    def slope1(v):
        """How L' memory moves with the rest, in the norm."""
        h, M = poly(lens, v[:-1]), v[0].V.shape[-len(v):]
        some = [L.T @ step(Jet(h, Jet(Near.constant(B[:, i:i + 2], M))), Jet(v[-1])).d.f for i in range(0, m, 2)]    # two directions at a time
        return Near(np.concatenate([q.V for q in some], 1), np.concatenate([q.e for q in some], 1))

    def later(order):
        def f(v):
            """The second slope (and the third), and what is left after them for each size of the rest."""
            M, still = v[0].V.shape[-len(v):], None
            for k in range(order, 1, -1):
                still = Jet(Near.constant(np.zeros((m,) * (k + 1)), M), still)
            h = Jet(poly(lens, v[:-1]), Jet(Near.constant(B, M), still))
            out = L.T @ step(Tube(h, np.zeros((m, len(rests))), rests), Tube(Jet(v[-1]), np.zeros((1, len(rests))), rests))
            left.append(length(out.left))
            return out.j.d.d.f if order == 2 else out.j.d.d.d.f
        return f
    start = [max(min(n + 1, 14), law.shape[j + 1] if j <= d else 0) for j, n in enumerate(lens.shape[1:])]
    R = step(at(lens, u[:-1]), u[-1:]) - at(lens, np.vstack([at(law, u[:d + 1]), u[d + 1:]]))
    miss, a = largest(lambda v: L.T @ (step(poly(lens, v[:-1]), v[-1]) - poly(lens, play(v[:d], v[d:d + 1]) + v[d + 1:])), start + [10], max(1e-3, .1 * length(L.T @ R).max()), length)
    said["miss"] = round(miss, 5), round(a, 5)
    if not miss < 1:
        return said | dict(why="miss")
    stretch, a = largest(slope1, [min(n, 8) for n in start] + [6], .02, lambda v: np.sqrt(np.linalg.eigvalsh(np.einsum("iap,ibp->pab", *[v.reshape(m, m, -1)] * 2))[:, -1]), 4e5, 12)
    said["stretch"] = round(stretch, 4), round(a, 4)
    if not stretch < 1:
        return said | dict(why="stretch")
    unfolded = lambda v: np.sqrt(np.linalg.eigvalsh(np.einsum("iap,ibp->pab", *[v.reshape(m, -1, v.shape[-1]).transpose(1, 0, 2)] * 2))[:, -1].clip(0))
    rests, left = np.geomspace(max(miss, 1e-4), 1.4, 120), []
    few, third = [min(n, 5) for n in start] + [5], 0.
    for order in (2, 3) if m < 6 else (2,):
        top, a = largest(later(order), few, .3 if order == 2 else 3., unfolded, 3e7 / m ** (order + 1), 5)
        said["bend" if order == 2 else "third"] = round(top, 2), round(a, 2)
        if not np.isfinite(top):
            return said | dict(why="bend")
        bend, third = (top, 0.) if order == 2 else (bend, top)
        room = rests[(miss + stretch * rests + bend / 2 * rests ** 2 + third / 6 * rests ** 3 + left[-1]) * SAFE <= rests]
        if len(room):
            break
    if not len(room):
        return said | dict(why="rest")
    rest, wide_rest = float(room[0]), float(room[-1])
    said["rest"] = round(rest, 4), round(wide_rest, 4)
    # the answer: one formula of z and the input, near c . lens in all the box
    z1 = u[:d]
    for t in range(b - 1):
        z1 = at(law, np.vstack([z1, u[d + t:d + t + 1]]))
    if out is None:
        out = fitted(d + 1, DEGREE[d + 1], np.vstack([z1, u[d + b - 1:d + b]]), (c @ at(lens, u[:-1]) + off)[None], 1e-7)
        out[abs(out) < 1e-3] = 0.
        out = trimmed(out, 1e-9)
    answer = lambda h: c[None] @ h + off
    gap = largest(lambda v: answer(poly(lens, v)) - poly(out, play(v[:d], v[d:d + b - 1]) + v[d + b - 1:]), start, .002, each)[0]
    said["gap"] = round(gap, 4)
    # the start: from the real first memory, after T inputs the memory is in the set
    rng = np.random.default_rng(3)
    Z = np.linspace(-1, 1, 201)[None] if d == 1 else rng.uniform(-1, 1, (d, 400))

    def real(v):
        h = Near.constant(first[:, None][:, 0], v[0].V.shape[-len(v):])
        for x in v:
            h = step(h, x)
        return h

    for T in range(b, b + 3):
        x = pushes(rng, T, 200)
        H = np.repeat(first[:, None], 200, 1)
        for t in range(T):
            H = step(H, x[t:t + 1])

        def ends(z):
            z = np.repeat(z[:, None], 200, 1)
            for t in range(T - b):
                z = at(law, np.vstack([z, x[t:t + 1]]))
            return length(L.T @ (H - at(lens, np.vstack([z, x[T - b:]])))).max()
        z0 = min(Z.T, key=ends)
        here = lambda v: [Near.constant(z0[i:i + 1], v[0].V.shape[-len(v):]) for i in range(d)]
        enters = largest(lambda v: L.T @ (real(v) - poly(lens, play(here(v), v[:T - b]) + v[T - b:])), [8] * T, .003, length)[0] if ends(z0) < wide_rest else np.inf
        said["enters"] = T, round(float(ends(z0)), 4), round(enters, 4)
        if enters <= wide_rest:
            said["first"] = [round(largest(lambda v: answer(real(v)) - poly(out, play(here(v), v[:-1]) + v[-1:]), [8] * t, .003, each)[0], 3) for t in range(1, T + 1)]
            return said | dict(proof=round(gap + max(enters, rest), 4), z0=z0[:, None], out=out, L=L, chain=chain)
    return said | dict(why="start")


def extract(step, first, c, off, limit=.15, sizes=((1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2)), forces=(1e-5, 1e-3, 1e-2, 1e-1), tries=4, say=lambda *q: None):
    """Program and proof, from the step of a network alone. Few numbers first; of each size, the smoothness that promises most."""
    h, V, much = matters(step, first, c)
    V, plans, t0 = V[much > 1e-6], [], time.time()
    say("matters", np.round(much[:5], 4).tolist())
    for d in sorted({d for d, _ in sizes if d <= len(V)}):
        for force in forces:
            p = program(step, h, V[:d], force)
            if p is None:
                continue
            chain = [p[1]]
            for b in range(1, max(b for e, b in sizes if e == d) + 1):
                chain = chain + [extend(step, chain[-1], 22, 2e-4)]
                if max(chain[-1].shape[1:]) >= 20:                           # it grows too much in the corners: no finite number of runs of a usual size would do
                    break
                R, u, L, hope = seen(step, c, p[0], chain[-1])
                if hope < limit:
                    plans.append((d, b, hope, force, p[0], chain, u, L))
        say("d", d, "plans", [(q[1], q[3], round(q[2], 4)) for q in plans if q[0] == d], round(time.time() - t0), "s")
        done = 0
        for q in sorted((q for q in plans if q[0] == d), key=lambda q: (q[1] + 2 * (q[2] > limit / 4), q[2])):         # fewer inputs are cheaper, but not without room
            said = certificate(step, first, c, off, q[4], *q[5:])
            said = dict(d=d, b=q[1], force=q[3], hope=round(q[2], 4)) | said
            say({k: v for k, v in said.items() if k not in ("L", "chain", "out", "z0")}, round(time.time() - t0), "s")
            if said.get("proof", 1) <= limit:
                return said | dict(law=q[4], u=q[6])
            done += 1
            if done == tries:
                break
    return None


def text(p):
    """The program in words, with the terms of Chebyshev written as powers."""
    def words(C):
        for j in range(C.ndim):                                              # T_k to powers, one variable at a time
            T = np.array([np.polynomial.chebyshev.cheb2poly(row) for row in np.eye(C.shape[j])], dtype=object)
            T = np.array([np.pad(np.asarray(row, float), (0, C.shape[j] - len(row))) for row in T])
            C = np.moveaxis(np.tensordot(C, T, (j, 0)), -1, j)
        names = [chr(ord("a") + i) for i in range(C.ndim - 1)] + ["x"]
        put = lambda k: "".join("*" + n + (f"^{q}" if q > 1 else "") for n, q in zip(names, k) if q)
        return " ".join(f"{C[k]:+.4g}{put(k)}" for k in sorted(zip(*np.nonzero(abs(C) > 5e-5)), key=sum))
    names = "abc"[:p["d"]]
    return "; ".join([f"start {n} = {v:.4g}" for n, v in zip(names, p["z0"].ravel())] + [f"answer = {words(p['out'][0])}"] + [f"next {n} = {words(p['law'][i])}" for i, n in enumerate(names)])


def distances(step, first, c, off, law, out, z0, many=20000, long=60):
    """The largest distance between network and program after each input, on real sequences: a third of the inputs at the ends."""
    rng = np.random.default_rng(77)
    h, z, far = np.repeat(first[:, None], many, 1), np.repeat(z0, many, 1), []
    for t in range(long):
        x = pushes(rng, 1, many)
        x[:, ::3] = np.sign(x[:, ::3])
        h, zx = step(h, x), np.vstack([z, x])
        far.append(float(abs(c @ h + off - at(out, zx)[0]).max()))
        z = at(law, zx)
    return far


def attacked(step, first, c, off, p, limit=.15):
    """Tries to break a proof: real sequences, and three changed programs given to the same certificate. What it claims of a changed program has to be true of it too: (seen, claimed)."""
    T, d = p["enters"][0], p["d"]
    far = distances(step, first, c, off, p["law"], p["out"], p["z0"])
    moved, less = p["out"].copy(), p["law"].copy()
    moved[(0,) * moved.ndim] += .3
    k = (slice(None),) + (0,) * d + (1,)
    less[k] -= .3 * np.sign(less[k])                                         # the input moves the memory of the program less
    changed = []
    for law, out in ((p["law"], moved), (p["law"], -p["out"]), (less, p["out"])):
        q = certificate(step, first, c, off, law, p["chain"], p["u"], p["L"], out)
        seen = max(distances(step, first, c, off, law, out, q.get("z0", p["z0"]))[q["enters"][0] - 1 if "proof" in q else T:])
        changed.append((round(seen, 4), round(float(q.get("proof", np.inf)), 4)))
    return dict(seen=round(max(far[T - 1:]), 4), seen_first=[round(q, 4) for q in far[:T]], changed=changed,
                sound=bool(max(far[T - 1:]) <= p["proof"] + 1e-4 and all(a <= b + 1e-3 for a, b in zip(far, p["first"])) and all(a <= b + 1e-4 for a, b in changed)))


def ordinary(step, h, x):
    """`slope` for relu, which has no complex step."""
    return np.stack([(step(h + 1e-6 * e[:, None], x) - step(h - 1e-6 * e[:, None], x)) / 2e-6 for e in np.eye(len(h))], 1).transpose(2, 0, 1)


def opened(r):
    """step, first memory, c, off of any network of the results; and if it is smooth."""
    if isinstance(r["net"], dict):
        return network(r), True
    net = full(tuple(np.array(q) if isinstance(q, list) else q for q in r["net"]))
    W, X, b, V, c = net[0], net[1][:, None], net[2][:, None], net[3], net[4][:, None]
    relu = lambda h, x: V @ np.maximum(W @ h + X @ x + b, 0) + c
    return (code(net) if net[8] else relu, net[7], net[5], net[6]), net[8] > 0


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    for r in json.loads((D.RESULTS / f"{job['nets']}.json").read_text(encoding="utf8"))[job.get("first", 0):job.get("last")]:
        net, smooth = opened(r)
        name, t0 = f"{r['kind']} {r['seed'][1:]}", time.time()
        row = dict(kind=r["kind"], seed=r["seed"], learned=r["error"], matters=np.round(matters(*net[:3], slope=slope if smooth else ordinary)[2][:4], 5).tolist())
        if not r["rule"].get("odd") and "series" not in r["rule"]:           # for the comparison only: the extraction never sees it
            row["law"] = np.round(matters(*law_step(r["rule"]))[2][:4], 5).tolist()
        if smooth:
            p = extract(*net, say=lambda *q: print(name, *q, flush=True))
            row |= dict(proof=None if p is None else p["proof"], seconds=round(time.time() - t0))
            if p is not None:
                row |= dict(d=p["d"], b=p["b"], runs=p["runs"], program=text(p), terms=int((p["law"] != 0).sum() + (p["out"] != 0).sum())) | attacked(*net, p)
                row["first"], row["numbers"] = p["first"], dict(z0=p["z0"].tolist(), law=p["law"].tolist(), out=p["out"].tolist())
        print(json.dumps(row), flush=True)
