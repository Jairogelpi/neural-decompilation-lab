"""INV-03 (theory/COMMON.md): the proof of lens.py asked only where the program can be, and not in all the box.
If one number of the program follows another, they are never at opposite ends, and a program fitted to what the network does is wrong there. The region: the first number in [-1, 1], and each later one between two polynomials of those before it. That the program never leaves it, for any input, is proved too.
Usage: python region.py '{"nets": "stack_dev", "first": 0, "last": 1}'"""
import json
import sys
import time

import numpy as np
from scipy.optimize import linprog

import decompile as D
import stack
from enough import Near, enough, nodes, poly, table, value
from lens import at, attacked, certificate, cheb, exponents, fitted, length, lengths, matters, opened, pushes, second, slope, step_miss, text


class Region:
    def __init__(self, z, more, degree=2, floor=.05):
        """Around the points z (numbers, points), made (1 + more) times larger. env[j]: the upper and the lower end of number j."""
        self.env, z = [], z * (1 + more)
        self.d = d = len(z)
        for j in range(1, d):
            rows = exponents(j, degree)
            f = lambda q: np.prod([cheb(q[v], degree + 1)[rows[:, v]] for v in range(j)], 0).T
            G = np.stack(np.meshgrid(*[np.linspace(-1, 1, 31 if j == 1 else 13)] * j, indexing="ij")).reshape(j, -1)
            F, g, n = f(z[:j]), f(G), len(rows)
            r = linprog(np.r_[g.mean(0), -g.mean(0)], A_ub=np.block([[-F, 0 * F], [0 * F, F], [-g, g], [g, 0 * g], [0 * g, -g]]),
                        b_ub=np.r_[-z[j], z[j], -2 * floor * np.ones(len(g)), np.ones(2 * len(g))], bounds=(None, None), method="highs")
            if r.x is None:
                raise ValueError("no region")
            env = np.zeros((2,) + (degree + 1,) * j)
            env[(slice(None),) + tuple(rows.T)] = [r.x[:n], r.x[n:]]
            self.env.append(env)

    def put(self, v):
        """From [-1, 1] for each variable to the region. The variables after the numbers of the program stay as they are."""
        z = [v[0]]
        for j, env in enumerate(self.env, 1):
            e = poly(env, z) if isinstance(v[0], Near) else at(env, np.vstack(z))
            z.append((e[0:1] + e[1:2]) * .5 + (e[0:1] - e[1:2]) * .5 * v[j])
        return z + list(v[self.d:])

    def points(self, rng, many):
        w = rng.uniform(-1.3, 1.3, (self.d, many)).clip(-1, 1)
        z = w[:1]
        for j, env in enumerate(self.env, 1):
            e = at(env, z)
            z = np.vstack([z, (e[0] + e[1]) / 2 + (e[0] - e[1]) / 2 * w[j]])
        return z

    def out(self, z, low=lambda q: q[0:1], up=None):
        """Not above 0 in each row: z is in the region. For numbers and for quantities."""
        near = isinstance(z[0], Near)
        rows = [z[0] - 1., -z[0] - 1.]
        for j, env in enumerate(self.env, 1):
            e = poly(env, z[:j]) if near else at(env, np.vstack(z[:j]))
            rows += [z[j] - e[0:1], e[1:2] - z[j]]
        return Near.join(rows) if near else np.vstack(rows)

    def stays(self, law):
        """Proved: from any point of the region and with any input, the next one is in the region."""
        def at_grid(M):
            v = self.put([Near.variable(M, j) for j in range(self.d + 1)])
            z = poly(law, v)
            F = self.out([z[j:j + 1] for j in range(self.d)])
            return F, F.e.max(0)
        found = enough(at_grid, [min(3 * n, 16) for n in law.shape[1:]], 3e-4, 1e6)
        if found is None:
            return False
        F, far, _ = found
        return all(below(row[None], -far) for row in table(F.V))


def below(C, top, most=4000):
    """Proved: the polynomial C is under top in all the box. Only the parts that are not clear are cut into smaller ones."""
    parts, n = [(np.zeros(C.ndim - 1), 1.)], C.shape[1:]
    for done in range(most):
        if not parts:
            return True
        middle, half = parts.pop()
        V = value(C, [cheb(q + half * nodes(k), k) for q, k in zip(middle, n)])
        if V.max() > top:
            return False
        mid = (V.max() + V.min()) / 2                                        # what is lost between the points is a part of the distance to it
        if lengths(table(V - mid), 1e-5, lambda v: abs(v[0]), 6)[0] + mid > top:
            parts += [(middle + half / 2 * np.array(e), half / 2) for e in np.ndindex(*(2,) * len(n)) for e in [2 * np.array(e) - 1]]
    return False


def visited(step, first, many=20000, long=60):
    """Real memories, with inputs that change at once and with inputs that stay."""
    rng = np.random.default_rng(8)
    h, hold, x = np.repeat(first[:, None], many, 1), rng.choice([0, .5, .8, .95], many), pushes(rng, 1, many)
    for t in range(long):
        new = pushes(rng, 1, many)
        x = np.where(rng.random(many) < hold, x, np.where(rng.random(many) < .5, np.sign(new), new))
        h = step(h, x)
    return h


def norm(step, H, x, R, c, rounds=250):
    """A norm |L' e| in which the rest stays small, and how small it would be if the samples were all: the search of lens.metric with exact slopes (torch, only to propose)."""
    import torch
    torch.set_num_threads(1)
    m, T = len(H), lambda v: torch.tensor(np.ascontiguousarray(v))
    J, S, R, c = T(slope(step, H, x)), T(second(step, H[:, :60], x[:, :60], np.eye(m))), T(R[:, :1500]), T(c)
    size = torch.linalg.cholesky(torch.linalg.inv(T(np.cov(H) + 1e-3 * np.trace(np.cov(H)) * np.eye(m))))
    soft = lambda v: torch.exp(torch.logsumexp(24 * torch.log(v + 1e-30), 0) / 24 - np.log(len(v)) / 24)
    best = np.inf, None, None

    def parts(q, most):
        L = torch.tril(q, -1) + torch.diag(torch.exp(torch.diagonal(q)))
        L = L * torch.linalg.norm(torch.linalg.solve_triangular(L, c[:, None], upper=False))
        B = torch.linalg.inv(L.T)
        t = L.T @ J @ B
        a, b = torch.linalg.norm(L.T @ R, dim=0), torch.linalg.eigvalsh(t @ t.transpose(1, 2))[:, -1].clip(1e-12).sqrt()
        W = torch.einsum("ea,nabc,bi,cj->neij", L.T, S, B, B).reshape(len(S), m, -1)
        k = torch.linalg.eigvalsh(W @ W.transpose(1, 2))[:, -1].clip(1e-12).sqrt()
        return (L,) + ((a.max(), b.max(), k.max()) if most else (soft(a), soft(b), soft(k)))
    for start in (0, 1):
        q = size.clone() if start else torch.zeros(m, m, dtype=torch.float64)
        if start:
            q = torch.tril(size, -1) / size.diagonal().mean() + torch.diag(torch.log(size.diagonal() / size.diagonal().mean()))
        q.requires_grad_()
        o = torch.optim.Adam([q], .05)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(o, rounds)
        for i in range(rounds):
            o.zero_grad()
            _, a, b, k = parts(q, False)
            a, b, k = 1.2 * a + 1e-3, 1.05 * b + .01, k * min(1., .02 * 1.03 ** i + i / rounds) / 1.5
            room = (1 - b) ** 2 - 4 * k * a
            loss = 10 + 20 * b if b > .97 else torch.log(2 * a / (1 - b + torch.sqrt(room))) if room > 0 else 3 + torch.log1p(-room / (1 - b) ** 2) / 2
            loss.backward()
            o.step()
            plan.step()
        with torch.no_grad():
            L, a, b, k = parts(q, True)
            a, b, k = float(a) * 1.02 + 5e-4, float(b) + .01, float(k) / 2
            room = (1 - b) ** 2 - 4 * k * a
            rest = 2 * a / (1 - b + np.sqrt(room)) if b < 1 and room > 0 else 1 + b + a * k
            if rest < best[0]:
                best = rest, L.numpy(), dict(miss=round(a, 4), stretch=round(b, 3), bend=round(2 * k, 2))
    return best


def linking(step, H, x, R, c, L, N=None, long=2, rounds=200):
    """Two chains of norms for `linked`, from the norm L of `norm`: both searched together, so that the bound of the answer is the smallest. N: samples of the distance to the shorter lens. Gives that bound (if the samples were all) and the chains; or None."""
    import torch
    torch.set_num_threads(1)
    m, T, B = len(c), lambda v: torch.tensor(np.ascontiguousarray(v)), np.linalg.inv(L.T)
    J, S = T(L.T @ slope(step, H, x) @ B), T(np.einsum("ea,nabc->nebc", L.T, second(step, H[:, :80], x[:, :80], B)))      # all in the numbers L' v
    R, c, N = T((L.T @ R)[:, :1500]), T((B.T @ c)[None]), None if N is None else T(L.T @ N)
    q = [torch.zeros(m, m, dtype=torch.float64, requires_grad=True) for _ in range(2 * long + 1)]
    low = lambda v: torch.tril(v, -1) + torch.diag(torch.exp(torch.diagonal(v)))
    size = lambda M: torch.linalg.eigvalsh(M @ M.transpose(-1, -2))[:, -1].clip(1e-14).sqrt()

    def total(k):
        """The bound of the answer, with the largest (k = 0) or with a smooth one."""
        top = (lambda v: v.max()) if not k else (lambda v: torch.exp(torch.logsumexp(k * torch.log(v + 1e-30), 0) / k - np.log(len(v)) / k))
        more, least, room = (1.2, 1e-3, .015) if k else (1.2, 5e-4, .01)    # what the proof adds to what is seen
        last = low(q[-1])
        shrink = top(size(last @ J @ torch.linalg.inv(last))) + room
        chains = [c] + [low(v) for v in q[:long]] + [last], [low(v) for v in q[long:-1]] + [last]
        if shrink > .985:
            return 20 * shrink, None, chains
        B0 = torch.linalg.inv(chains[1][0])
        W, sums = torch.einsum("nabc,bi,cj->naij", S, B0, B0), []
        for chain in chains:
            by, a, k2 = 1., 0., 0.
            for j, F in enumerate(chain):
                w = by / (1 - shrink) if j == len(chain) - 1 else by
                a = a + w * (top(torch.linalg.norm(F @ R, dim=0)) * more + least)
                k2 = k2 + w / 2 * 1.2 * top(size(torch.einsum("ea,naij->neij", F, W).reshape(len(W), len(F), -1)))
                if j < len(chain) - 1:
                    by = by * top(size(F @ J @ torch.linalg.inv(chain[j + 1]))) * (1 + 2 * room)
            sums.append((a, k2))
        (a, ka), (t, kt) = sums
        near = 0. if N is None else top(torch.linalg.norm(chains[1][0] @ N, dim=0)) * more
        half, room = 1 - 2 * kt * near, (1 - 2 * kt * near) ** 2 - 4 * kt * t
        if half <= 0 or room <= 0:
            return 3 + torch.log1p(4 * kt * t + 2 * kt * near), None, chains
        rest = 2 * t / (half + torch.sqrt(room))
        bound = a + ka * rest * (rest + 2 * near)
        return torch.log(bound), float(bound), chains
    o = torch.optim.Adam(q, .03)
    plan, best = torch.optim.lr_scheduler.CosineAnnealingLR(o, rounds), (np.inf, None)
    for i in range(rounds + 1):
        o.zero_grad()
        total(20 + 40 * i / rounds)[0].backward()
        o.step()
        plan.step()
        if i % 25 == 0:
            with torch.no_grad():
                _, bound, chains = total(0)
                if bound is not None and bound < best[0]:
                    best = bound, [[F.numpy() @ L.T for F in chain] for chain in chains]
    if best[1] is None:
        return None
    answer, tube = best[1]
    R0 = np.linalg.solve(L.T, R.numpy())
    unit = np.linalg.norm(tube[0] @ R0, axis=0).max()
    even = lambda F: F * unit / np.linalg.norm(F @ R0, axis=0).max()         # the size of a norm does not matter; alike ones share the runs
    last = even(answer[-1])
    return best[0], ([answer[0]] + [even(F) for F in answer[1:-1]] + [last], [tube[0]] + [even(F) for F in tube[1:-1]] + [last])


def ends(rng, many):
    """Inputs, half of them -1 or 1."""
    x = pushes(rng, 1, many)
    return np.where(rng.random(many) < .5, np.sign(x), x)


def closed(law, z, x, more, rng):
    """A region that the program does not leave, from where it goes; or None."""
    d, y, hold = len(z), np.zeros((len(z), 6000)), rng.choice([0, .5, .8, .95], 6000)
    x = pushes(rng, 1, 6000)
    for t in range(60):
        x = np.where(rng.random(6000) < hold, x, ends(rng, 6000))
        y = at(law, np.vstack([y, x]))
        if abs(y).max() > 1:
            return None
    P = np.hstack([z[:, :3000], y]) * (1 + more)
    for _ in range(12):
        if abs(P).max() > 1:
            return None
        try:
            region = Region(P, 0.)
        except ValueError:
            return None
        p = region.points(rng, 20000)
        q = at(law, np.vstack([p, ends(rng, 20000)]))
        far = region.out([q[j:j + 1] for j in range(d)]).max(0)
        if far.max() < -2e-3:
            return region
        P = np.hstack([P, q[:, far > -5e-3][:, :6000] * 1.01])
    return None


def foretold(step, c, H, d, tests=10, ahead=4, degree=5):
    """d numbers of a memory, that do not depend on how the memory is written: of the answers it would give to a few test sequences, the direction that says most; then, of what a polynomial of the numbers before does not explain, the direction that says most; and so on."""
    rng = np.random.default_rng(11)
    x = ends(rng, tests * ahead).reshape(tests, ahead)

    def answers(h):
        out = []
        for row in x:
            g = h
            for v in row:
                g = step(g, np.full((1, h.shape[1]), v))
                out.append(c @ g)
        return np.array(out)
    F = answers(H)
    mid, found = F.mean(1)[:, None], []

    def numbers(F):
        z = np.zeros((0, F.shape[1]))
        for w, C, size in found:
            rest = F - mid if C is None else F - mid - at(C, z)
            z = np.vstack([z, w @ rest / size])
        return z
    for j in range(d):
        z = numbers(F)
        C = fitted(j, degree, z, F - mid, 1e-6) if j else None
        rest = F - mid if C is None else F - mid - at(C, z)
        w = np.linalg.eigh(rest @ rest.T)[1][:, -1]
        found.append((w, C, abs(w @ rest).max()))
    return lambda h: numbers(answers(h))


def even(z, many, rng, bins=24):
    """Which points to take so that the numbers z are spread evenly, and not as often as the network goes there."""
    _, i, n = np.unique(np.floor((z + 1) / 2 * bins).astype(int).T, axis=0, return_inverse=True, return_counts=True)
    p = 1 / n[i.ravel()]
    return rng.choice(z.shape[1], many, p=p / p.sum())


def answer(c, off, law, lens, u):
    """The answer as one formula of the numbers and the input, and how far it is from the lens at the points u."""
    d = len(law)
    b, z = lens.ndim - 1 - d, u[:d]
    for t in range(b - 1):
        z = at(law, np.vstack([z, u[d + t:d + t + 1]]))
    v, y = np.vstack([z, u[d + b - 1:d + b]]), (c @ at(lens, u[:-1]) + off)[None]
    out = fitted(d + 1, 5, v, y, 1e-6)
    out[abs(out) < 1e-3] = 0.
    return out, float(abs(at(out, v) - y).max())


def plans(step, first, c, off, sizes=((1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2)), limit=.15, say=lambda *q: None):
    """Programs, regions, lenses and norms, the most promising first. Only proposals."""
    H = visited(step, first, 60000)
    much, V = matters(step, first, c)[2:0:-1]
    mid, rng, found, many = (H.max(1) + H.min(1))[:, None] / 2, np.random.default_rng(1), [], 20000
    say("matters", np.round(much[:5], 4).tolist())
    for d in sorted({d for d, _ in sizes}):
        if d > len(much) or (d > 1 and much[d - 1] < 2e-3) or any(q["d"] < d and q["hope"] < limit / 2 for q in found):
            continue
        v = V[:d]
        w, U = np.linalg.eig(np.linalg.lstsq((v @ (H - mid)).T, (v @ (step(H, 0 * H[:1]) - mid)).T, rcond=None)[0].T)
        if d > 1 and abs(w.imag).max() < 1e-6 and np.linalg.cond(U) < 20:      # its own directions, the slowest first
            v = np.linalg.solve(U.real[:, np.argsort(-abs(w.real))], v)
        v = v / abs(v @ (H - mid)).max(1)[:, None]
        ways = dict(memory=lambda h: v @ (h - mid), answers=foretold(step, c, H, d))
        for more in (.1, .25):
            for way, numbers in ways.items():
                see = lambda h: numbers(h) / (1 + more) / 1.03
                Z = see(H)
                i = even(Z, many, rng)
                h, z, x = H[:, i], Z[:, i], pushes(rng, 1, many)
                for degree, force in ((3, 1e-6), (5, 1e-6), (5, 1e-3)):              # the last is less exact, and does not run away where the network seldom goes
                    law = fitted(d + 1, degree, np.vstack([z, x]), see(step(h, x)), force)
                    law[abs(law) < 1e-3] = 0.
                    region = closed(law, z, x, more, rng)
                    if region is None:
                        continue
                    g, xs, most = h, pushes(rng, 3, many), max(b for e, b in sizes if e == d)
                    chain = [fitted(d, degree, z, h, 1e-7)]
                    for b in range(1, most + 1):
                        g = step(g, xs[b - 1:b])
                        chain = chain + [fitted(d + b, {1: 10, 2: 8, 3: 5, 4: 4}.get(d + b - 1, 4), np.vstack([z, xs[:b]]), g, 1e-7)]
                        n = 1500
                        u = np.vstack([region.points(rng, n), np.where(rng.random((b + 1, n)) < .4, np.sign(pushes(rng, b + 1, n)), pushes(rng, b + 1, n))])
                        G = at(chain[-1], u[:-1])
                        R = step(G, u[-1:]) - at(chain[-1], np.vstack([at(law, u[:d + 1]), u[d + 1:]]))
                        out, gap = answer(c, off, law, chain[-1], u)
                        if abs(c @ R).max() + gap > limit:
                            continue
                        hope, L, parts = norm(step, G[:, :200], u[-1:, :200], R, c, 120)
                        found.append(dict(d=d, b=b, more=more, way=way, degree=degree, hope=round(float(hope) + gap, 4), apart=round(gap, 4), parts=parts, law=law, out=out, chain=chain, u=u, L=L, region=region))
        say("d", d, "plans", len([q for q in found if q["d"] == d]))
    return sorted(found, key=lambda q: q["hope"])


def places(region, b, many, rng):
    """Points of the region with b + 1 inputs, many of them -1 or 1."""
    x = pushes(rng, b + 1, many)
    return np.vstack([region.points(rng, many), np.where(rng.random(x.shape) < .4, np.sign(x), x)])


def polish(step, c, off, law, lens, region, L, hold=.3, rounds=5, many=3000):
    """Program and lens fitted again, together, so that the largest miss in all the region is small, and not the mean one: least squares in which the worst points count more each time (Lawson). Tied to the program given (hold), or its numbers would lose their meaning. Only programs that do not leave a region: (law, lens, region), or None if none is better."""
    d, m, b, rng = len(law), len(lens), lens.ndim - 1 - len(law), np.random.default_rng(7)
    rows, kinds = [exponents(d + b, lens.shape[1] - 1), exponents(d + 1, law.shape[1] - 1)], [lens.shape[1], law.shape[1]]
    il, iw = ((slice(None),) + tuple(q.T) for q in rows)
    n, first = m * len(rows[0]), (law.copy(), lens.copy())
    basis = lambda v, k: np.prod([cheb(np.clip(v[j], -1, 1), kinds[k])[rows[k][:, j]] for j in range(len(v))], 0)
    test, u, w, best = places(region, b, 20000, rng), places(region, b, many, rng), np.ones(many), None
    for k in range(rounds + 1):
        e = step_miss([step], law, lens, test)
        score = length(L.T @ e).max() + 2 * abs(c @ e).max() + answer(c, off, law, lens, test[:, :4000])[1]
        shut = closed(law, region.points(np.random.default_rng(1), 4000), None, 0., np.random.default_rng(1)) if k else region
        if shut and (best is None or score < best[0]):
            best = score, k, law.copy(), lens.copy(), shut
        if k == rounds:
            break
        new = places(region, b, 8000, rng)
        u = np.hstack([u, new[:, np.argsort(-length(L.T @ step_miss([step], law, lens, new)))[:400]]])
        w = np.r_[w, np.full(400, np.quantile(w, .9))]
        H, v = at(lens, u[:-1]), np.vstack([at(law, u[:d + 1]), u[d + 1:]])
        R = L.T @ (step(H, u[-1:]) - at(lens, v))
        w = np.maximum(w * (length(R) / length(R).mean()) ** .7, 1e-12)
        w = np.maximum(w / w.mean(), 1e-2)
        near = 1e-5 * np.eye(d + b)
        A = np.einsum("ea,nab->neb", L.T, slope(step, H, u[-1:]))
        Z = np.einsum("ea,ajn->nej", L.T, np.stack([(at(lens, v + near[:, j:j + 1]) - at(lens, v - near[:, j:j + 1])) / 2e-5 for j in range(d)], 1))
        P, Q, W = basis(u[:-1], 0), basis(v, 0), basis(u[:d + 1], 1)
        size, root = n + d * len(rows[1]), np.sqrt(w)
        N, g = np.zeros((size, size)), np.zeros(size)
        for a in range(0, u.shape[1], 500):
            p = slice(a, a + 500)
            K = np.concatenate([(np.einsum("neb,ln->nebl", A[p], P[:, p]) - np.einsum("eb,ln->nebl", L.T, Q[:, p])).reshape(len(A[p]), m, -1), -np.einsum("nej,ln->nejl", Z[p], W[:, p]).reshape(len(A[p]), m, -1)], 2)
            K = (K * root[p][:, None, None]).reshape(-1, size)
            g += K.T @ (R[:, p].T * root[p][:, None]).ravel()
            N += K.T @ K
        still, tied = hold ** 2 * W @ W.T, (hold / 10) ** 2 * P @ P.T
        N[:n, :n] += np.kron(L @ L.T, tied)
        N[n:, n:] += np.kron(np.eye(d), still)
        g[:n] += (L @ L.T @ (lens - first[1])[il] @ tied).ravel()
        g[n:] += ((law - first[0])[iw] @ still).ravel()
        go = np.linalg.solve(N + 1e-7 * (np.trace(N) / size + u.shape[1]) * np.eye(size), -g)
        for t in (1., .5, .25, .1):
            law2, lens2 = law.copy(), lens.copy()
            lens2[il] += t * go[:n].reshape(m, -1)
            law2[iw] += t * go[n:].reshape(d, -1)
            if (w * length(L.T @ step_miss([step], law2, lens2, u)) ** 2).sum() < (w * length(R) ** 2).sum():
                law, lens = law2, lens2
                break
    return best[2:] if best and best[1] else None


def extract(step, first, c, off, limit=.15, tries=5, say=lambda *q: None, **more):
    """Program and proof, from the step of a network alone."""
    t0, found = time.time(), plans(step, first, c, off, limit=limit, say=say, **more)
    score = lambda q: min(q["hope"], 1) + 3 * (q["parts"] or dict(miss=1))["miss"] + q["apart"]
    some, groups = sorted(found, key=score)[:5], {}
    for q in sorted(found, key=score):
        groups.setdefault((q["d"], q["b"]), []).append(q)
    for q in sorted((q for g in groups.values() for q in g[:3]), key=score)[:9]:          # three of each size: a short window may be enough after this, and its proof is much cheaper
        better = polish(step, c, off, q["law"], q["chain"][-1], q["region"], q["L"])
        if better is None:
            continue
        law, lens, region = better
        law[abs(law) < 3e-4] = 0.
        rng, low = np.random.default_rng(9), q["chain"][-2]
        u = places(region, q["b"], 20000, rng)
        low = fitted(low.ndim - 1, low.shape[1] - 1, np.vstack([at(law, u[:q["d"] + 1]), u[q["d"] + 1:-1]]), at(lens, u[:-1]), 1e-7) if q["b"] > 1 else low
        out, gap = answer(c, off, law, lens, u)
        G = at(lens, u[:-1])
        hope, L, parts = norm(step, G[:, :200], u[-1:, :200], step_miss([step], law, lens, u[:, :1500]), c, 120)
        some.append(q | dict(law=law, chain=q["chain"][:-2] + [low, lens], region=region, u=u[:, :1500], out=out, apart=round(gap, 4), hope=round(float(hope) + gap, 4), parts=parts, way=q["way"] + ", polished") | ({} if L is None else dict(L=L)))
        found.append(some[-1])
    say("polished", [(q["d"], q["b"], q["hope"]) for q in some[5:]], round(time.time() - t0), "s")
    for q in some:
        lens, u, last = q["chain"][-1], q["u"], q["chain"][-2]
        rng, far = np.random.default_rng(5), []
        for _ in range(8):                                               # the points where the miss is largest, out of many
            v = places(q["region"], q["b"], 5000, rng)
            e = step_miss([step], q["law"], lens, v)
            far.append(v[:, np.unique(np.r_[np.argsort(-length(q["L"].T @ e))[:120], np.argsort(-abs(c @ e))[:40]])])
        u = q["u"] = np.hstack([u[:, :400]] + far)
        G = at(lens, u[:-1])
        N = G - at(last, np.vstack([at(q["law"], u[:q["d"] + 1]), u[q["d"] + 1:-1]])) if q["d"] + q["b"] > 4 else None
        got = linking(step, G[:, 250:550], u[-1:, 250:550], step_miss([step], q["law"], lens, u), c, q["L"], N)
        if got:
            q.update(hope=round(got[0] + q["apart"], 4), links=got[1])
        else:
            q["hope"] *= 1.5                                             # its margins are smaller than those of the chains
    found = sorted(found, key=lambda q: q["hope"])
    cheap = sorted((q for q in found if q["hope"] < .7 * limit), key=lambda q: (1.5 * q["d"] + q["b"], q["hope"]))
    order = [q for i in range(tries) for q in cheap[i:i + 1] + found[i:i + 1]]                                           # the cheapest proof with room, the most promising one, and so on
    order = [q for i, q in enumerate(order) if q["hope"] < limit and not any(q is o for o in order[:i])][:tries]
    say("chains", [(q["d"], q["b"], q["way"], q["hope"]) for q in found if "links" in q][:6], round(time.time() - t0), "s")
    for q in order:
        say({k: v for k, v in q.items() if k in ("d", "b", "more", "way", "degree", "hope", "apart", "parts")})
        said = certificate(step, first, c, off, q["law"], q["chain"], q["u"], q["L"], q["out"], q["region"], q.get("links"))
        say({k: v for k, v in said.items() if k not in ("L", "chain", "out", "z0", "links")}, round(time.time() - t0), "s")
        if said.get("proof", 1) <= limit:
            return q | said
    if found and found[0]["hope"] >= limit:
        say("best", {k: v for k, v in found[0].items() if k in ("d", "b", "more", "way", "degree", "hope", "parts")})
    return None


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    for r in json.loads((D.RESULTS / f"{job['nets']}.json").read_text(encoding="utf8"))[job.get("first", 0):job.get("last")]:
        if "links" in r["rule"]:
            steps, c, off = stack.opened(r)
            m, n = len(c), len(steps)
            net, smooth = (stack.together(steps, m), np.zeros(n * m), np.r_[np.zeros((n - 1) * m), c], off), True
        else:
            net, smooth = opened(r)
        if not smooth:
            continue
        t0, name = time.time(), f"{r['kind']} {r['seed'][1:]}"
        p = extract(*net, say=lambda *q: print(name, *q, round(time.time() - t0), "s", flush=True))
        row = dict(kind=r["kind"], seed=r["seed"], learned=r["error"], proof=None if p is None else p["proof"], seconds=round(time.time() - t0))
        if p is not None:
            row |= {k: p[k] for k in ("d", "b", "more", "way", "degree", "hope", "apart", "miss", "stretch", "bend", "rest", "gap", "enters", "first", "runs")}
            row |= dict(program=text(p), terms=int((p["law"] != 0).sum() + (p["out"] != 0).sum())) | attacked(*net, p)
        print(json.dumps(row), flush=True)
