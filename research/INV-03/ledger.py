"""The ledger of a program (SHARP.md, section 20): a look on the laptop at networks already used, not a proof.

Between two steps the program and the network differ in a debt, d = N(E(z), x) - E(z'), that depends only on the program's own numbers.
The error of the output is EXACTLY the sum of the past debts, each at its price: how much that change of memory moves this output.

python ledger.py small 0 4      the 26 networks with 2 numbers of memory, part 0 of 4: one line for each
python ledger.py wide 0 4       the 55 with 16. The lines of all the parts are kept in results/ledger.json

Predictions, written before the first run:
1. The identity holds to 1e-9 (it is algebra: if not, there is a bug).
2. Adding the entries without their signs loses little: at most 2 times the real error in most networks.
3. With 16 numbers of memory, 4 directions or fewer hold all but 0.1 of the limit of what the rest can do to the output, in half of the networks or more. With 10 or more the idea is of no use.
   Seen with the first 8 networks: it is false in "pair" (10), and 2 fails in "average". Before going on, a sharper one:
   3b. The 10 are the sum of many states of the program. With each state apart, 4 or fewer in half of the cells, in most of the networks where all together need more than 4.
   3b is true in the 55. Two attempts to refute it, with the prediction written before:
   Control: cells of the same sizes at random need as many directions as all together. If not, 3b is only few data.
   5. One box for each state, in axes chosen by that state, closes at real pairs (output under the limit) in half of the 55 or more, and in more networks than with the same axes for all.
4. In the 3 of damped swing not decided, the network is as far from the true rule as from the program: no better program of that form exists, and the fault is of the network."""
import itertools
import json
import sys

import numpy as np

import hidden as Hd

EPS, RUNS, LONG, NEAR = .15, 600, 40, .1
PART, PARTS = (int(v) for v in (sys.argv[2:4] or (0, 1)))


def table(v, degree=4):
    return np.column_stack([np.prod(v[:, list(q)], 1) if q else np.ones(len(v)) for d in range(degree + 1) for q in itertools.combinations_with_replacement(range(v.shape[1]), d)])


def ledger(p, step, start, view, degree, rng):
    """step(z, x) -> next z, output. view(z, y): what the memory is read from. Sequences for E and for the measures are different."""
    p = {k: np.array(v) for k, v in p.items()}
    u, go, read = Hd.system(p)
    A, B, b, V = p["W"][:-1], p["W"][-1], p["b"], p["V"]

    def follow(x):
        h, z = [np.tile(u, (len(x), 1))], [np.tile(start, (len(x), 1))]
        y = [np.zeros(len(x))]
        for t in range(x.shape[1]):
            new, out = step(z[-1], x[:, t])
            h.append(go(h[-1], x[:, t])); z.append(new); y.append(out)
        return np.array(h), np.array(z), np.array(y)
    h, z, y = follow(Hd.inputs(3000, LONG, rng))
    flat = lambda a: a[1:].reshape(-1, a.shape[-1])
    E = np.linalg.lstsq(table(view(flat(z), y[1:].ravel()), degree), flat(h), rcond=None)[0]
    x = Hd.inputs(RUNS, LONG, rng)
    h, z, y = follow(x)
    e = np.array([h[0]] + [table(view(z[t], y[t]), degree) @ E for t in range(1, LONG + 1)])      # the start is exact: no debt before the first step
    r = h - e
    far = np.array([read(h[t]) - y[t] for t in range(1, LONG + 1)])
    own = np.array([read(e[t]) - y[t] for t in range(1, LONG + 1)])                              # what E(z) itself says wrong
    debt = np.array([go(e[t], x[:, t]) - e[t + 1] for t in range(LONG)])
    slope = []
    for t in range(LONG):
        a, c = (s @ A + x[:, t:t + 1] * B + b for s in (h[t], e[t]))
        gap = a - c
        slope.append(np.where(abs(gap) > 1e-12, (np.maximum(a, 0) - np.maximum(c, 0)) / np.where(abs(gap) > 1e-12, gap, 1), a > 0))
    entries, seen = np.zeros((LONG, LONG, RUNS)), []                                             # [age, when it is made]; the prices from the state at each time, for the first ages
    price = np.tile(p["r"], (LONG, RUNS, 1))                                                      # of the states 1 .. LONG, for the output at once
    slope, old = np.array(slope), range(3, LONG - 12)
    start_price = np.tile(p["r"], (LONG + 1, RUNS, 1))
    for age in range(LONG):
        entries[age, :LONG - age] = (debt[:LONG - age] * price).sum(2)                            # price[t] is that of the state t + 1 for the output age steps later
        if age < 13:
            seen.append(start_price[3:LONG - 12])
            start_price = ((start_price[1:] @ V.T) * slope[:len(start_price) - 1]) @ A.T
        price = ((price[1:] @ V.T) * slope[1:len(price)]) @ A.T
    total, size = np.zeros((LONG, RUNS)), np.zeros((LONG, RUNS))
    for age in range(LONG):
        total[age:] += entries[age, :LONG - age]; size[age:] += abs(entries[age, :LONG - age])
    ages = abs(entries).max((1, 2)) / EPS
    out = dict(identity=float(abs(total + own - far).max()), error=float(abs(far).max()) / EPS, own=float(abs(own).max()) / EPS, no_signs=float((size + abs(own)).max()) / EPS,
               each_age_apart=float(ages.sum() + abs(own).max() / EPS), ages=ages.round(4).tolist())
    R, L, W = np.concatenate([r[t] for t in old]), np.array([q.reshape(-1, len(u)) for q in seen]), np.concatenate([z[t] for t in old])
    side = {1: 16, 2: 5, 3: 3}.get(W.shape[1], 3)
    home = np.zeros(len(W), int)
    for d in range(W.shape[1]):                                                                  # cells with about as many states each
        home = home * side + np.searchsorted(np.quantile(W[:, d], np.linspace(0, 1, side + 1)[1:-1]), W[:, d])

    def directions(R, L):
        """How many directions of the rest hold what any of these rests can do in any of these futures, but NEAR: balanced, and the largest ones. Rest and future are taken from different runs."""
        root = lambda M: (lambda w, U: U * np.sqrt(np.maximum(w, 0)))(*np.linalg.eigh(M))
        P, Q = root(R.T @ R / len(R)), root(np.einsum("kai,kaj->ij", L, L) / len(R))
        U_, s, Vt = np.linalg.svd(P.T @ Q)
        good = int((s > 1e-7 * s[0]).sum())
        right, left = P @ U_[:, :good] / np.sqrt(s[:good]), Q @ Vt[:good].T / np.sqrt(s[:good])
        plain, got = np.linalg.svd(R, full_matrices=False)[2].T, []
        mix = [rng.permutation(len(R)) for _ in range(3)]
        for a, b in ((left, right), (plain, plain)):
            for q in range(a.shape[1] + 1):
                lost = R - (R @ a[:, :q]) @ b[:, :q].T
                if max(abs(np.einsum("ai,kai->ka", lost[m], L)).max() for m in mix) / EPS <= NEAR:
                    break
            got.append(q)
        return got
    out["directions"], out["directions_plain"] = directions(R, L)
    here = [directions(R[home == c], L[:, home == c]) for c in np.unique(home) if (home == c).sum() >= 200]
    out |= dict(cells=len(here), directions_here=float(np.median([a for a, _ in here])), directions_here_most=max(a for a, _ in here))
    luck = rng.permutation(home)                                                                 # control: cells of the same sizes, without meaning
    luck = [directions(R[luck == c], L[:, luck == c])[0] for c in np.unique(home) if (home == c).sum() >= 200]
    out |= dict(directions_luck=float(np.median(luck)), directions_luck_most=max(luck))
    home = home.reshape(len(old), RUNS)

    light, V32, A32, n = slope.astype(np.float32), V.T.astype(np.float32), A.T.astype(np.float32), len(u)

    def closes(own_axes, k):
        """One box of rests for each cell, in axes of the cell or the same for all, k steps at once. Only real pairs are asked, so 'no' is a real no and 'yes' is only a hope. Answer: the output that the boxes allow, as a part of the limit."""
        T, back = {}, {}
        for c in np.unique(home):
            i = (home == c).ravel() if own_axes else np.ones(home.size, bool)
            P, Q = (M + 1e-6 * np.trace(M) / n * np.eye(n) for M in (R[i].T @ R[i] / i.sum(), np.einsum("kai,kaj->ij", L[:, i], L[:, i]) / i.sum()))
            w, U_ = np.linalg.eigh(P); half = U_ * np.sqrt(w)
            T[c] = np.linalg.solve(half.T, np.linalg.eigh(half.T @ Q @ half)[1]); back[c] = np.linalg.inv(T[c])
        jobs = []
        for a in range(0, len(old) - k, 2):
            c, to = home[a], home[a + k]
            G, D = np.array([T[v].T for v in to]).astype(np.float32), 0.
            for t in range(a + k - 1, a - 1, -1):
                D = D + (G @ debt[old[t]][:, :, None])[:, :, 0]
                G = ((G.reshape(-1, n) @ V32).reshape(len(to), n, -1) * light[old[t]][:, None, :]).reshape(len(to) * n, -1) @ A32; G = G.reshape(len(to), n, n)
            jobs.append((c, to, abs(D), abs(G @ np.array([back[v].T for v in c]))))
        c, to, D, M = (np.concatenate(v) for v in zip(*jobs))
        size, last = np.zeros((home.max() + 1, n)), 0.
        reads = np.array([abs(back[v] @ p["r"]) if v in back else np.zeros(n) for v in range(home.max() + 1)])
        for _ in range(100):
            new = size.copy(); np.maximum.at(new, to, D + (M @ size[c][:, :, None])[:, :, 0])
            last = float((new * reads).sum(1).max() / EPS + out["own"])
            if last > 20 or (new <= size * (1 + 1e-3) + 1e-12).all():
                break
            size = new
        return round(min(last, 20.), 3)
    if n > 2:
        out |= {f"{name}_{k}": closes(own_axes, k) for name, own_axes in (("same_axes", False), ("own_axes", True)) for k in (1, 2, 4, 6, 8)}
    return out


def small():
    import reach as R
    V, Z = R.V, R.Z
    done = {(r["task"], r["seed"], r["held"]): r["proved"] for f in ("reach.json", "reach_all.json") for r in json.loads((R.S.RESULTS / f).read_text(encoding="utf8")) if not r["wrong"]}
    held = lambda n: next(k for k in done if k[1] == n[1]["seed"] and k[0] == n[1]["task"])
    for net in (R.B.nets() + R.undecided())[PART::PARTS]:
        row, p = net[1], V.net(net[1])
        law, true, x = Z.program(net), V.true_law(row["task"]), Hd.inputs(2000, 60, np.random.default_rng(3))
        go = lambda z, v, law=law: (lambda q: (q[:, :-1], q[:, -1]))(Hd.features(z, v) @ law)
        s = Hd.system(p)
        real = Hd.play(s, Hd.begin(s, len(x)), x)[1]
        way = {k: float(abs(a - b).max()) / EPS for k, (a, b) in dict(network_program=(real, Hd.run_alone(law, x)[1]), network_rule=(real, Hd.run_alone(true, x)[1]), program_rule=(Hd.run_alone(law, x)[1], Hd.run_alone(true, x)[1])).items()}
        yield dict(task=row["task"], seed=row["seed"], proved=done[held(net)]) | way | ledger(p, go, np.zeros(2), lambda z, y: z, 2, np.random.default_rng(1))


def wide():
    import hidden_eval  # adds the other tasks
    for row in [r for f in ("hidden_train", "hidden_eval_train") for r in json.load(open(f"results/{f}.json", encoding="utf8"))][PART::PARTS]:
        if True:
            size, step, out = Hd.TASKS[row["task"]]

            def go(z, x):
                old = tuple(z.T); new = step(old, x)
                return np.column_stack(new), out(old, new, x)
            yield dict(task=row["task"], seed=row["seed"], variables=size) | ledger(row["net"], go, np.zeros(size), lambda z, y: np.column_stack([z, y]), 4 if size < 3 else 3, np.random.default_rng(1))


if __name__ == "__main__":
    for r in dict(small=small, wide=wide)[sys.argv[1]]():
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) and k != "identity" else v) for k, v in r.items() if k != "ages"}), flush=True)
