"""INV-03 (theory/COMMON.md, section 15): a program out of any network, only by asking it. Nothing here knows what is inside: a network is a function that gives its answers to streams of inputs.
What a network remembers after a past is, by definition, what it would answer to the futures. So its answers to a few fixed futures are its memory, in any kind of network, also when the memory grows with the past.
1 the modes: two pasts are in the same mode if the same long future makes them the same.   2 in each mode, the fewest numbers from which those answers follow.   3 short formulas of those numbers and the input.   4 streams never used before: how far the program is from the network, with what doubt (theory/Theory/Sampled.lean).
Usage: python ask.py '{"nets": ["two_dev"], "first": 0, "last": 1}'      python ask.py '{"train": {"laws": 2, "seed": 1, "modes": 0, "kinds": ["transformer"]}, "out": "ask_dev"}'    (torch, cloud only)"""
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import sealed
import two

LIMIT, LONG = .15, 200                                                   # what we want, and the inputs of each stream of the test
D = torch.float64


# --- streams, and networks that only answer

NATURAL = []                                                             # a real series, when the streams have to be like it
HARD = []                                                                # lists of inputs with which a program failed: only for the fit, never in the streams of the test


def streams(rng, runs, long, n):
    """The law of the streams, that is a part of what is claimed. In each one its own habits: numbers anywhere, or at the ends, or that stay for a while; and words that come often or seldom."""
    if NATURAL:                                                          # pieces of the series, from any point, moved a little and with small errors
        y = np.concatenate([NATURAL[0], NATURAL[0][::-1]])
        x = y[(rng.integers(0, len(y), (runs, 1)) + np.arange(long)) % len(y)]
        return (x * rng.uniform(.8, 1.2, (runs, 1)) + rng.uniform(-.2, .2, (runs, 1)) + rng.uniform(-.05, .05, x.shape)).clip(-1, 1), np.zeros((runs, long), int)
    x = rng.uniform(-1.2, 1.2, (runs, long)).clip(-1, 1)
    style = rng.integers(0, 4, runs)
    x[style == 1] = np.sign(x[style == 1])
    stay = rng.random((runs, long)) < rng.choice([.5, .8, .95], (runs, 1))
    stay[:, 0], stay[style < 2] = False, False
    x = np.take_along_axis(x, np.maximum.accumulate(np.where(stay, 0, np.arange(long)), 1), 1)
    x[style == 3] = np.sign(x[style == 3])
    w = np.where(rng.random((runs, long)) < rng.choice([.3, .7, .95], (runs, 1)), 0, rng.integers(0, n, (runs, long))) if n > 1 else np.zeros((runs, long), int)
    return x, w


class Whole(torch.nn.Module):
    """Two layers of attention over all the past, with four heads, as in language models: normalised, and with a weight that falls with the age (ALiBi). Its memory grows for ever.
    `near`: also a learned weight for each of the last ages, as in T5.   `first`: a mark before the first input, as in language models. Without it an average of equal inputs is the same after one and after many, so the network cannot know that it is at the start."""

    def __init__(self, n, d=32, heads=4, near=0, first=False):
        super().__init__()
        self.first = torch.nn.Parameter(torch.randn(d) * .5) if first else None
        self.near = torch.nn.Parameter(torch.zeros(2, heads, near + 1)) if near else None
        self.heads, self.into, self.out = heads, torch.nn.Linear(n, d), torch.nn.Linear(d, 1)
        self.q, self.o, self.f = [torch.nn.ModuleList(torch.nn.Linear(a, b) for _ in range(2)) for a, b in ((d, 3 * d), (d, d), (d, 2 * d))]
        self.g = torch.nn.ModuleList(torch.nn.Linear(2 * d, d) for _ in range(2))
        self.norm = torch.nn.ModuleList(torch.nn.LayerNorm(d) for _ in range(5))

    def forward(self, v):
        h = self.into(v)
        if self.first is not None:
            h = torch.cat([self.first.expand(len(h), 1, -1), h], 1)
        R, T, _ = h.shape
        t = torch.arange(T)
        age = (t[:, None] - t[None]).to(h.dtype)
        mask = torch.where(age >= 0, -age * 2. ** -torch.arange(self.heads)[:, None, None], -torch.inf).to(h.dtype)
        for i in range(2):
            q, k, u = self.q[i](self.norm[2 * i](h)).view(R, T, self.heads, -1).transpose(1, 2).chunk(3, -1)
            now = mask if self.near is None else mask + self.near[i][:, age.long().clip(0, self.near.shape[2] - 1)]
            h = h + self.o[i](torch.nn.functional.scaled_dot_product_attention(q, k, u, attn_mask=now).transpose(1, 2).reshape(R, T, -1))
            h = h + self.g[i](torch.nn.functional.gelu(self.f[i](self.norm[2 * i + 1](h))))
        return self.out(self.norm[4](h))[:, T - v.shape[1]:, 0]


class Gated(torch.nn.Module):
    """A GRU or an LSTM of ordinary size, with two layers."""

    def __init__(self, n, kind):
        super().__init__()
        self.r, self.out = getattr(torch.nn, kind)(n, 64, 2, batch_first=True), torch.nn.Linear(64, 1)

    def forward(self, v):
        return self.out(self.r(v)[0])[..., 0]


class Window(torch.nn.Module):
    """Convolutions that see 1, 2, 4, 8 and 16 inputs back: no memory at all, only a window of 32."""

    def __init__(self, n, d=32):
        super().__init__()
        self.into, self.out = torch.nn.Linear(n, d), torch.nn.Linear(d, 1)
        self.c = torch.nn.ModuleList(torch.nn.Conv1d(d, d, 2, dilation=2 ** i) for i in range(5))

    def forward(self, v):
        h = self.into(v).transpose(1, 2)
        for i, c in enumerate(self.c):
            h = h + torch.nn.functional.gelu(c(torch.nn.functional.pad(h, (2 ** i, 0))))
        return self.out(h.transpose(1, 2))[..., 0]


BIG = {"transformer": Whole, "large GRU": lambda n: Gated(n, "GRU"), "large LSTM": lambda n: Gated(n, "LSTM"), "convolution": Window, "transformer with a start": lambda n: Whole(n, near=16, first=True)}


def heard(x, w, n):
    return torch.stack([torch.tensor(x, dtype=torch.float32)] + [torch.tensor(w == k, dtype=torch.float32) for k in range(1, n)], -1)


def train(job):
    kind, rule, seed, steps = job
    torch.set_num_threads(1)
    torch.manual_seed(int(np.random.SeedSequence(seed).generate_state(1)[0]))
    t0, rng, n = time.perf_counter(), np.random.default_rng(seed), words_of(rule)
    net = BIG[kind](n)
    o = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.)
    plan = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, total_steps=steps)
    for _ in range(steps):
        x, w = streams(rng, 128, 40, n)
        e = (net(heard(x, w, n)) - torch.tensor(right(rule, x, w), dtype=torch.float32)) ** 2
        o.zero_grad()
        (e.mean() + (e ** 2).mean().sqrt()).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        o.step()
        plan.step()
    r = dict(kind=kind, rule=rule, seed=seed, numbers=sum(q.numel() for q in net.parameters()), net={k: v.numpy().round(7).tolist() for k, v in net.state_dict().items()})
    x, w = streams(np.random.default_rng(9), 2000, LONG, n)
    return r | dict(error=float(abs(asked(r)(x, w) - right(rule, x, w)).max()), seconds=round(time.perf_counter() - t0))


def words_of(rule):
    return len(rule["go"]) if "go" in rule else 1


def right(rule, x, w):
    return two.follow(rule, x, w) if "go" in rule else sealed.follow(rule, x)


def asked(r):
    """Any network of the results, as a function (numbers, words) -> answers. runs x times."""
    n = words_of(r["rule"])
    if r["kind"] in BIG:
        net = BIG[r["kind"]](n)
        net.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in r["net"].items()})
        call = lambda x, w: net(heard(x, w, n)).double().numpy()
    else:
        small = two.opened(r)
        call = lambda x, w: two.played(small, x, w)

    def answers(x, w):
        some = max(32, 2048 * 200 ** 2 // max(200, x.shape[1]) ** 2)      # attention over all the past needs memory for each pair of times
        with torch.no_grad():
            return np.concatenate([call(x[i:i + some], w[i:i + some]) for i in range(0, len(x), some)])
    return answers


# --- the program

def powers(numbers, degree):
    """The products of the numbers and of the input, the shortest first."""
    return [e for s in range(degree + 1) for e in sorted(itertools.product(range(s + 1), repeat=numbers + 1), reverse=True) if sum(e) == s]


def terms(z, x, degree):
    """z: runs x numbers."""
    v = torch.cat([z, x[:, None]], 1)
    p = [torch.ones_like(v), v]
    for _ in range(degree - 1):
        p.append(p[-1] * v)
    p = torch.stack(p)                                                   # power, run, number
    return torch.stack([torch.stack([p[k, :, i] for i, k in enumerate(e) if k]).prod(0) if any(e) else torch.ones_like(x) for e in powers(z.shape[1], degree)], 1)


def run(p, x, w):
    """The program alone. Its numbers never leave [-1.5, 1.5]: that is part of the program."""
    x, w, go = torch.as_tensor(x), torch.as_tensor(w), torch.tensor(p["go"])
    k, z, y, n = torch.full((len(x),), p["k0"]), torch.tensor(p["z0"]).expand(len(x), -1), [], len(go)
    laws, outs = torch.tensor(p["laws"]), torch.tensor(p["outs"])
    for t in range(x.shape[1]):
        F, at = terms(z, x[:, t], p["degree"]), k * n + w[:, t]
        y.append((outs[at] * F).sum(1))
        k, z = go[w[:, t], k], (laws[at] * F[:, None]).sum(2).clip(-1.5, 1.5)
    return torch.stack(y, 1).numpy()


def pasts(answers, n, many=6000, seed=0):
    """Pasts of many lengths, the input that came after each one, and what the network answers to the same few futures before that input and after it."""
    rng = np.random.default_rng(seed)
    fx, fw = streams(rng, 14, 4, n)
    out = []
    for long in (0, 1, 2, 3, 5, 8, 13, 21, 34, 55):
        x, w = streams(rng, many // 10, long + 1, n)
        w[:, -1] = np.arange(len(w)) % n
        glue = lambda a, f: np.concatenate([np.repeat(a, len(f), 0), np.tile(f, (len(a), 1))], 1)
        see = lambda t: answers(glue(x[:, :t], fx), glue(w[:, :t], fw))[:, t:].reshape(len(x), -1)
        out.append((see(long), see(long + 1), x[:, -1], w[:, -1], answers(x, w)[:, -1], [(a[:t], b[:t]) for t in (long, long + 1) for a, b in zip(x, w)]))
    A, B, x, w, y = [np.concatenate([o[i] for o in out]) for i in range(5)]
    return A, B, x, w, y, [q for o in out for q in o[5][:len(o[5]) // 2]], [q for o in out for q in o[5][len(o[5]) // 2:]]


def modes(answers, n, before, after, long=60):
    """Two pasts are in the same mode if the same long future makes their answers the same. Nobody says how many modes there are. Gives the mode of each past, -1 when it is not clear."""
    if n == 1:
        futures = [streams(np.random.default_rng(5), 3, long, 1)]
    else:
        rng = np.random.default_rng(5)
        futures = [(streams(rng, 1, long, 1)[0], np.full((1, long), w)) for w in range(n)] + [streams(rng, 3, long, n)]
    fx, fw = [np.concatenate([f[i] for f in futures]) for i in (0, 1)]
    marks = []
    for list_ in (before, after):
        M = np.zeros((len(list_), len(fx), 8))
        for t in sorted({len(a) for a, _ in list_}):
            i = [j for j, q in enumerate(list_) if len(q[0]) == t]
            x, w = [np.concatenate([np.repeat(np.array([list_[j][s] for j in i]).reshape(len(i), t), len(fx), 0), np.tile(f, (len(i), 1))], 1) for s, f in ((0, fx), (1, fw))]
            M[i] = answers(x, w.astype(int))[:, -8:].reshape(len(i), len(fx), 8)
        marks.append(M.reshape(len(list_), -1))
    size, centres = .06 * max(np.concatenate(marks).std(), .05), []
    far = lambda m, c: abs(m - c).max(-1)
    for m in np.concatenate(marks):
        if all(far(m, c) > size for c in centres):
            centres.append(m)
        if len(centres) > 60:
            return None
    count = [sum((far(m, c) < size).mean() for m in marks) for c in centres]
    keep = []
    for i in np.argsort(count)[::-1]:                                    # a past on its way from one mode to another is not a mode
        if count[i] > .02 and all(far(centres[i], centres[j]) > size for j in keep):
            keep.append(i)
    if not keep or len(keep) > 8:
        return None
    F = [np.stack([far(m, centres[j]) for j in keep], 1) for m in marks]
    return [np.where(f.min(1) < 1.5 * size, f.argmin(1), -1) for f in F], len(keep)


def numbers_of(A, many, seed=0, rounds=250):
    """The fewest numbers behind the answers A: directions V for which all the answers are smooth formulas of V A. Starts from the directions of most movement and from others, and Adam."""
    A = torch.tensor(A)
    mean = A.mean(0)
    S = torch.linalg.svd(A - mean, full_matrices=False)
    m = min(8, S[2].shape[0])
    R, W = (A - mean) @ S[2][:m].T, S[2][:m]
    scale, g = R.std(0).clip(min=1e-3 * float(R.std(0)[0])), torch.Generator().manual_seed(seed)
    best = None
    for start in range(4):
        V = torch.zeros(many, m, dtype=D)
        V[range(many), range(many)] = 1 / scale[:many]
        if start:
            V = V + torch.randn(many, m, dtype=D, generator=g) * (.7 / scale[0])
        V.requires_grad_()
        o = torch.optim.Adam([V], 3e-2 / float(scale[0]))
        for i in range(rounds):
            z = R @ V.T
            z = (z - z.mean(0)) / z.std(0) / 2
            F = terms(z[:, :-1], z[:, -1], 3) if many > 1 else torch.stack([z[:, 0] ** k for k in range(4)], 1)
            C = torch.linalg.solve(F.T @ F + 1e-6 * len(F) * torch.eye(F.shape[1], dtype=D), F.T @ R)
            e = ((R - F @ C) ** 2).sum()
            if i < rounds - 1:
                o.zero_grad()
                e.backward()
                o.step()
        if best is None or float(e) < best[0]:
            best = float(e), V.detach()
    U = torch.linalg.qr((best[1] @ W).T)[0].T
    z = (A - mean) @ U.T
    lo, hi = z.min(0)[0], z.max(0)[0]
    U = U * (2 / (hi - lo) / 1.05)[:, None]
    return U.numpy(), (-(hi + lo) / (hi - lo) / 1.05 - U @ mean).numpy(), (best[0] / float((R ** 2).sum())) ** .5


def fitted(F, y, rounds=12):
    """A formula with most weight where it is worst (Lawson)."""
    w = torch.ones(len(F), dtype=D) / len(F)
    for _ in range(rounds):
        c = torch.linalg.solve((F * w[:, None]).T @ F + 1e-9 * torch.eye(F.shape[1], dtype=D), (F * w[:, None]).T @ y)
        e = (F @ c - y).abs()
        e = e.max(1)[0] if e.ndim > 1 else e
        w = w * (e / e.max().clip(min=1e-12) + .02)
        w = w / w.sum()
    return c.T.numpy()


def program(data, which, K, n, numbers, degree):
    """The first formulas, from single steps."""
    A, B, x, w, y, *_ = data
    (k, k2), go, see = which, np.zeros((n, K), int), []
    for q in range(K):
        see.append(numbers_of(np.concatenate([A[k == q], B[k2 == q]])[:3000], numbers))
    laws, outs = np.zeros((K * n, numbers, len(powers(numbers, degree)))), np.zeros((K * n, len(powers(numbers, degree))))
    for q, v in itertools.product(range(K), range(n)):
        i = (k == q) & (w == v) & (k2 >= 0)
        count = np.bincount(k2[i], minlength=K)
        if i.sum() < 30 or count.max() < .95 * i.sum():
            return None
        go[v, q] = to = count.argmax()
        i &= k2 == to
        F = terms(torch.tensor(A[i] @ see[q][0].T + see[q][1]), torch.tensor(x[i]), degree)
        laws[q * n + v] = fitted(F, torch.tensor(B[i] @ see[to][0].T + see[to][1]))
        outs[q * n + v] = fitted(F, torch.tensor(y[i]))
    return dict(go=go, laws=laws, outs=outs, k0=int(k[0]), z0=see[k[0]][0] @ A[0] + see[k[0]][1], degree=degree, numbers=numbers) if k[0] >= 0 else None


def polish(answers, p, rounds, seed=4, long=40, many=8000, masks=None):
    """All the formulas together, so that the program run alone stays near the network: Adam on real streams, with most weight where it is worst."""
    n, rng = len(p["go"]), np.random.default_rng(seed)
    X, W = streams(rng, many, long, n)
    for q in HARD:                                                       # some streams begin near them
        some, q = rng.choice(many, 600), np.array(q)[-long:]
        X[some, :len(q)] = (q + rng.uniform(-.1, .1, (600, len(q))) * rng.integers(0, 2, (600, 1))).clip(-1, 1)
    X, W, Y, go = torch.tensor(X), torch.tensor(W), torch.tensor(answers(X, W)), torch.tensor(p["go"])
    q = [torch.tensor(p[k], requires_grad=True) for k in ("laws", "outs", "z0")]
    masks = [v.detach() != 0 for v in q[:2]]
    o = torch.optim.Adam(q, 4e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(o, 1e-2, total_steps=rounds)
    hard, best = torch.arange(0), (np.inf, None)
    for i in range(rounds):
        some = torch.cat([torch.tensor(rng.integers(0, many, 384)), hard])
        x, w, y = X[some], W[some], Y[some]
        k, z, far = torch.full((len(some),), p["k0"]), q[2].expand(len(some), -1), []
        for t in range(long):
            F, at = terms(z, x[:, t], p["degree"]), k * n + w[:, t]
            far.append(((q[1] * masks[1])[at] * F).sum(1) - y[:, t])
            k, z = go[w[:, t], k], ((q[0] * masks[0])[at] * F[:, None]).sum(2).clip(-1.5, 1.5)
        far = torch.stack(far).abs()
        o.zero_grad()
        ((far ** 8).mean() + 1e-24).pow(1 / 8).backward()
        torch.nn.utils.clip_grad_norm_(q, 1.)
        o.step()
        plan.step()
        hard = some[far.detach().max(0).values.argsort(descending=True)[:128]].unique()
    laws, outs = [(v.detach() * m).numpy() for v, m in zip(q, masks)]
    return p | dict(laws=laws, outs=outs, z0=q[2].detach().numpy())


def shorter(answers, p, look, goal, say):
    """Without the terms that say least, while it stays within the goal."""
    far = look(p)
    for cut in (.003, .006, .012, .025, .05, .1, .15):
        less = p | {k: np.where(abs(p[k]) >= cut, p[k], 0.) for k in ("laws", "outs")}
        if size(less) == size(p):
            continue
        less = polish(answers, less, 400)
        now = look(less)
        if now > goal:
            break
        p, far = less, now
    return p, far


def size(p):
    return int((p["laws"] != 0).sum() + (p["outs"] != 0).sum())


def extract(answers, n, limit=LIMIT, say=lambda *q: None, most=3):
    """The first program, from the shortest forms to the longest, that stays within a part of the limit. If none does, the nearest."""
    data = pasts(answers, n)
    which, K = modes(answers, n, data[5], data[6]) or (None, 1)
    if which is None or program(data, which, K, n, 1, 2) is None:         # no clear modes: the numbers have to do it all
        which, K = [np.zeros(len(data[0]), int)] * 2, 1
    X, W = streams(np.random.default_rng(77), 4000, LONG, n)
    Y = answers(X, W)
    look = lambda p: float(np.nan_to_num(abs(run(p, X, W) - Y), nan=1e9).max())
    say("modes", K, np.bincount(which[0] + 1, minlength=K + 1).tolist())
    best = None
    for numbers, degree in sorted(itertools.product(range(1, most + 1), (2, 3)), key=lambda q: len(powers(*q)) * (q[0] + 1)):
        p = polish(answers, program(data, which, K, n, numbers, degree), 1200)
        far = look(p)
        say("numbers", numbers, "degree", degree, "terms", size(p), "seen", round(far, 4))
        if best is None or far < best[1]:
            best = p, far
        if far < .7 * limit:
            break
    p, far = best
    return shorter(answers, p, look, max(.7 * limit, 1.1 * far), say)


# --- what the streams prove

def sampled(answers, p, n, seed, part=1e-4, doubt=1e-9, long=LONG):
    """Streams never used before. With probability 1 - doubt, less than a part `part` of all the streams takes the program further from the network than the largest distance seen here (Lean, worst_seen)."""
    many, rng, worst, where = int(np.ceil(np.log(doubt) / np.log1p(-part))), np.random.default_rng([seed, 99]), [], None
    for i in range(0, many, 8192):
        x, w = streams(rng, min(8192, many - i), long, n)
        d = np.nan_to_num(abs(answers(x, w) - run(p, x, w)), nan=1e9).max(1)
        if not worst or d.max() > max(map(np.max, worst)):
            where = x[d.argmax()].round(3).tolist()
        worst.append(d)
    worst = np.concatenate(worst)
    return dict(streams=many, worst=float(worst.max()), ordinary=float(np.median(worst)), part=part, doubt=doubt), worst


def rounded(p):
    """The program that is printed is the one that is tested: four figures."""
    return p | {k: np.array([float(f"{v:.4g}") for v in np.ravel(p[k])]).reshape(np.shape(p[k])) for k in ("laws", "outs", "z0")}


def text(p):
    names, n, es = "abc"[:p["numbers"]] + "x", len(p["go"]), powers(p["numbers"], p["degree"])
    one = lambda C: " ".join(f"{a:+.4g}" + "".join(f" {m}" + (f"^{q}" if q > 1 else "") for m, q in zip(names, e) if q) for a, e in zip(C, es) if a) or "0"
    rows = [f"start: mode {p['k0']}, " + ", ".join(f"{m} = {v:.4g}" for m, v in zip(names, p["z0"]))]
    return rows + [f"mode {i // n}, word {i % n}: answer = {one(p['outs'][i])}; " + "; ".join(f"next {m} = {one(C)}" for m, C in zip(names, p["laws"][i])) + f"; mode {p['go'][i % n][i // n]}" for i in range(len(p["outs"]))]


def whole(job):
    """One network: the program, what the streams prove, if a second sample of streams agrees, and changed programs."""
    r, seed, more = job
    torch.set_num_threads(1)
    NATURAL[:] = [sealed.series(r["rule"]["series"])] if more.get("natural") else []
    more = {k: v for k, v in more.items() if k != "natural"}
    answers, n, t0, name = asked(r), words_of(r["rule"]), time.time(), f"{r['kind']} {r['seed'][1:]}"
    say = lambda *q: print(name, *q, round(time.time() - t0), "s", flush=True)
    row = dict(kind=r["kind"], seed=r["seed"], modes=len(r["rule"]["go"][0]) if n > 1 else 1, learned=round(r["error"], 4))
    got = extract(answers, n, say=say)
    p, far = rounded(got[0]), got[1]
    row |= dict(seconds=round(time.time() - t0), found=len(p["go"][0]), numbers=p["numbers"], degree=p["degree"], terms=size(p), chosen=round(far, 4), program=text(p))
    said, _ = sampled(answers, p, n, seed, **more)
    _, again = sampled(answers, p, n, seed + 1, **more)                    # does it hold for as many streams more?
    changed = []
    for moved in (p | dict(outs=p["outs"] + np.eye(1, p["outs"].shape[1]) * .3), p | dict(laws=-p["laws"])):
        x, w = streams(np.random.default_rng(5), 4000, LONG, n)
        true = abs(run(moved, x, w) - answers(x, w)).max(1)
        s, _ = sampled(answers, moved, n, seed + 2, part=1e-3, long=more.get("long", LONG))
        changed.append((round(s["worst"], 4), float((true > s["worst"]).mean())))
    x, w = streams(np.random.default_rng(6), 8192, LONG, n)                # and how far the answer "always the same" is, to compare
    Y = answers(x, w)
    far = streams(np.random.default_rng([seed, 7]), 500, 1000, n)         # five times longer than what is claimed: only looked at
    row["longer"] = float((abs(answers(*far) - run(p, *far)).max(1) > said["worst"]).mean())
    row |= said | dict(nothing=round(float(np.quantile(abs(Y - (Y.max() + Y.min()) / 2).max(1), .5)), 4), ordinary=round(said["ordinary"], 4), worst=round(said["worst"], 4), beyond=float((again > said["worst"]).mean()), changed=changed, all_seconds=round(time.time() - t0))
    say("worst", row["worst"], "ordinary", row["ordinary"], "beyond", row["beyond"], "terms", row["terms"])
    return row


if __name__ == "__main__":
    job, where = json.loads(sys.argv[1]), Path(__file__).parent / "results"
    file = where / f"{job['out']}.json"
    with Pool(job.get("threads", 16)) as P:
        rows = []
        if "train" in job:
            t = job["train"]
            rng = np.random.default_rng([t["seed"], 15])
            rules = [two.law(rng, t["modes"]) if t["modes"] else sealed.law(rng, False) for _ in range(t["laws"])]
            todo, f = [(k, rule, [t["seed"], i, j], t.get("steps", 6000)) for i, rule in enumerate(rules) for j, k in enumerate(BIG) if k in t.get("kinds", BIG)], train
        else:
            todo, f = [(r, job.get("seed", 0), job.get("more", {})) for q in job["nets"] for r in json.loads((where / f"{q}.json").read_text(encoding="utf8"))[job.get("first", 0):job.get("last")]], whole
        for r in P.imap_unordered(f, todo, chunksize=1):
            rows.append(r)
            if f is train:
                print(r["kind"], r["seed"], "error", round(r["error"], 4), r["seconds"], "s", flush=True)
            file.write_text(json.dumps(sorted(rows, key=lambda r: (r["kind"], r["seed"]))), encoding="utf8")
