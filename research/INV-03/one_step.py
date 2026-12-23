"""INV-03, step 0: does the proof by one step (claim 3 of README.md) tell true programs from false ones in networks built by hand?
Usage: modal run research/INV-02/modal_exploratory.py --what one_step_hand

The state of the network is h = (s, rest) @ A, with A random: no unit holds s, and the rest is memory that no output needs.
The check does not see A. It gets the network, a candidate program and sequences, finds an affine reading of the state and a box, and asks the verifier of INV-02."""
import time

import numpy as np

import verifier as V

ETA, WAIT = .01, 60.                                                  # largest error of one step; seconds for each question
TASKS = ("average", "product", "maximum", "keep", "stopped")          # the first two fade; in the others an old error stays
RHO = dict(average=.5, product=.8, maximum=1., keep=1., stopped=1.)
GATES = [([-1., -1.], [1., -.2]), ([-1., .2], [1., 1.])]              # x and the gate g, which is never near 0
INPUTS = dict(average=[([-1.], [1.])], product=[([-.8], [.8])], maximum=[([-1.], [1.])], keep=GATES, stopped=GATES)
JOBS = [(t, n, trap) for t in TASKS for n, trap in ((1, 0), (4, 0), (16, 0), (4, 1), (16, 1))]
S, X = ("x", 0), ("x", 1)


# ---------------------------------------------------------------- networks: lists of (W, b), row vectors

def out(net, x):
    for W, b in net[:-1]:
        x = np.maximum(x @ W + b, 0)
    return x @ net[-1][0] + net[-1][1]


def before(M, c, net):
    """net(x @ M + c)"""
    return [(M @ net[0][0], c @ net[0][0] + net[0][1])] + net[1:]


def after(net, M, c):
    """net(x) @ M + c"""
    return net[:-1] + [(net[-1][0] @ M, net[-1][1] @ M + c)]


def beside(p, q):
    """Both outputs, for the same input. The shorter one gets layers that change nothing."""
    p, q = list(p), list(q)
    for a, b in ((p, q), (q, p)):
        while len(a) < len(b):
            W, c = a.pop()
            a += [(np.hstack([W, -W]), np.concatenate([c, -c])), (np.vstack([np.eye(W.shape[1]), -np.eye(W.shape[1])]), np.zeros(W.shape[1]))]
    net = [(np.hstack([p[0][0], q[0][0]]), np.concatenate([p[0][1], q[0][1]]))]
    for (W, c), (Z, d) in zip(p[1:], q[1:]):
        net.append((np.block([[W, np.zeros((len(W), Z.shape[1]))], [np.zeros((len(Z), W.shape[1])), Z]]), np.concatenate([c, d])))
    return net


def rule(task):
    """The step of s, exact except for the product. Inputs: s, x and, in the last two, the gate."""
    if task == "average":
        return [(np.array([[.5, -.5], [.5, -.5]]), np.zeros(2)), (np.array([[1.], [-1.]]), np.zeros(1))]
    if task == "maximum":
        return [(np.array([[-1., 1., -1.], [1., 0., 0.]]), np.zeros(3)), (np.array([[1.], [1.], [-1.]]), np.zeros(1))]
    if task == "product":                                             # ((s+x)² - (s-x)²) / 4, each square by straight pieces
        k = np.arange(-2.4, 2.4, .2)
        slope = 2 * k + .2
        w = np.concatenate([slope[:1], np.diff(slope)]) / 4
        return [(np.vstack([np.ones(48), np.repeat([1., -1.], 24)]), np.tile(-k, 2)), (np.concatenate([w, -w])[:, None], np.zeros(1))]
    # c = 1 if g >= .2 and 0 if g <= -.2, then s + part·c·(x - s)
    part = 1. if task == "keep" else .5
    first = (np.array([[0., 0., 1., -1., 1., -1.], [0., 0., 0., 0., -1., 1.], [2.5, 2.5, 0., 0., 0., 0.]]), np.array([.5, -.5, 0., 0., 0., 0.]))
    #  units: c = u0 - u1; s = u2 - u3; x - s = u5 - u4
    second = (np.array([[3., 3., 0., 0.], [-3., -3., 0., 0.], [0., 0., 1., -1.], [0., 0., -1., 1.], [-1., 1., 0., 0.], [1., -1., 0., 0.]]), np.array([-3., -3., 0., 0.]))
    return [first, second, (np.array([[part], [-part], [1.], [-1.]]), np.zeros(1))]


def network(task, n, trap, rng, coordinates=False):
    """One step in the coordinates of h, how to start it and how to read s from it. A trap works until a hidden counter is full."""
    k, m = n - 1, len(INPUTS[task][0][0])
    cut = np.zeros((n + m, 1 + m)); cut[0, 0] = 1; cut[n:, 1:] = np.eye(m)
    net = before(cut, np.zeros(1 + m), rule(task))
    if k:
        W = rng.normal(size=(n + m, k))
        for rows, share in ((slice(0, 1), .3), (slice(1, n), .5), (slice(n, n + m), .2)):
            W[rows] *= share / abs(W[rows]).sum(0)
        b, back, c = np.zeros(k), np.eye(k), np.full(k, -.3)
        if trap:                                                      # the first of the rest counts: j' = min(j + .02, 1)
            W[:, 0] = 0; W[1, 0] = -1; b[0] = .98; back[0, 0] = -1; c[0] = 1
        net = beside(net, [(W, b), (back, c)])
        if trap:                                                      # and the bomb goes off after 45 steps
            bomb = np.zeros((n + m, 1)); bomb[1, 0] = 1
            both = beside(net, [(bomb, np.array([-.9])), (np.array([[3.]]), np.zeros(1))])
            join = np.vstack([np.eye(n), np.eye(n)[:1]])
            net = after(both, join, np.zeros(n))
    A = np.linalg.qr(rng.normal(size=(n, n)))[0] * rng.uniform(.5, 2, n)
    back = np.linalg.inv(A)
    wide = np.zeros((n + m, n + m)); wide[:n, :n] = back; wide[n:, n:] = np.eye(m)
    return after(before(wide, np.zeros(n + m), net), A, np.zeros(n)), A[0], back[:, 0], *([back] if coordinates else [])


# ---------------------------------------------------------------- programs: (expression, network or None); the step is their sum

def programs(task):
    half = lambda a: ("+", ("*", 1 - a, S), ("*", a, X))
    late = lambda t, usual, other: ("if", [(1, ">", t)], other, usual)
    gate = lambda t, a: ("if", [(2, ">", t)], half(a), S)
    maximum = rule("maximum")
    return dict(average=dict(true=(half(.5), None), near=(half(.55), None), rare=(late(.9, half(.5), ("+", half(.5), .05)), None)),
                product=dict(true=(("*", S, X), None), near=(("*", .95, ("*", S, X)), None), rare=(late(.7, ("*", S, X), ("*", .9, ("*", S, X))), None)),
                maximum=dict(true=(0., maximum), near=(("*", .05, X), maximum), rare=(late(.9, 0., .05), maximum)),
                keep=dict(true=(gate(0., 1.), None), near=(gate(0., .95), None), rare=(gate(.3, 1.), None)),
                stopped=dict(true=(gate(0., .5), None), near=(gate(0., .55), None), rare=(gate(.3, .5), None)))[task]


def step(p, q):
    return np.array([V.run(p[0], r) for r in q]) + (out(p[1], q)[:, 0] if p[1] else 0)


def put(e, new):
    """The program with `new` in place of the state."""
    if e == S:
        return new
    if not isinstance(e, tuple) or e[0] == "x":
        return e
    return ("if", e[1], put(e[2], new), put(e[3], new)) if e[0] == "if" else (e[0], put(e[1], new), put(e[2], new))


def shift(e, by):
    """The inputs of the program come after the n coordinates of the state."""
    if not isinstance(e, tuple):
        return e
    if e[0] == "x":
        return ("x", e[1] + by) if e[1] else e
    return ("if", [(i + by, o, t) for i, o, t in e[1]], shift(e[2], by), shift(e[3], by)) if e[0] == "if" else (e[0], shift(e[1], by), shift(e[2], by))


# ---------------------------------------------------------------- the check

def draw(task, m, rng):
    boxes = np.array(INPUTS[task])[rng.integers(len(INPUTS[task]), size=m)]
    return rng.uniform(boxes[:, 0], boxes[:, 1])


def play(net, start, p, task, rng, runs=300, length=30):
    """States of the network and of the program along the same sequences."""
    s = rng.uniform(-1, 1, runs)
    h, H, Q = np.outer(s, start), [], []
    for _ in range(length):
        H.append(h); Q.append(s)
        x = draw(task, runs, rng)
        h, s = out(net, np.hstack([h, x])), step(p, np.column_stack([s, x]))
    return np.concatenate(H), np.concatenate(Q)


def frames(H, w, net, task, rng):
    """Coordinates for the state: the first is always the reading w. Three guesses for the others."""
    n = len(w)
    x = draw(task, len(H), rng)
    M = np.linalg.lstsq(np.column_stack([H, x, np.ones(len(H))]), out(net, np.hstack([H, x])), rcond=None)[0][:n]
    turn = np.linalg.eig(M)[1]
    rest = np.linalg.svd(w[:, None])[0][:, 1:]
    for name, many in (("own", np.linalg.eigh(np.cov((H @ rest).T))[1] if n > 2 else np.eye(n - 1)), ("modes", None), ("units", None)):
        many = rest @ many if name == "own" else np.hstack([turn.real, turn.imag]) if name == "modes" else np.eye(n)
        pick = [w / np.linalg.norm(w)]
        for c in many.T:                                              # the first ones that are independent
            c = c / (np.linalg.norm(c) + 1e-300)
            if len(pick) < n and np.linalg.svd(np.array(pick + [c]))[1][-1] > 1e-3:
                pick.append(c)
        if len(pick) == n:
            yield name, np.column_stack([w] + pick[1:])
        if n == 1:
            return


def ask(net, prog, domain, eps):
    r = V.verify(net, prog, domain, eps, WAIT)
    return dict(status=r["status"], seconds=r["seconds"])


def check(net, start, p, task, rng, tilt=None):
    """Is the program p what the network does with its state, for every length? Needs a box that a step never leaves, and the relation inside it."""
    H, s = play(net, start, p, task, rng)
    n, m = H.shape[1], len(INPUTS[task][0][0])
    fit = np.linalg.lstsq(np.column_stack([H, np.ones(len(H))]), s, rcond=None)[0]
    w, v = fit[:n], fit[n]
    if tilt is not None:                                              # a wrong reading, for the control
        w = w + tilt
    first = None
    for name, M in frames(H, w, net, task, rng):
        off = np.concatenate([[v], np.zeros(n - 1)])
        Z = H @ M + off
        mid, r = (Z.max(0) + Z.min(0)) / 2, np.maximum(np.ptp(Z, 0) / 2, 1e-3) * 1.25
        back = np.linalg.inv(M)

        def move(r):                                                  # one step, from t in [-1, 1]^n and the inputs to the next t
            W = np.zeros((n + m, n + m)); W[:n, :n] = r[:, None] * back; W[n:, n:] = np.eye(m)
            return after(before(W, np.concatenate([(mid - off) @ back, np.zeros(m)]), net), M / r, (off - mid) / r)

        def relation(r):
            reading = after(move(r), np.eye(n)[:, :1] * r[0], mid[:1])
            if p[1]:                                                  # the network part of the program goes to the other side
                W = np.zeros((n + m, 1 + m)); W[0, 0] = r[0]; W[n:, 1:] = np.eye(m)
                reading = after(beside(reading, before(W, np.concatenate([mid[:1], np.zeros(m)]), p[1])), np.array([[1.], [-1.]]), np.zeros(1))
            return ask(reading, put(shift(p[0], n - 1), ("+", float(mid[0]), ("*", float(r[0]), S))), box, ETA)

        box = [(np.concatenate([-np.ones(n), lo]), np.concatenate([np.ones(n), hi])) for lo, hi in INPUTS[task]]
        if first is None:
            first = dict(relation_near_the_data=relation(r))
        start_r, closed = r.copy(), False
        for _ in range(80):                                           # grow the box until no sample leaves it; the proof comes after
            t = rng.uniform(-1, 1, (4000, n)); t[::2] = np.sign(t[::2])
            far = abs(out(move(r), np.hstack([t, draw(task, 4000, rng)]))).max(0)
            if (far <= .98).all():
                closed = True
                break
            r = np.where(far > .98, r * np.maximum(far, 1) * 1.03, r)
            if (r > 100 * start_r).any():
                break
        if not closed:
            continue
        sides = []
        for i in range(n):
            sides.append(ask(after(move(r), np.eye(n)[:, i:i + 1], np.zeros(1)), 0., box, 1.))
            if sides[-1]["status"] != "certified":
                break
        if len(sides) == n and all(q["status"] == "certified" for q in sides):
            inside = bool((abs((np.outer([-1., 1.], start) @ M + off - mid) / r) <= 1).all())
            q = relation(r)
            return first | dict(frame=name, box=True, inside=inside, relation=q, reading=float(r[0]), every_length=inside and q["status"] == "certified" and RHO[task] < 1)
    return first | dict(box=False, every_length=False)


def run(job):
    task, n, trap = job
    rng = np.random.default_rng([TASKS.index(task), n, trap, 803])
    net, start, read = network(task, n, trap, rng)
    rows, t0 = [], time.perf_counter()
    P = programs(task)
    cases = [(name, p, None) for name, p in P.items()] + ([("wrong reading", P["true"], .3 * np.linalg.norm(read) * np.linalg.svd(read[:, None])[0][:, 1])] if n > 1 else [])
    for name, p, tilt in cases[:1] if trap else cases:
        H, s = play(net, start, p, task, np.random.default_rng(1), 300, 31)
        long, q = play(net, start, p, task, np.random.default_rng(2), 100, 200)
        rows.append(dict(task=task, units=n, trap=bool(trap), program=name, error_30=float(abs(H @ read - s).max()), error_200=float(abs(long @ read - q).max())) | check(net, start, p, task, rng, tilt))
    return dict(rows=rows, seconds=time.perf_counter() - t0)


def table(results):
    for r in results:
        for q in r["rows"]:
            print(f"{q['task']:8s} {q['units']:2d} {'TRAP' if q['trap'] else '    '} {q['program']:13s} | error in 30 steps {q['error_30']:.4f}, 200 {q['error_200']:.4f} | near the data {q['relation_near_the_data']['status']:14s} | box {q.get('frame', 'none'):5s} | relation in it {q.get('relation', {}).get('status', '-'):14s} | every length {q['every_length']}")
        print(f"  {r['seconds']:.0f} s")
