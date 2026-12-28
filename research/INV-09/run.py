"""python run.py look|test [places] [seconds for the cases] : the design of README.md. look: places of the text to validate, to make the method; they do not count. test: the 100 places of the evaluation."""
import hashlib, json, sys, time
from multiprocessing import get_context
import numpy as np, torch
from attack import HERE, TEACHER, Reader, fill, letters, memory, room, text
from rule import ANY, Bound, suffix as quick
from dual import Dual, Split, smallest
MOST = 64
def load(): return [(W.double().numpy(), b.double().numpy()) for W, b in torch.load(TEACHER)]
def begin(which, seconds):
    global SECONDS; SECONDS = seconds
    global B, Q, R, X, T, TR; N = load(); B, R, X = Bound(N), Reader(N), Reader(N, torch.float64); Q = Dual(B); TR, va, te = text.data(); T = te if which == "test" else va; torch.set_num_threads(1)
def depth(n, wrong):
    """The most last letters, under n, for which `wrong` finds something."""
    a, b = 0, n
    while b - a > 1: k = (a + b) // 2; a, b = (k, b) if wrong(k) else (a, k)
    return a
def one(at):
    t0 = time.time(); at = int(at); g = np.random.default_rng(at); x = T[at - MOST:at].astype(int)
    with torch.no_grad(): y = X.run(X.hot(T[at - 400:at].astype(int)[None])); top = int(y.argmax()); left = float(room(y, top)[0])
    rule, prices, n, cases = smallest(Q, X, x, top, SECONDS); t1 = time.time(); r = dict(at=at, top=top, left=left, suffix=n, cases=cases, lines=quick(B, x, top))
    m = len(rule) if n else MOST + 1; r["real"] = depth(m, lambda k: letters(R, X, x[MOST - k:], top, T, g) is not None); r["box"] = max(r["real"], depth(m, lambda k: memory(R, X, x[MOST - k:], top, B.one, B.two, g)))
    if rule is None: return r | dict(letters=None, seconds=[t1 - t0, time.time() - t1])
    keep = np.flatnonzero(rule != ANY); needed, yes = [], 0
    for i in keep:
        q = rule.copy(); q[i] = ANY; bad = letters(R, X, q, top, T, g) is not None; needed.append(bad); yes += bad and i > 0 and Q.room(q, top, turns=30, prices=prices)[0] > 0
    if r["real"]: q = x[MOST - r["real"]:]; w, p = Q.room(q, top); yes += w > 0 or Split(Q, X, top, time.time() + 20).holds(q, p)
    with torch.no_grad(): out = int((room(X.run(X.hot(fill(rule, T, g, 2000, 64))), top) < 0).sum())
    return r | dict(letters=len(keep), rule=[[int(len(rule) - i), int(rule[i])] for i in keep], needed=int(sum(needed)), wrong_rules=int(sum(needed[1:])) + (r["real"] > 0), wrong_accepted=int(yes), out=out, attacked=letters(R, X, rule, top, T, g, starts=96, turns=40) is not None, seconds=[t1 - t0, time.time() - t1])
def again(r, most=2000000):
    """Where else the rule can be used, in text to train, and whether the network says there what the rule says."""
    t = TR[:most]; long = max(k for k, _ in r["rule"]); ok = np.ones(len(t) - long + 1, bool)
    for k, a in r["rule"]: ok &= t[long - k:len(t) - k + 1] == a
    at = np.flatnonzero(ok) + long; at = at[at >= 256]; some = at[np.random.default_rng(0).permutation(len(at))[:100]]
    if not len(some): return dict(uses=0, other=0)
    with torch.no_grad(): y = torch.cat([X.run(X.hot(t[q[:, None] - 256 + np.arange(256)].astype(int))) for q in np.array_split(some, len(some) // 50 + 1)])
    return dict(uses=int(len(at)), other=int((room(y, r["top"]) < 0).sum()))
def show(a):
    c = lambda i: "\\n" if i == 95 else chr(i + 32); r = dict((k, c(i)) for k, i in a["rule"]); return "".join(r.get(k, "·") for k in range(max(r), 0, -1)) + " -> " + repr(c(a["top"]))
def main(which, places=100, seconds=240):
    places = int(places); t = time.time(); _, va, te = text.data(); T = te if which == "test" else va; at = np.random.default_rng(909 if which == "test" else 90).integers(500, len(T), places)
    with get_context("spawn").Pool(8, begin, (which, int(seconds))) as pool:
        r = []
        for q in pool.imap_unordered(one, at): r.append(q); print(json.dumps(q), show(q) if q.get("rule") else "", flush=True)
        r.sort(key=lambda q: q["at"]); got = [q for q in r if q["letters"]]; [q.update(u) for q, u in zip(got, pool.map(again, got, chunksize=1))]
    mid = lambda k: float(np.median([np.inf if q[k] is None else q[k] for q in r])); a = dict(which=which, places=places, budget=int(seconds), code={f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:16] for f in ("rule.py", "dual.py", "attack.py", "run.py")}, letters=mid("letters"), suffix=mid("suffix"), cases=sum(q["cases"] for q in r), lines=mid("lines"), real=mid("real"), box=mid("box"), no_rule=sum(q["letters"] is None for q in r), short=sum((q["letters"] or 99) <= 16 for q in r), **{k: sum(q[k] for q in got) for k in ("out", "attacked", "wrong_rules", "wrong_accepted", "needed", "uses", "other")}, used_10=sum(q["uses"] >= 10 for q in got), used_once=sum(q["uses"] >= 1 for q in got), seconds=time.time() - t)
    a["criterion"] = [a["letters"] <= 16, a["out"] == 0 and a["attacked"] == 0, a["wrong_accepted"] == 0]; print(json.dumps(a)); (HERE / "results" / f"{which}.json").write_text(json.dumps(a | dict(rules=r), indent=1))
if __name__ == "__main__": main(*sys.argv[1:])
