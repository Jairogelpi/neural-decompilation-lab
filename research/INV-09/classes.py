"""python classes.py : exploratory. Can rules be used again if they speak of CLASSES of letters ("a digit", "a quote", "any letter") and not of letters? How much of the text do they cover all together?
Nothing is proved here. The network is asked at two million places; a rule is judged by how often the network says there what the rule says. If not even such rules cover the text, there is nothing worth a proof.
Rules are looked for in text to train and judged in text to validate. Two lists of the same size are compared: rules that are the last n letters, and those together with rules of classes. A rule costs its conditions and one more, for its answer."""
import heapq, json, sys, time
from multiprocessing import get_context
import numpy as np, torch
from attack import HERE, TEACHER, put, text
from short import go
BACK, FEW, SAMPLE, THIN = 10, 30, 2400, 4                                     # THIN: the list is chosen on one place of each four
LOW, UP, DIG = (np.isin(np.arange(96), [ord(c) - 32 for c in s]) for s in ("abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789")); has = lambda s: np.isin(np.arange(96), [95 if c == "\n" else ord(c) - 32 for c in s]); WORD = LOW | UP | DIG | has("_")
CLASSES = [("any", np.ones(96, bool)), ("not word", ~WORD), ("word", WORD), ("blank", has(" \n")), ("mark", ~WORD & ~has(" \n")), ("quote", has("'\"")), ("open", has("([{")), ("close", has(")]}")), ("lower", LOW), ("upper", UP), ("digit", DIG)]
def answers(net, t, L=1024, warm=256):
    """What the network says after each letter; each piece is read from `warm` letters before."""
    out = np.zeros(len(t), np.uint8); starts = np.arange(warm, len(t) - L, L)
    with torch.no_grad():
        for s in np.array_split(starts, len(starts) // 32 + 1): y = go(net, torch.tensor(t[s[:, None] - warm + np.arange(L + warm)].astype(int)))[0][:, warm:].argmax(-1).numpy(); out[s[:, None] + np.arange(L)] = y
    return out, warm, int(starts[-1] + L)
def words(t):
    """Things that a person sees and that are not in the last letters: inside a string, a comment, a bracket. Given by us and not found by a machine."""
    q = b = c = 0; out = np.zeros((3, len(t)), np.uint8); old = -1
    for i, a in enumerate(t.tolist()):
        if a == 95: q = c = 0
        elif c: pass
        elif q: q = 0 if a == q and old != 60 else q
        elif a in (2, 7): q = a
        elif a == 3: c = 1
        elif a in (8, 59, 91): b += 1
        elif a in (9, 61, 93): b = max(0, b - 1)
        old = a; out[:, i] = q > 0, c, b > 0
    return out
def prepare(t, say, a, b):
    """For each place between a and b: the last letters, the words, and the answer."""
    at = np.arange(a, b); return dict(x=np.stack([t[at - k] for k in range(BACK)]), w=words(t)[:, at], y=say[at])
def begin(S): global D; D = S; torch.set_num_threads(1); D["in"] = np.stack([m[D["x"]] for _, m in CLASSES], 1)    # (place back, class, place)
def where(D, rule):
    """rule: [(place back, letter or 96 + class)] and (BACK + word, 0 or 1)."""
    ok = np.ones(len(D["y"]), bool)
    for k, v in rule: ok &= D["w"][k - BACK] == v if k >= BACK else D["x"][k] == v if v < 96 else D["in"][k, v - 96]
    return ok
def grow(job):
    """From one place: its letters are made classes, first those farthest back and first the widest class, while the rule is right in `sure` of the places or more. And its suffixes."""
    i, sure = job; y = D["y"][i]; x = D["x"][:, i]; rule = [(k, int(x[k])) for k in range(BACK)] + [(BACK + j, int(D["w"][j, i])) for j in range(3)]; good = D["y"] == y; masks = [where(D, [r]) for r in rule]
    right = lambda ok: (ok & good).sum() >= sure * ok.sum()
    for k in [*range(BACK + 2, BACK - 1, -1), *range(BACK - 1, -1, -1)]:
        rest = np.ones(len(good), bool)
        for j, m in enumerate(masks):
            if j != k and m is not None: rest &= m
        if k >= BACK:
            if right(rest): masks[k] = rule[k] = None
            continue
        for c, (_, m) in enumerate(CLASSES):
            if m[x[k]]:
                if right(rest & D["in"][k, c] if c else rest): masks[k], rule[k] = (D["in"][k, c], (k, 96 + c)) if c else (None, None); break
    return tuple(r for r in rule if r), int(y)
def score(job):
    rule, y = job; ok = where(D, rule); n = int(ok.sum()); return np.packbits(ok[::THIN]) if n >= FEW else None
def choose(rules, got, D, budget):
    """A list where the LAST rule that was added speaks first, so that a rule can correct a wider one that is there already. Rules are added by how many places more they get right for each number they cost."""
    y = D["y"][::THIN]; n = len(y); base = int(np.bincount(y).argmax()); says = {a: np.packbits(y == a) for a in range(96)}; count = lambda q: int(np.bitwise_count(q).sum()); done = says[base].copy(); cost = lambda j: len(rules[j][0]) + 1
    gain = lambda j: (count(got[j] & says[rules[j][1]]) - count(got[j] & done)) / cost(j); heap = [(-gain(j), j) for j in range(len(rules)) if got[j] is not None]; heapq.heapify(heap); out, spent = [], 1
    while heap:
        g, j = heapq.heappop(heap); now = gain(j)
        if now <= 0: continue
        if heap and now < -heap[0][0]: heapq.heappush(heap, (-now, j)); continue
        if spent + cost(j) > budget: break
        out.append(j); spent += cost(j); done = (done & ~got[j]) | (got[j] & says[rules[j][1]])
    return out, base, spent
def judge(rules, base, D):
    y, left, right, said = D["y"], np.ones(len(D["y"]), bool), 0, 0; uses = []
    for rule, a in rules[::-1]: ok = where(D, rule) & left; right += int((y[ok] == a).sum()); said += int(ok.sum()); uses.append(int(ok.sum())); left &= ~ok
    return dict(same=(right + int((y[left] == base).sum())) / len(y), covered=said / len(y), right_where_it_speaks=right / max(said, 1), used_10=float(np.mean(np.array(uses) >= 10)) if uses else 0.)
def tell(rule, y):
    c = lambda i: "\\n" if i == 95 else chr(i + 32); far = max([k for k, _ in rule if k < BACK], default=-1); d = dict(rule); return " ".join("·" if k not in d else repr(c(d[k])) if d[k] < 96 else f"<{CLASSES[d[k] - 96][0]}>" for k in range(far, -1, -1)) + "".join(f" [{'' if v else 'not '}in a {('string', 'comment', 'bracket')[k - BACK]}]" for k, v in rule if k >= BACK) + " -> " + repr(c(y))
def main(places=1000000, threads=8):
    torch.set_num_threads(threads); t0 = time.time(); net = put([(W.numpy(), b.numpy()) for W, b in torch.load(TEACHER)]); tr, va, _ = text.data(); tr = tr[5000000:5000000 + int(places) + 3000]; va = va[:300000]; sets = []
    for t in (tr, va): say, a, b = answers(net, t); sets.append(prepare(t, say, a, b))
    print("asked", len(sets[0]["y"]), len(sets[1]["y"]), f"{time.time() - t0:.0f}s", flush=True); g = np.random.default_rng(77); at = g.integers(0, len(sets[0]["y"]), SAMPLE); x, y = sets[0]["x"], sets[0]["y"]
    letters = list({(tuple((k, int(x[k, i])) for k in range(n)), int(y[i])) for i in g.integers(0, x.shape[1], 20000) for n in range(1, BACK + 1)}); jobs = [(int(i), s) for i in at for s in (1., .95, .8, .6)]; r = dict(asked=len(y), sample=SAMPLE)
    with get_context("spawn").Pool(threads, begin, (sets[0],)) as pool:
        wide = list(set(pool.map(grow, jobs, chunksize=8))); print("rules of classes", len(wide), f"{time.time() - t0:.0f}s", flush=True)
        wide = [q for q in wide if q not in set(letters)]; got = pool.map(score, letters + wide, chunksize=64); print("scored", f"{time.time() - t0:.0f}s", flush=True)
    begin(sets[1]); n = len(letters); r["candidates"] = [sum(q is not None for q in got[:n]), sum(q is not None for q in got[n:])]
    for budget in (1500, 6496, 20000, 60000):
        for name, R, G in (("letters", letters, got[:n]), ("classes", letters + wide, got)):
            j, base, spent = choose(R, G, sets[0], budget); L = [R[i] for i in j]; q = judge(L, base, sets[1]); r[f"{name} {budget}"] = q | dict(rules=len(L), numbers=spent, with_a_class=sum(any(v >= 96 or k >= BACK for k, v in a) for a, _ in L), first=[tell(*a) for a in L[:40]]); print(name, budget, {k: v for k, v in r[f"{name} {budget}"].items() if k != "first"}, f"{time.time() - t0:.0f}s", flush=True)
    (HERE / "results").mkdir(exist_ok=True); (HERE / "results/classes.json").write_text(json.dumps(r, indent=1)); print("\n".join(r["classes 6496"]["first"]))
if __name__ == "__main__": main(*map(int, sys.argv[1:]))
