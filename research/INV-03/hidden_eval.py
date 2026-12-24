"""INV-03 (HIDDEN_EVAL.md): evaluation of the frozen method of hidden.py on laws that were not used to build it. Here there are only the laws, the rival and the count.
Usage: modal run research/INV-02/modal_exploratory.py --what hidden_exact, then hidden_eval_train, then hidden_eval"""
import json
from pathlib import Path

import numpy as np

import hidden as H

INSIDE = {"slow variance": (2, lambda z, x: (.7 * z[0] + .3 * x, .7 * z[1] + .3 * x * x), lambda old, z, x: z[1] - z[0] ** 2),
          "two back": (2, lambda z, x: (x, z[0]), lambda old, z, x: x * old[1]),
          "gate": (1, lambda z, x: (.4 * z[0] + .4 * x + .2 * x * z[0],), lambda old, z, x: x * old[0]),
          "curved": (1, lambda z, x: (x / 2 - z[0] ** 2 / 2,), lambda old, z, x: x * old[0]),
          "three in a row": (2, lambda z, x: (x, x * z[0]), lambda old, z, x: x * old[1]),
          "centred lag": (3, lambda z, x: ((z[0] + x) / 2, (z[1] + x * z[2]) / 2, x), lambda old, z, x: z[1] - z[0] ** 2)}
OUTSIDE = {"fold": (1, lambda z, x: (x,), lambda old, z, x: abs(x + old[0])),
           "fading maximum": (1, lambda z, x: (np.maximum(x, z[0] / 2),), lambda old, z, x: 2 * z[0]),
           "four back": (4, lambda z, x: (x, z[0], z[1], z[2]), lambda old, z, x: x * old[3])}
H.TASKS.update(INSIDE | OUTSIDE)
TRAIN = [(t, seed) for t in [*INSIDE, *OUTSIDE] for seed in range(5)]
RESULTS = Path(__file__).parent / "results"
train = H.train


def exact(task):
    """The method on the law itself: the memory is its variables, the output and a number never used, rotated."""
    size, step, out = H.TASKS[task]
    rng = np.random.default_rng([list(H.TASKS).index(task), 985])
    turn = np.linalg.qr(rng.normal(size=(size + 2, size + 2)))[0]

    def move(h, x):
        z = (h @ turn.T).T
        new = step(tuple(z[:size]), x)
        return np.column_stack([*new, out(tuple(z[:size]), new, x), .9 * z[-1] + x ** 3]) @ turn
    got, _ = H.discover((np.zeros(size + 2), move, lambda h: (h @ turn.T)[:, size]), rng)
    return dict(task=task, right=size if task in INSIDE else None) | got


def jobs():
    rows = json.loads((RESULTS / "hidden_eval_train.json").read_text(encoding="utf8"))
    average = [r["net"] for r in json.loads((RESULTS / "hidden_train.json").read_text(encoding="utf8")) if r["task"] == "average"]
    return [(r, extra, way) for r in rows for extra, way in ((None, "answers"), (average[r["seed"] % 2], "answers"), (None, "memory"))]


def run(job):
    row, extra, way = job
    if way == "answers":
        return H.run((row, extra)) | dict(way=way)
    keep = H.answers
    H.answers = lambda net, h, futures: h                             # the rival: the same search with the memory in place of the answers
    try:
        out = H.run((row, None)) | dict(way=way)
    finally:
        H.answers = keep
    return {k: v for k, v in out.items() if k not in ("local", "swap")}


def why(row):
    """After seeing the verdict: how far is each network from its TRUE law, with the inputs of the method (many at the limits) and with those of training?"""
    net, out = H.system(row["net"]), dict(task=row["task"], seed=row["seed"])
    rng = np.random.default_rng([list(H.TASKS).index(row["task"]), row["seed"], 986])
    for name, x in (("method", H.inputs(2000, 1000, rng)), ("training", rng.uniform(-1, 1, (2000, 1000)))):
        gap = abs(H.truth(row["task"], x)[0][1:] - H.play(net, H.begin(net, 2000), x)[1].T).max(1)
        out[name] = [float(gap[:n].max()) for n in (10, 50, 1000)]
    return out


def found(r):
    return r["found"] == r["right"] and min(r["r2"]) >= .99 and r["far_1000"] <= H.FOLLOW


def verdict(rows):
    good = [r for r in rows if r["good"]]
    main = [r for r in good if r["way"] == "answers" and not r["unused_memory"]]
    hits = {t: [found(r) for r in main if r["task"] == t] for t in INSIDE}
    seen = {t: h for t, h in hits.items() if len(h) >= 3}
    most = sum(sum(h) > len(h) / 2 for h in seen.values())
    share = sum(map(sum, hits.values())) / max(1, sum(map(len, hits.values())))
    false = sum(r["found"] is not None for r in main if r["task"] in OUTSIDE)
    other = {(r["task"], r["seed"]): r["found"] for r in good if r["unused_memory"]}
    same = float(np.mean([other[r["task"], r["seed"]] == r["found"] for r in main])) if main else 0.
    if most < 3 or false > 3:
        word = "refuted"
    elif len(seen) >= 5 and share >= .8 and most >= 5 and false <= 1 and same >= .8:
        word = "works in its language"
    else:
        word = "partial"
    return dict(verdict=word, laws_evaluated=len(seen), laws_found=most, share=share, programs_outside=false, same_with_unused_memory=same)


def table(rows):
    H_rows = [r | dict(local=r.get("local", []), swap=r.get("swap", [9, 9])) for r in rows]
    for way in ("answers", "memory"):
        print("==", way)
        H.table([r for r in H_rows if r["way"] == way])
    print("\nlaw | good networks | found | right number | with unused memory | rival: memory | local count right")
    for t in [*INSIDE, *OUTSIDE]:
        pick = lambda way, unused: [r for r in rows if r["task"] == t and r["good"] and r["way"] == way and r["unused_memory"] == unused]
        ok = found if t in INSIDE else lambda r: r["found"] is None
        a, b, c = pick("answers", False), pick("answers", True), pick("memory", False)
        print(f"{t:15s} | {len(a)} | {sum(map(ok, a))} | {sum(r['found'] == (r['right'] if t in INSIDE else None) for r in a)} | {sum(map(ok, b))} | {sum(map(ok, c))} | {sum(sum(q >= .1 for q in r['local']) == r['right'] for r in a)}")
    print(verdict(rows))
