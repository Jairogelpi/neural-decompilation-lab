"""INV-03 (theory/COMMON.md, section 15): from almost every stream to every stream. Two measures, on programs that ask.py has found.
attack: from the worst streams of a sample, it changes a few inputs at a time and keeps what takes the program further from the network. What it finds is a true stream, so a bound for every stream cannot be lower.
margin: the η of `every_stream` (theory/Theory/Sampled.lean) with the sensitivities seen, not proved: how much the distance moves when the input of i steps ago is any other, and when it moves a little.
Usage: python every.py '{"nets": "search_eval", "first": 0, "last": 1}'    (cloud only)"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import ask

LONG = 40                                                                # inputs of the streams here: the last one is where the distance is measured


def attack(far, n, rounds=1500, many=512, seed=0):
    rng = np.random.default_rng(seed)
    x, w = ask.streams(rng, 60000, LONG, n)
    d = far(x, w)
    top = np.argsort(d)[-many:]
    x, w, d, first = x[top], w[top], d[top], float(d.max())
    for i in range(rounds):
        y, v = x.copy(), w.copy()
        some = rng.random(x.shape) < rng.choice([1, 2, 4], (many, 1)) / LONG * np.linspace(.3, 2, LONG)     # the last inputs matter more
        new = np.where(rng.random(x.shape) < .5, x + rng.normal(size=x.shape) * .5 * .99 ** (i / 5), np.where(rng.random(x.shape) < .5, rng.choice([-1., 1.], x.shape), rng.uniform(-1, 1, x.shape)))
        y[some] = new[some].clip(-1, 1)
        if n > 1:
            some = some & (rng.random(x.shape) < .4)
            v[some] = rng.integers(0, n, x.shape)[some]
        e = far(y, v)
        up = e > d
        x[up], w[up], d[up] = y[up], v[up], e[up]
        if i % 300 == 299:                                               # the best ones take the place of the worst ones
            o = np.argsort(d)
            x[o[:many // 2]], w[o[:many // 2]], d[o[:many // 2]] = x[o[many // 2:]], w[o[many // 2:]], d[o[many // 2:]]
    return first, float(d.max())


def margin(far, n, streams=207223, doubt=1e-9, runs=20000, seed=1):
    """The least η with enough neighbours for that many streams: the last k inputs near, each one in its own measure, and the others any."""
    rng = np.random.default_rng(seed)
    x, w = ask.streams(rng, runs, LONG, n)
    d, any_, slope = far(x, w), [], []
    for i in range(LONG):
        y, v = x.copy(), w.copy()
        y[:, -1 - i], v[:, -1 - i] = np.where(rng.random(runs) < .3, rng.choice([-1., 1.], runs), rng.uniform(-1, 1, runs)), rng.integers(0, n, runs)
        any_.append(float(abs(far(y, v) - d).max()))
        z = x.copy()
        z[:, -1 - i] = np.where(x[:, -1 - i] > 0, x[:, -1 - i] - .05, x[:, -1 - i] + .05)
        slope.append(float(abs(far(z, w) - d).max()) / .05)
    q = -np.log(doubt) / streams * 4                                     # one stream in four has all its inputs independent and uniform
    # a near input: |x - y| <= r has at least r / 1.2 of them; a word, .7 / n / 3 (the habit in which words come often)
    best = np.inf, None
    word = (.7 / n) if n > 1 else 1.
    for k in range(LONG):
        rest = sum(any_[k:])
        room = q / word ** k
        if room > 1:
            break
        price = lambda r: sum(min(s * a, o) for s, a, o in zip(slope[:k], r, any_[:k]))
        r = np.ones(k) * room ** (1 / max(k, 1)) * 1.2                   # the best split gives each input the same price: r_i = c / slope_i
        for c in np.geomspace(1e-3, 10, 200) if k else [0]:
            r = np.minimum(c / (np.array(slope[:k]) + 1e-9), 1.2)
            if np.prod(r / 1.2) >= room and price(r) + rest < best[0]:
                best = price(r) + rest, k
    return best, np.round(any_[:8], 4).tolist(), np.round(slope[:8], 4).tolist()


if __name__ == "__main__":
    job, where = json.loads(sys.argv[1]), Path(__file__).parent / "results"
    torch.set_num_threads(1)
    for r in json.loads((where / f"{job['nets']}.json").read_text(encoding="utf8"))[job.get("first", 0):job.get("last")]:
        answers, n, t0 = ask.asked(r), ask.words_of(r["rule"]), time.time()
        p, _ = ask.extract(answers, n)
        far = lambda x, w: abs(answers(x, w)[:, -1] - ask.run(p, x, w)[:, -1])
        said, _ = ask.sampled(answers, p, n, 1)
        first, worst = attack(far, n)
        eta, any_, slope = margin(far, n)
        print(json.dumps(dict(kind=r["kind"], seed=r["seed"], modes=len(r["rule"]["go"][0]) if n > 1 else 1, sampled=round(said["worst"], 4), attacked=round(worst, 4), margin=eta, any=any_, slope=slope, terms=ask.size(p), seconds=round(time.time() - t0))), flush=True)
