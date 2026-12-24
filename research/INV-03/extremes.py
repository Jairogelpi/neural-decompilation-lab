"""INV-03 (EXTREMES.md): are more networks proved if the training also has extreme inputs? Pairs of networks and the chain of whole_eval.py, not changed. Here there are only the training and the count.
Usage: modal run research/INV-02/modal_exploratory.py --what extremes_train, then extremes"""
import time
from math import comb

import numpy as np

import hidden as H
import trained as T
import whole_eval as V

LAWS = ("variance 0.6", "running product", "twice smoothed", "damped swing")
ATTEMPTS = ((2, 0), (2, 1))                                           # two steps, with two different boxes
WIDE, FAR, SIZE = 1000, .06, (2, 64)                                  # the wide network of the pair `s` has the seed s + WIDE
TRAIN = [(t, s + w) for t in LAWS for s in range(200, 215) for w in (0, WIDE)]


def wide(task, runs, length, rng):
    """A third ordinary, a third with each number moved to -1 or 1 half of the times, a third all at -1 or 1 with changes of sign."""
    x = rng.uniform(-1, 1, (runs, length))
    x[1::3] = np.where(rng.random(x[1::3].shape) < .5, np.sign(x[1::3]), x[1::3])
    turn = np.where(rng.random(x[2::3].shape) < .3, -1, 1)
    x[2::3] = np.sign(x[2::3][:, :1]) * np.cumprod(turn, 1)
    return x, H.truth(task, x)[0], np.ones(runs)


def train(job):
    """As hidden.train, with the same first weights to choose from in the two networks of a pair. The error is measured with ordinary inputs in both."""
    task, seed = job
    t0, key, (steps, batch, rate, starts) = time.perf_counter(), [list(H.TASKS).index(task), seed % WIDE], H.RECIPE
    first, rng = np.random.default_rng(key + [950]), np.random.default_rng(key + [951])
    draw = wide if seed >= WIDE else H.draw

    def worst(p, last):
        x, y, one = H.draw(task, 10000, T.LENGTH, np.random.default_rng(key + [last]))
        return float(abs(T.forward(p, one, x)[0] - y).max())
    some = [T.learn(T.start(*SIZE, first), task, 2000, batch, rate, rng, draw=draw)[0] for _ in range(starts)]
    test = draw(task, 10000, T.LENGTH, rng)
    p, curve = T.learn(min(some, key=lambda q: T.slopes(q, *test)[0]), task, steps, batch, rate, rng, lambda q: worst(q, 952), draw)
    error = worst(p, 953)
    return dict(task=task, seed=seed, error=error, good=error <= H.GOOD, curve=curve, seconds=time.perf_counter() - t0, net={k: v.tolist() for k, v in p.items()})


def count(good, programs, proofs, wrongs, audits, pairs=None):
    """The verdict of EXTREMES.md, section 4. A network that is not good is not proved, and counts as far from its law."""
    pairs = pairs or [(t, s) for t, s in TRAIN if s < WIDE]
    proved = {(r["task"], r["seed"]) for r in proofs if r["proved"] and r["case"] == "right"}
    far = {(r["task"], r["seed"]): r["law_far"]["method"][2] for r in programs}
    won = [(t, s) for t, s in pairs if (t, s + WIDE) in proved and (t, s) not in proved]
    lost = [(t, s) for t, s in pairs if (t, s) in proved and (t, s + WIDE) not in proved]
    share = [sum(far.get((t, s + w), 9) > FAR for t, s in pairs) / len(pairs) for w in (0, WIDE)]
    n, laws = len(won) + len(lost), {t: (sum(q[0] == t for q in won), sum(q[0] == t for q in lost)) for t in LAWS}
    p = sum(comb(n, i) for i in range(len(won), n + 1)) / 2 ** n
    false = V.verdict(good, programs, proofs, wrongs, audits)["false_proofs"]
    if false:
        word = "false proof"
    elif share[1] > share[0] / 2:
        word = "not tested"
    elif n and len(won) - len(lost) >= 9 and p < .05 and sum(a > b for a, b in laws.values()) >= 3:
        word = "supported"
    elif len(won) - len(lost) <= 3:
        word = "refuted"
    else:
        word = "not decided"
    return dict(verdict=word, false_proofs=false, proved=[sum((t, s + w) in proved for t, s in pairs) for w in (0, WIDE)], pairs=len(pairs), gains=len(won), losses=len(lost), p=p, by_law=laws, share_far=share)
