"""Real sequences that separate a network from the program read from it (SHARP.md, section 11). One found above EPS is a refutation: no proof can exist.
`separate`: only for the laws whose state is linear, where the inputs that go furthest in each direction are known. Usage: python research/INV-03/extreme_runs.py
`search`: for any law, without knowing anything of it (section 12)."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

for d in ("INV-02", "INV-01.07", "INV-00", "INV-03"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / d))
import sharp as S  # noqa: E402

H, V = S.H, S.V
LINEAR = ("damped swing", "twice smoothed")


def separate(p, law, rng, length=60, rounds=80):
    """The largest difference found in the output, and its inputs."""
    net, step = H.system(p), lambda z, x: (H.features(z, x) @ law)[:, :-1]
    zero, turn = np.zeros((1, 2)), np.linspace(0, 2 * np.pi, 720, endpoint=False)
    ways, x = np.column_stack([np.cos(turn), np.sin(turn)]), np.zeros((720, length))
    push = (step(zero, np.ones(1)) - step(zero, -np.ones(1)))[0] / 2
    A = np.array([(step(e, np.zeros(1)) - step(-e, np.zeros(1)))[0] / 2 for e in np.eye(2)[:, None]])
    for j in range(length):
        x[:, length - 1 - j] = np.sign(ways @ push)
        push = push @ A

    def gap(x):
        return abs(H.play(net, H.begin(net, len(x)), x)[1] - H.run_alone(law, x)[1]).max(1)
    g = gap(x)
    first, keep, top = float(g.max()), x[np.argsort(-g)[:40]], np.sort(g)[::-1][:40]
    for _ in range(rounds):                                           # climb: change some inputs of the worst ones
        new = np.repeat(keep, 8, 0)
        c = rng.random(new.shape) < .04
        new[c] = np.where(rng.random(c.sum()) < .7, -new[c], rng.uniform(-1, 1, c.sum()))
        a, b = np.concatenate([keep, new]), np.concatenate([top, gap(new)])
        i = np.argsort(-b)[:40]
        keep, top = a[i], b[i]
    return first, float(top[0]), keep[0].tolist()


def starts(runs, length, rng):
    """Sequences of many kinds: at random, at the limits with changes of sign, constant, and waves of any period."""
    n = runs // 4
    turn, t = np.where(rng.random((n, length)) < rng.uniform(.02, .9, (n, 1)), -1., 1.), np.arange(length)
    wave = np.sin(2 * np.pi * (t / rng.uniform(2, 30, (n, 1)) + rng.random((n, 1)))) + rng.uniform(-1, 1, (n, 1))
    return np.concatenate([H.inputs(n, length, rng), np.cumprod(turn, 1), np.sign(wave), np.clip(wave * rng.uniform(.5, 3, (n, 1)), -1, 1)])


def search(p, law, rng, length=60, times=6, rounds=250, few=30):
    """The largest difference found in the output, and its inputs. Each time: the worst of 4,000 sequences, and climb from them."""
    net, best = H.system(p), (0., None)

    def gap(x):
        with np.errstate(all="ignore"):
            g = abs(H.play(net, H.begin(net, len(x)), x)[1] - H.run_alone(law, x)[1])
        return np.nan_to_num(g, nan=1e9, posinf=1e9)

    def value(x):
        return gap(x).max(1)
    for _ in range(times):
        x = starts(4000, length, rng)
        g = value(x)
        i = np.argsort(-g)[:few]
        keep, top = x[i], g[i]
        for s in range(rounds):
            new = np.repeat(keep, 8, 0)
            c = rng.random(new.shape) < rng.choice([.02, .05, .15], (len(new), 1))
            new[c] = np.where(rng.random(c.sum()) < .6, -new[c], np.where(rng.random(c.sum()) < .5, np.sign(new[c]), rng.uniform(-1, 1, c.sum())))
            new[::8] = np.roll(new[::8], rng.integers(1, 6), 1)       # some, moved in time
            g = value(new).reshape(few, 8)
            j = g.argmax(1)                                           # each one climbs alone, so that they stay different
            up = g[np.arange(few), j] > top
            keep[up], top[up] = new.reshape(few, 8, length)[up, j[up]], g[up, j[up]]
            if s % 50 == 49:                                          # the worst half starts again from the best
                i = np.argsort(-top)
                keep, top = keep[np.r_[i[:few // 2], i[:few - few // 2]]], top[np.r_[i[:few // 2], i[:few - few // 2]]]
        if top.max() > best[0]:
            best = float(top.max()), keep[top.argmax()].tolist()
    return best


def look(job):
    held, row, start, r = job
    p, rng = V.net(row), V.key(row, 957)
    law = np.array(r["reading"]) if "reading" in r else S.program(row, start)[0]     # the first run saved only its log: the program is read again, and it is the same
    most, x = search(p, law, rng)
    out = dict(held=held, task=row["task"], seed=row["seed"], error=row["error"], proved=bool(r["proved"]), why=r["why"], words=H.words(law), law=law.tolist(), same=r.get("words", H.words(law)) == H.words(law),
               largest=most, refuted=most > S.U.EPS + 1e-6, inputs=x)
    print(f"{'held' if held else 'dev '} {out['task']:15s} {out['seed']:5d} proved {out['proved']!s:5s} largest {most:.4f} {'REFUTED' if out['refuted'] else ''} | {out['why']} | same program {out['same']}", flush=True)
    return out


def all_jobs():
    import ast
    logged = {}
    for l in (S.RESULTS / "sharp_dev_log.txt").read_text(encoding="utf8").splitlines():
        m = S.LOG.match(l)
        if m and m[3] == "both":
            logged[m[1].strip(), int(m[2])] = dict(proved="proved True" in l, why=l.split("|")[1].strip(), words=ast.literal_eval(l[l.index("{"):]))
    out = []
    for held, what in ((False, "sharp_dev"), (True, "sharp_held")):
        of = (logged if not held else {}) | {(r["task"], r["seed"]): r for r in S.saved(what) if r["way"] == "both"}
        out += [(held, *s[:2], of[s[0]["task"], s[0]["seed"]]) for s in S.starts(S.nets(held))]
    return out


def run(job):
    held, row, r = job
    first, most, x = separate(V.net(row), np.array(r["reading"]), V.key(row, 956))
    return dict(held=held, task=row["task"], seed=row["seed"], proved=bool(r["proved"]), why=r["why"], first=first, largest=most, refuted=most > S.U.EPS, inputs=x)


def jobs():
    """All the held networks of the two laws, and those of development whose program was saved."""
    free = [r for r in json.loads((S.RESULTS / "sharp_free.json").read_text(encoding="utf8"))["rows"] if r["way"] == "free"]
    out = []
    for held, rows in ((False, free + [r for r in S.saved("sharp_dev") if r["way"] == "both"]), (True, [r for r in S.saved("sharp_held") if r["way"] == "both"])):
        of = {(r["task"], r["seed"]): r for r in rows}
        out += [(held, n, of[n["task"], n["seed"]]) for n in S.nets(held) if n["task"] in LINEAR and (n["task"], n["seed"]) in of]
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(run, jobs()))
    (S.RESULTS / "extreme_runs.json").write_text(json.dumps(rows, indent=1), encoding="utf8", newline="\n")
    for r in rows:
        print("held" if r["held"] else "dev ", f"{r['task']:15s} {r['seed']:5d} proved {r['proved']!s:5s} largest {r['largest']:.4f} {'REFUTED' if r['refuted'] else ''} | {r['why']}")
