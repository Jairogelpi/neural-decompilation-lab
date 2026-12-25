"""Real sequences that separate a network from the program read from it (SHARP.md, section 11). One found above EPS is a refutation: no proof can exist.
Only for the laws whose state is linear, where the inputs that go furthest in each direction are known. Usage: python research/INV-03/extreme_runs.py"""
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
