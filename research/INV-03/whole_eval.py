"""INV-03 (WHOLE_EVAL.md): evaluation of the frozen chain of hidden.py and whole.py on new laws and new networks. Here there are only the laws, the wrong programs, the count, and the same proof shared among several cores.
Usage: modal run research/INV-02/modal_exploratory.py --what whole_exact, then whole_eval_train, then whole_eval"""
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

import hidden as H
import hidden_eval as E
import whole as U

INSIDE = {"variance 0.6": (2, lambda z, x: (.6 * z[0] + .4 * x, .6 * z[1] + .4 * x * x), lambda old, z, x: z[1] - z[0] ** 2),
          "jumps": (2, lambda z, x: (x, .5 * z[1] + .125 * (x - z[0]) ** 2), lambda old, z, x: z[1]),
          "running product": (2, lambda z, x: (.5 * z[0] + .5 * x, .5 * z[1] + .5 * x * z[0]), lambda old, z, x: z[1]),
          "modulated": (2, lambda z, x: (.5 * z[0] + .5 * x, .5 * z[1] + .3 * x + .2 * z[0] * z[1]), lambda old, z, x: z[1]),
          "twice smoothed": (2, lambda z, x: (.5 * z[0] + .5 * x, .5 * z[1] + .5 * z[0]), lambda old, z, x: z[1]),
          "damped swing": (2, lambda z, x: (.6 * z[0] - .5 * z[1] + .4 * x, .5 * z[0] + .6 * z[1]), lambda old, z, x: z[0])}
OUTSIDE = ("fold", "fading maximum")                                  # already in hidden_eval.py
H.TASKS.update(INSIDE)
TRAIN = [(t, seed) for t in [*INSIDE, *OUTSIDE] for seed in range(100, 105)]
WRONG = ("first forgets", "second forgets", "missing term", "random coefficient")
CORES, LIMIT, LIMIT_WRONG, STEPS = 16, 360., 120., (1, 2)
train, SOLVE, HELD = U.train, U.Question.solve, None


def part(rows):
    q, lo, hi, end = HELD
    return SOLVE(q, lo[rows], hi[rows], end - time.time()) | dict(size=float((hi - lo)[rows].prod(1).sum()))


def solve(self, lo, hi, seconds):
    """The search of whole.py, with the cells shared among the cores. It is a proof only if every part is."""
    global HELD
    if len(lo) < 100:
        return SOLVE(self, lo, hi, seconds)
    HELD, out = (self, lo, hi, time.time() + seconds), []
    parts = np.array_split(np.random.default_rng(0).permutation(len(lo)), min(len(lo), 8 * CORES))
    with multiprocessing.get_context("fork").Pool(CORES) as pool:
        for a in pool.imap_unordered(part, parts):
            out.append(a)
            if a["status"] == "counterexample":
                break
    regions = sum(a["regions"] for a in out)
    if out[-1]["status"] == "counterexample":
        return out[-1] | dict(regions=regions)
    if len(out) == len(parts) and all(a["status"] == "certified" for a in out):
        return dict(status="certified", bound=1., regions=regions)
    return dict(status="undetermined", bound=max(a["bound"] for a in out), regions=regions, open=sum(a.get("open", 0) for a in out),
                done=sum(a["size"] * a.get("done", 1.) for a in out) / sum(a["size"] for a in out))


U.Question.solve = solve


def net(row):
    return {a: np.array(b) for a, b in row["net"].items()}


def key(row, last):
    return np.random.default_rng([list(H.TASKS).index(row["task"]), row["seed"], last])


def true_law(task):
    """The law as a table of coefficients, the form that the verifier reads. The laws are exact in this language."""
    size, step, out = H.TASKS[task]
    v = np.random.default_rng(0).uniform(-1, 1, (200, size + 1))
    z, x = tuple(v[:, :size].T), v[:, size]
    new = step(z, x)
    return np.linalg.lstsq(H.features(v[:, :size], x), np.column_stack([*new, out(z, new, x)]), rcond=None)[0].round(12)


def exact(task):
    got = E.exact(task)
    law = np.array(got["tried"][-1]["law"]) if got["found"] else None
    cells = U.area(law) if got["found"] == 2 else None
    return got | dict(right=2 if task in INSIDE else None, cells=len(cells[0]) if cells else None)


def distance(p, law, rng):
    """Largest difference between network and program in real runs of 1,000 steps: 1,000 of the method, and 500 with the input that separates most at each step."""
    s, x = H.system(p), H.inputs(1000, 1000, rng)
    with np.errstate(all="ignore"):
        far = float(abs(H.run_alone(law, x)[1] - H.play(s, H.begin(s, 1000), x)[1]).max())
        h, z, d = H.begin(s, 500), np.zeros((500, law.shape[1] - 1)), law.shape[1] - 1
        for t in range(1000):
            choices = [*np.linspace(-1, 1, 9), rng.uniform(-1, 1)]
            all_ = [(s[1](h, np.full(500, c)), H.features(z, np.full(500, c)) @ law) for c in choices]
            gaps = np.array([abs(s[2](a) - b[:, d]) for a, b in all_])
            best = np.where(rng.random(500) < .7, gaps.argmax(0), rng.integers(0, len(choices), 500))
            far = max(far, float(gaps.max()))
            if not np.isfinite(far):
                return 1e9
            h, z = (np.array([all_[i][w][j] for j, i in enumerate(best)]) for w in (0, 1))
            z = z[:, :d]
    return far if np.isfinite(far) else 1e9


def discover(row):
    """Step 1: the program of each network, only once."""
    t0, p, rng = time.perf_counter(), net(row), key(row, 960)
    got = H.discover(H.system(p), rng)[0]
    out = dict(task=row["task"], seed=row["seed"], found=got["found"], tried=got["tried"])
    if got["found"]:
        law, x = np.array(got["tried"][-1]["law"]), H.inputs(4000, 12, rng)
        out |= dict(law=law.tolist(), words=H.words(law), distance=distance(p, law, rng))
        if row["task"] in INSIDE:
            q, z = U.table_of(H.run_alone(law, x)[0], U.monomials(got["found"], 2)), H.truth(row["task"], x)[1]
            left = z - q @ np.linalg.lstsq(q, z, rcond=None)[0]
            out["r2"] = (1 - left.var(0) / z.var(0)).tolist()
    if row["task"] in INSIDE:
        out["law_far"] = {k: v for k, v in E.why(row).items() if k in ("method", "training")}
    out["seconds"] = time.perf_counter() - t0
    print(f"{out['task']:15s} {out['seed']} variables {out['found']} distance {out.get('distance', 9):.3f} true law at {out.get('law_far')} | {out.get('words')}", flush=True)
    return out


def real(p, r):
    """The conditions of the proof at the point of a counterexample, calculated without bounds."""
    s, law, E_, M, size, v = H.system(p), *(np.array(r[a]) for a in ("law", "E", "M", "box", "at"))
    d, terms = law.shape[1] - 1, U.monomials(law.shape[1] - 1, r["degree"])
    z = v[None, :d]
    h = U.table_of(z, terms) @ E_ + (v[None, d + r["k"]:] * size) @ np.linalg.inv(M)
    for t in range(r["k"]):
        new = H.features(z, v[None, d + t]) @ law
        z, h = new[:, :d], s[1](h, v[None, d + t])
    return float(max((abs((h - U.table_of(z, terms) @ E_) @ M) / size).max(), abs(s[2](h) - new[:, d]).max() / U.EPS))


def prove(job):
    """Step 2: one attempt of proof. `case`: right, true law, or one of WRONG. `k`: the steps, or (steps, box): another number of box is another search of it."""
    row, law, case, k = job
    k, box = k if isinstance(k, (tuple, list)) else (k, 0)
    t0, right = time.perf_counter(), case in ("right", "true law")
    out = dict(task=row["task"], seed=row["seed"], case=case, degree=2, k=k, law=law, attempt=box)
    try:
        out |= U.certify(net(row), np.array(law), 2, k, key(row, 961 + 100 * box), LIMIT if right else LIMIT_WRONG, right)
        if out["why"] == "induction: counterexample":
            out["real"] = real(net(row), out)                         # it must be over 1: the box does not hold (not that the program is false)
    except Exception as error:                                        # it counts as not proved, and it is shown
        out |= dict(proved=False, why=f"error: {error!r}")
    out["seconds"] = time.perf_counter() - t0
    print(f"{out['task']:15s} {out['seed']} {case:18s} k {k} proved {out['proved']} {out['seconds']:.0f} s | {out['why']} | at points {out.get('at_points', 9):.2f} regions {out.get('regions', 0)} done {out.get('done')} real value at the counterexample {out.get('real')}", flush=True)
    return out


def changed(law, case, rng):
    law, d = np.array(law), len(law[0]) - 1
    terms = H.powers(d)
    if case == "missing term":
        return U.changed(law, case)
    if case == "random coefficient":
        i, j = rng.choice(np.argwhere(law != 0))
        law[i, j] += .3 * rng.choice([-1, 1])
    else:
        i = ("first forgets", "second forgets").index(case)
        law[terms.index((i,)), i] *= .6
    return law


def wrong(job):
    """Step 3: a wrong program, only if a real run separates it from the network."""
    row, law, case = job
    rng = key(row, 962 + WRONG.index(case))
    law = changed(law, case, rng)
    far = distance(net(row), law, rng)
    if far <= U.EPS:
        return dict(task=row["task"], seed=row["seed"], case=case, wrong=False, distance=far, law=law.tolist())
    return prove((row, law.tolist(), case, 2)) | dict(wrong=True, distance=far)


def audit(job):
    return U.audit(job) | dict(task=job[0]["task"])


def verdict(good, programs, proofs, wrongs, audits):
    """`good`: the (law, seed) that entered."""
    proved = {(r["task"], r["seed"]) for r in proofs if r["proved"] and r["case"] == "right"}
    hits = {t: [q in proved for q in good if q[0] == t] for t in INSIDE}
    seen = {t: h for t, h in hits.items() if len(h) >= 3}
    most = sum(sum(h) > len(h) / 2 for h in seen.values())
    share = sum(map(sum, hits.values())) / max(1, sum(map(len, hits.values())))
    outside = sum(r["found"] is not None for r in programs if r["task"] in OUTSIDE)
    false = sum(r["wrong"] and r["proved"] for r in wrongs if r["wrong"]) + sum(max(r["conditions"]) > 1 + 1e-6 or r["left_the_cells"] > 0 or r["runs_error"] > U.EPS for r in audits)
    if false or most < 3 or outside > 3:
        word = "refuted"
    elif len(seen) >= 5 and share >= .8 and most >= 5 and outside <= 1:
        word = "works in its scope"
    else:
        word = "partial"
    return dict(verdict=word, false_proofs=false, laws_evaluated=len(seen), laws_proved=most, share=share, programs_outside=outside, by_law={t: f"{sum(h)} of {len(h)}" for t, h in hits.items()})


def evaluate(small, big, save, nets=None, cases=WRONG, count=verdict, attempts=STEPS):
    """All the steps. `small` and `big` run jobs on Modal, with one core or with CORES; each step is saved as soon as it ends."""
    nets = nets or [r for r in json.loads((Path(__file__).parent / "results" / "whole_eval_train.json").read_text(encoding="utf8")) if r["good"]]
    of = {(r["task"], r["seed"]): r for r in nets}
    programs = small([("whole_eval", "discover", r) for r in nets])
    save("whole_eval_programs", programs)
    ready = [r for r in programs if r["found"] == 2]
    inside = [r for r in ready if r["task"] in INSIDE]
    proofs = big([("whole_eval", "prove", (of[r["task"], r["seed"]], r["law"], "right", k)) for r in ready for k in attempts])
    save("whole_eval_proofs", proofs)
    done = {(r["task"], r["seed"]) for r in proofs if r["proved"]}
    rest = [("whole_eval", "wrong", (of[r["task"], r["seed"]], r["law"], c)) for r in inside for c in cases]
    rest += [("whole_eval", "prove", (r, true_law(r["task"]).tolist(), "true law", k)) for q, r in of.items() if q[0] in INSIDE and q not in done for k in attempts]
    more = big(rest)
    wrongs, true = [r for r in more if "wrong" in r], [r for r in more if "wrong" not in r]
    audits = small([("whole_eval", "audit", (of[r["task"], r["seed"]], r)) for r in proofs if r["proved"]])
    out = count(list(of), programs, proofs, wrongs, audits)
    save("whole_eval", dict(verdict=out, wrong=wrongs, true_law=true, audits=audits))
    print(f"wrong programs: {sum(r['wrong'] for r in wrongs)}, accepted {sum(r['wrong'] and r['proved'] for r in wrongs if r['wrong'])}; changed but still near the network: {sum(not r['wrong'] for r in wrongs)}")
    print("true law proved where the program was not:", sorted({(r["task"], r["seed"]) for r in true if r["proved"]}))
    print(out)
