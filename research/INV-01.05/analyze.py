"""INV-01.05 analysis, frozen before the evaluation (design §5-§7).

  python research/INV-01.05/analyze.py            # final: needs every record and table → results/{phase_a,phase_b,verdicts}.json
  python research/INV-01.05/analyze.py --pilot    # pilot summary: cost and positive control only, no verdicts

Recovery on the Phase B tables runs here (CPU, under an hour): the tables are fixed, so it needs no GPU.
"""
import json
import math
import multiprocessing as mp
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import methods as m  # noqa: E402
import phase_b_spec as spec  # noqa: E402
import run_phase_a as ra  # noqa: E402
from ndl.walsh import fwht, ifwht  # noqa: E402

B, SEED, F1_MIN, SHARE = 2000, 20261222, 0.9, 0.9
MS_B, DRAWS, HEADS = (39, 65, 78, 156, 312, 624, 1248), 100, 12
INF = math.inf


# ---------------------------------------------------------------- intervals and verdicts

def interval(draws, level=0.95):
    """Percentile interval. A draw is a number or, when censored, its (lower, upper) bounds: the interval uses the
    lower bounds for its lower end and the upper bounds for its upper end, so censoring can only widen it."""
    d = np.array([x if isinstance(x, tuple) else (x, x) for x in draws], float)
    lo, hi = np.sort(d[:, 0]), np.sort(d[:, 1])
    k = (1 - level) / 2 * (len(d) - 1)
    return float(lo[math.floor(k)]), float(hi[math.ceil(len(d) - 1 - k)])


def m90(ok, Ms):
    """Smallest budget from which the share of successes stays ≥ 0.9 (ok: repetitions × budgets); inf if never."""
    good = np.mean(ok, axis=0) >= SHARE - 1e-12
    bad = np.flatnonzero(~good)
    k = 0 if len(bad) == 0 else bad[-1] + 1
    return Ms[k] if k < len(Ms) else INF


def ratio(a, b, top):
    """Bounds of a/b for two M90 values. A censored one (inf) is only known to be above the largest budget, top."""
    return (top if math.isinf(a) else a) / b if not math.isinf(b) else 0.0, a / (top if math.isinf(b) else b)


def verdict(confirmed, refuted):
    return "confirmed" if confirmed else "refuted" if refuted else "inconclusive"


def boot(R, key):
    return m.b04.rng_for(SEED, key).integers(0, R, (B, R))


# ---------------------------------------------------------------- Phase A

def f1_of(rec, k, cut="tau"):
    s = rec["scores"][str(k)]
    return m.f1(s[cut]["tp"], s[cut]["reported"], s["relevant"])


def check_a(recs):
    """Every expected record exactly once, one version, one clean commit."""
    problems = []
    want = set()
    for cell, seed, method, M in ra.tasks(ra.EVAL_SEEDS):
        want |= {(cell, seed, method, k) for k in (ra.budgets(ra.CELLS[cell]["n"])[len(ra.SMALL):] if method == "spex" else [M])}
    have = [(r["cell"], r["seed"], r["method"], r["M"]) for r in recs]
    if len(have) != len(set(have)):
        problems.append("duplicate records")
    if set(have) != want:
        problems.append(f"{len(want - set(have))} records missing, {len(set(have) - want)} unexpected")
    if {r["version"] for r in recs} != {ra.version()}:
        problems.append("records of another code version")
    if len({r["commit"] for r in recs}) != 1 or any(r["dirty"] for r in recs):
        problems.append("records of several commits or of a modified tree")
    return problems


def grid(recs, cell, method, value):
    """(repetitions × budgets matrix, budgets)."""
    rows = defaultdict(dict)
    for r in recs:
        if r["cell"] == cell and r["method"] == method:
            rows[r["seed"]][r["M"]] = value(r)
    Ms = sorted(next(iter(rows.values())))
    return np.array([[rows[s][M] for M in Ms] for s in sorted(rows)], float), Ms


def phase_a(recs):
    out = {}
    for cell, cfg in ra.CELLS.items():
        out[cell] = {}
        for method in ("spex", "lasso2") + (("lasso3",) if cell == "centre" else ()):
            orders = (1, 2) if method == "lasso2" else (1, 2, 3)
            ok, Ms = grid(recs, cell, method, lambda r: f1_of(r, 2) >= F1_MIN)
            rows = []
            for M in Ms:
                rs = [r for r in recs if (r["cell"], r["method"], r["M"]) == (cell, method, M)]
                row = dict(M=M, runs=len(rs), errors=sum(r["error"] is not None for r in rs),
                           unique=float(np.median([r["unique"] or 0 for r in rs])))
                for name in ("cpu_s", "peak_mb"):
                    vals = [r[name] for r in rs if r[name] is not None]
                    row[name] = float(np.median(vals)) if vals else None
                for k in orders:
                    sc = [r["scores"][str(k)] for r in rs]
                    err = [m.nrmse(s) for s in sc if s["norm2"]]
                    row[f"order{k}"] = dict(nrmse=float(np.median(err)) if err else None)
                    for cut in ("tau", "raw"):
                        prec = [s[cut]["tp"] / s[cut]["reported"] for s in sc if s[cut]["reported"]]
                        rec = [s[cut]["tp"] / s["relevant"] for s in sc if s["relevant"]]
                        row[f"order{k}"][cut] = dict(precision=float(np.mean(prec)) if prec else None, recall=float(np.mean(rec)) if rec else None,
                                                     f1=float(np.mean([f1_of(r, k, cut) for r in rs])), share_ok=float(np.mean([f1_of(r, k, cut) >= F1_MIN for r in rs])))
                rows.append(row)
            out[cell][method] = dict(m90_pairs=m90(ok, Ms), budgets=rows)
        out[cell]["zero"] = dict(nrmse=1.0, recall=0.0, f1=0.0)
        a, b = out[cell]["spex"]["m90_pairs"], out[cell]["lasso2"]["m90_pairs"]
        out[cell]["cheaper"] = "none" if math.isinf(a) and math.isinf(b) else "tie" if a == b else "spex" if a < b else "lasso2"
    return out


def boot_m90(recs, cell, method, key=1):
    ok, Ms = grid(recs, cell, method, lambda r: f1_of(r, 2) >= F1_MIN)
    return m90(ok, Ms), [m90(ok[i], Ms) for i in boot(len(ok), key)], Ms[-1]       # same key: paired by seed


def verdicts_a(recs):
    v, parts = {}, {}
    for cell in ("centre", "n64", "n128"):
        (a, da, top), (b, db, same) = boot_m90(recs, cell, "lasso2"), boot_m90(recs, cell, "spex")
        assert top == same
        d = [ratio(x, y, top) for x, y in zip(da, db)]
        parts[cell] = dict(lasso=a, spex=b, ratio_bounds=ratio(a, b, top), ci95=interval(d), ci9833=interval(d, 1 - 0.05 / 3))
    v["Pr1"] = dict(cells=parts, verdict=verdict(all(p["ci95"][1] <= 0.5 for p in parts.values()),
                                                 any(p["ci9833"][0] > 0.5 for p in parts.values())))
    err = {}
    for method in ("spex", "lasso2"):
        g, Ms = grid(recs, "centre", method, lambda r: m.nrmse(r["scores"]["2"]))
        err[method] = g[:, Ms.index(10752)]
    rat = lambda i: float(np.median(err["spex"][i]) / np.median(err["lasso2"][i]))
    ci = interval([rat(i) for i in boot(len(err["spex"]), 2)])
    v["Pr2"] = dict(spex=float(np.median(err["spex"])), lasso=float(np.median(err["lasso2"])), ratio=rat(slice(None)), ci95=ci,
                    verdict=verdict(ci[1] <= 0.5, ci[0] > 0.5))
    g = {}
    for method in ("spex", "lasso2"):
        (a, da, top), (b, db, same) = boot_m90(recs, "dense", method, 3), boot_m90(recs, "centre", method, 4)     # different functions: unpaired
        assert top == same
        g[method] = dict(dense=a, centre=b, growth_bounds=ratio(a, b, top), ci95=interval([ratio(x, y, top) for x, y in zip(da, db)]))
    s, l = g["spex"]["ci95"], g["lasso2"]["ci95"]
    v["Pr3"] = dict(g, verdict=verdict(s[0] >= 2 and l[1] < 2, s[1] < 2 or l[0] >= 2))
    return v


# ---------------------------------------------------------------- Phase B

SETS = m.low_sets(HEADS, 2)
INDEX = np.array([sum(1 << i for i in S) for S in SETS])
CONFIGS = (np.arange(2 ** HEADS)[:, None] >> np.arange(HEADS) & 1).astype(np.int8)


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0


def scores_b(w, true):
    pairs, top = slice(HEADS, None), HEADS + np.argsort(-np.abs(true[HEADS:]))[:10]
    n = lambda s: float(np.linalg.norm(w[s] - true[s]) / np.linalg.norm(true[s]))
    return dict(r_all=corr(w, true), r_single=corr(w[:HEADS], true[:HEADS]), r_pairs=corr(w[pairs], true[pairs]),
                nrmse_single=n(slice(0, HEADS)), nrmse_pairs=n(pairs), sign_top10=float(np.mean(np.sign(w[top]) == np.sign(true[top]))))


def spectrum(v):
    c = fwht(v)
    assert np.allclose(ifwht(c), v, atol=1e-9) and math.isclose(np.sum(c ** 2), np.mean(v ** 2), rel_tol=1e-9)
    e = np.array([np.sum(c[[bin(i).count("1") == k for i in range(len(c))]] ** 2) for k in range(HEADS + 1)])
    return c, e[1:] / e[1:].sum()


def recovery_b(v, arm, draws=DRAWS):
    """Subsample one table: {method: {M: list of scores}}."""
    true, res = fwht(v)[INDEX], defaultdict(lambda: defaultdict(list))
    Phi = m.design(CONFIGS, 2)
    for d in range(draws):
        order = m.b04.rng_for(2000 + d, 105, 9, arm).permutation(len(v))        # nested samples across M
        for M in MS_B:
            i = order[:M]
            est = dict(lasso2=m.lasso_walsh(Phi[i], v[i])[0], mc_centred=m.monte_carlo(Phi[i], v[i]), mc_uncentred=m.monte_carlo(Phi[i], v[i], False))
            if M >= 156:
                est["ols"] = m.ols(Phi[i], v[i])
            for name, w in est.items():
                res[name][M].append(scores_b(w, true))
        table = lambda X: v[np.asarray(X, int) @ (1 << np.arange(HEADS))]
        for coefs, evals, unique, _ in m.spex(table, HEADS, (3, 4, 5), 2000 + d).values():
            res["spex"][evals].append(dict(scores_b(np.array([coefs.get(S, 0.0) for S in SETS]), true), unique=unique))
    return {name: dict(by) for name, by in res.items()}


def phase_b(tables, draws=DRAWS):
    out, pr = {}, {}
    with mp.get_context("spawn").Pool(5) as pool:                              # one process per table
        found = pool.starmap(recovery_b, [(t["mean"], k, draws) for k, (_, t) in enumerate(sorted(tables.items()))])
    for k, (arm, t) in enumerate(sorted(tables.items())):
        v = t["mean"]
        _, energy = spectrum(v)
        res = found[k]
        med = {name: {M: {s: float(np.median([x[s] for x in xs])) for s in xs[0]} for M, xs in by.items()} for name, by in res.items()}
        out[arm] = dict(energy_by_order=energy.tolist(), v_all=float(v[-1]), v_none=float(v[0]), recovery=med, zero=dict(nrmse=1.0, r=None))
        for name, M, s in (("Pr4", 65, "r_all"), ("Pr5", 78, "r_pairs")):
            if (name, arm) in (("Pr4", "B1"), ("Pr5", "B2")):
                x = np.array([y[s] for y in res["lasso2"][M]])
                pr[name] = dict(M=M, median=float(np.median(x)), ci95=interval([np.median(x[i]) for i in boot(len(x), 5)]))
    lo, hi = pr["Pr4"]["ci95"]
    pr["Pr4"]["verdict"] = verdict(lo >= 0.95, hi < 0.95)
    lo, hi = pr["Pr5"]["ci95"]
    pr["Pr5"]["verdict"] = verdict(hi < 0.90, lo >= 0.90)
    c = {a: fwht(t["mean"])[INDEX] for a, t in tables.items()}
    for a, b, name in (("B1", "B5", "read_position"), ("B5", "B2", "mean_with_padding"), ("B1", "B2", "both_changes"), ("B2", "B3", "mean_vs_zero")):
        x, y = c[a][HEADS:], c[b][HEADS:]
        out[name] = dict(r_single=corr(c[a][:HEADS], c[b][:HEADS]), r_pairs=corr(x, y), pair_sign_flips=float(np.mean(np.sign(x) != np.sign(y))),
                         order2_energy_share=[out[a]["energy_by_order"][1], out[b]["energy_by_order"][1]])
    return out, pr


# ---------------------------------------------------------------- entry points

def pilot():
    recs = ra.load(ra.RESULTS / "pilot_a.jsonl")
    top = [r for r in recs if r["cell"] == "tail_0" and r["method"] == "spex" and r["M"] == 10752]
    exact = [all(r["scores"][k]["tau"]["tp"] == r["scores"][k]["relevant"] for k in "12") for r in top]
    print(f"positive control: SPEX recovers every planted term in {sum(exact)}/{len(exact)} functions (needs 9 of 10)")
    cpu, wall = defaultdict(list), 0.0
    for r in recs:
        if r["method"] != "spex" or r["M"] == ra.budgets(ra.CELLS[r["cell"]]["n"])[len(ra.SMALL)]:
            cpu[(r["cell"], r["method"], 0 if r["method"] == "spex" else r["M"])].append(r["cpu_s"] if r["cpu_s"] is not None else 1200.0)
    hours = sum(np.mean(x) for x in cpu.values()) * len(ra.EVAL_SEEDS) / 3600
    print(f"projected Phase A cost: {hours:.1f} CPU-h (limit 40); peak {max(r['peak_mb'] or 0 for r in recs):.0f} MB (limit 8192)")
    print(f"errors: {sorted({(r['cell'], r['method'], r['M'], r['error']) for r in recs if r['error']})}")
    for k, x in sorted(cpu.items(), key=lambda kv: -np.mean(kv[1]))[:12]:
        print(f"  {k}: mean {np.mean(x):.0f} s, max {max(x):.0f} s")


def main():
    recs = ra.load(ra.RESULTS / "phase_a.jsonl")
    problems = check_a(recs)
    commit, folder = recs[0]["commit"] if recs else None, ra.RESULTS / "tables"      # both phases must come from one commit
    problems += [p for a in spec.ARMS for p in spec.table_problems(folder, a, commit)]
    if not problems:
        tables = {a: dict(np.load(folder / f"{a}.npz")) for a in spec.ARMS}
        problems = spec.cross_problems(tables)
    if problems:
        sys.exit("NOT FINAL: " + "; ".join(problems))
    b, pr = phase_b(tables)
    v = dict(verdicts_a(recs), **pr)
    for name, obj in (("phase_a", phase_a(recs)), ("phase_b", b), ("verdicts", v)):
        (ra.RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=1))
    for k in sorted(v):
        print(k, v[k]["verdict"])


if __name__ == "__main__":
    pilot() if "--pilot" in sys.argv else main()
