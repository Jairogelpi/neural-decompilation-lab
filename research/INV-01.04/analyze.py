"""INV-01.04 analysis: results/q1..q5.json, control.json and verdicts.json for Pr1-Pr7 (Addenda 4 and 7,
frozen before any evaluation run).

  python research/INV-01.04/analyze.py [--src results/eval] [--out results]
  python research/INV-01.04/analyze.py --diagnostic --src DIR     # partial data: no verdicts, results/diagnostic

Without --diagnostic nothing is computed unless the records are exactly the planned evaluation (A06, A10).
Every verdict rule here is fixed before evaluation seeds are used; see DESIGN.md Addenda 4 and 7 for the text.
"Absence of evidence of violation" is never reported as proof of coverage.
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench as b  # noqa: E402
import run_benchmark as rb  # noqa: E402

EPS_PRIMARY, EPS_SECONDARY = [0.03, 0.01, 0.005], [0.002, 0.001]
EPS_ALL = EPS_PRIMARY + EPS_SECONDARY
B_BOOT, BOOT_SEED = 2000, 20261221
B_CELLS = 10_000                                  # Q1/Q2: resolves the simultaneous tail 0.025/12 (A07)
PR12_NS = (6, 32, 256, 1000)
PR12_CELLS = len(PR12_NS) * len(EPS_PRIMARY)      # fixed family size per prediction, whatever is censored
LASSO_EQUIV_TOL = 1e-6                            # path vs selected-alpha estimates count as the same fit


def boot_idx(R, B=B_BOOT, seed=BOOT_SEED):
    return np.random.default_rng(seed).integers(0, R, (B, R))


def ci(lo_vals, hi_vals=None, conf=0.95):
    """Percentile interval on the extended reals (A08). A censored replicate is only known to lie in
    [lo_vals, hi_vals]; the lower end comes from the lower values and the upper end from the upper ones. NaN means
    nothing is known: −∞ below, +∞ above, never dropped. Order statistics, no interpolation (∞ − ∞ is undefined);
    a tail that the number of replicates cannot resolve is infinite."""
    lo_vals = np.asarray(lo_vals, float)
    hi_vals = lo_vals if hi_vals is None else np.asarray(hi_vals, float)
    k = int((1 - conf) / 2 * (len(lo_vals) + 1))
    if k < 1:
        return [-math.inf, math.inf]
    lo = np.sort(np.where(np.isnan(lo_vals), -np.inf, lo_vals))[k - 1]
    hi = np.sort(np.where(np.isnan(hi_vals), np.inf, hi_vals))[-k]
    return [float(lo), float(hi)]


def jf(x):
    """JSON-safe float (inf → 'inf')."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else "nan" if math.isnan(x) else "inf" if x > 0 else "-inf"


def sign_outcome(lo, hi):
    """CI of (A − B): 'A' if entirely < 0, 'B' if entirely > 0, else 'unclear'."""
    return "A" if hi < 0 else "B" if lo > 0 else "unclear"


# ---------------------------------------------------------------- curves

def m_eps_boot(est, truth, budgets, eps, idx):
    """M_ε of the aggregate curve and its bootstrap replicates (inf = censored)."""
    sq = (np.asarray(est) - np.asarray(truth)[:, None]) ** 2
    point = b.m_eps(budgets, np.sqrt(sq.mean(0)), eps)
    reps = np.sqrt(sq[idx].mean(1))
    vals = np.array([(lambda m, c: math.inf if c else m)(*b.m_eps(budgets, r, eps)) for r in reps])
    return (math.inf if point[1] else point[0]), vals


def log_diff_ci(va, vb, conf=0.95, M_max=rb.BUDGETS[-1]):
    """CI of log10 M(A) − log10 M(B). A censored M (inf) lies in [M_max, ∞), so one-sided censoring keeps its sign
    and a replicate with both censored is unidentified, (−∞, ∞)."""
    floor = lambda v: np.log10(np.minimum(v, M_max))
    return ci(floor(va) - np.log10(vb), np.log10(va) - floor(vb), conf)


def beats(est_a, est_b, truth, idx):
    """A1.7: A beats B if the paired CI of RMSE_A(M) − RMSE_B(M) is < 0 at two consecutive budgets."""
    ta = np.asarray(truth)[:, None]
    ra = np.sqrt(((np.asarray(est_a) - ta) ** 2)[idx].mean(1))
    rbb = np.sqrt(((np.asarray(est_b) - ta) ** 2)[idx].mean(1))
    d = ra - rbb
    lo, hi = np.quantile(d, 0.025, axis=0), np.quantile(d, 0.975, axis=0)
    a_wins, b_wins = hi < 0, lo > 0
    two = lambda w: bool(np.any(w[:-1] & w[1:]))
    return dict(a_beats_b=two(a_wins), b_beats_a=two(b_wins), diff_ci=[[float(x), float(y)] for x, y in zip(lo, hi)])


def by_seed(recs):
    return {r["seed"]: r for r in recs}


# ---------------------------------------------------------------- Q1 / Q2 / Pr1 / Pr2

def q12(src, tuning):
    blocks = rb.eval_blocks()
    U = rb.load(src, "q12_ustat"); C = rb.load(src, "q12_chosen")
    ucfg, ccfg = blocks["q12_ustat"][2], blocks["q12_chosen"][2]
    key = lambda c: (c["n"], c["mech"]["dense"])
    budgets = rb.BUDGETS
    cheb = f"cheb{tuning['cheb_D']}"
    out, cells = {}, {}
    for ci_u, cu in enumerate(ucfg):
        us = by_seed([r for r in U if r["config"] == ci_u])
        if not us:
            continue
        ci_c = next((i for i, cc in enumerate(ccfg) if key(cc) == key(cu)), None)
        cs = by_seed([r for r in C if r["config"] == ci_c]) if ci_c is not None else {}
        seeds = sorted(set(us) & set(cs)) if cs else sorted(us)
        truth = np.array([us[s]["truth"] for s in seeds])
        ests = {"ustat": np.array([us[s]["est"] for s in seeds])}
        for m in rb.CHOSEN:
            if cs:
                ests[m] = np.array([cs[s]["est"][m] for s in seeds])
        idx = boot_idx(len(seeds), B_CELLS)
        zero_rmse = float(np.sqrt(np.mean(truth ** 2)))
        res = dict(n=cu["n"], mech="P3" if cu["mech"]["dense"] else "P2", R=len(seeds), zero_rmse=zero_rmse,
                   informative_eps=[e for e in EPS_ALL if zero_rmse > e], methods={})
        mvals = {}
        for m, est in ests.items():
            err = est - truth[:, None]
            entry = dict(rmse=np.sqrt((err ** 2).mean(0)).tolist(),
                         p_within={str(e): (np.abs(err) <= e).mean(0).tolist() for e in EPS_ALL})
            if m == "bound":                  # a bound, not an estimator: no M_ε
                entry = dict(mean_bound=est.mean(0).tolist(), frac_below_truth=(est < truth[:, None]).mean(0).tolist(),
                             note="plug-in estimate of a population bound; values below the truth are possible")
            else:
                entry["m_eps"] = {}
                for e in EPS_ALL:
                    pt, vals = m_eps_boot(est, truth, budgets, e, idx)
                    mvals[(m, e)] = vals
                    entry["m_eps"][str(e)] = dict(value=jf(pt), ci_log10=ci(np.log10(np.minimum(vals, budgets[-1])), np.log10(vals)),
                                                     censored=math.isinf(pt))
            if m == "ustat":
                entry["evals"] = budgets
                entry["time"] = np.mean([[t["cpu_s"] for t in us[s]["times"]] for s in seeds], 0).tolist()
            else:
                entry["evals"] = np.mean([cs[s]["evals"][m] for s in seeds], 0).tolist()
                entry["time"] = np.mean([[t["cpu_s"] for t in cs[s]["times"][m]] for s in seeds], 0).tolist()
            res["methods"][m] = entry
        if cs:
            for a, bb in (("ustat", "fd"), (cheb, "fd"), ("ustat", cheb)):
                res[f"beats_{a}_vs_{bb}"] = beats(ests[a], ests[bb], truth, idx)
            if cu["mech"]["dense"] == 0:
                for pr, a in (("Pr1", "ustat"), ("Pr2", cheb)):
                    for e in EPS_PRIMARY:
                        pair = mvals[(a, e)], mvals[("fd", e)]
                        ci95, sim = log_diff_ci(*pair), log_diff_ci(*pair, conf=1 - 0.05 / PR12_CELLS)
                        cells.setdefault(pr, []).append(dict(
                            n=cu["n"], eps=e, informative=zero_rmse > e, log10_ratio_ci=ci95, better=sign_outcome(*ci95),
                            log10_ratio_ci_simultaneous=sim, refutes=sign_outcome(*sim) == "B"))
        out[f"{res['mech']}_n{cu['n']}"] = res
    return out, cells


def pr_from_cells(cells, name_a):
    """Refuting needs one cell of many, so it uses Bonferroni intervals (A07; Holm gives the same verdict, since its
    first step is Bonferroni). Confirming needs every informative cell at once, an intersection-union test that is
    valid with the marginal 95 % intervals."""
    informative = [c for c in cells if c["informative"]]
    if len(cells) != PR12_CELLS:
        v = "inconclusive"
    elif any(c["refutes"] for c in cells):
        v = "refuted"
    elif informative and all(c["better"] == "A" for c in informative):
        v = "confirmed"
    else:
        v = "inconclusive"
    return dict(verdict=v, rule=f"refuted if FD needs significantly fewer evaluations than {name_a} in any (n, primary eps) "
                                f"cell (simultaneous CI, Bonferroni over {PR12_CELLS}); confirmed if none does and {name_a} needs significantly fewer (95 % CI) in every "
                                "informative cell (zero-estimator RMSE > eps); else inconclusive".replace("{name_a}", name_a), cells=cells)


def rate_fit(q1):
    """Pr1 descriptive: fit M_ε(U) ≈ c_U √N₂/ε + c'_U/ε² on n ≤ 16 (uncensored, above the first budget), extrapolate."""
    rows = []
    for res in q1.values():
        if res["mech"] != "P2":
            continue
        for e, d in res["methods"]["ustat"]["m_eps"].items():
            if not d["censored"] and d["value"] > rb.BUDGETS[0]:
                rows.append((res["n"], float(e), d["value"]))
    fit_rows = [r for r in rows if r[0] <= 16]
    if len(fit_rows) < 2:
        return dict(note="not enough uncensored points on n <= 16")
    A = np.array([[math.sqrt(b.n2(n)) / e, 1 / e ** 2] for n, e, _ in fit_rows])
    y = np.array([m for *_, m in fit_rows])
    from scipy.optimize import nnls
    coef, _ = nnls(A / y[:, None], np.ones(len(y)))          # relative least squares
    pred = lambda n, e: coef[0] * math.sqrt(b.n2(n)) / e + coef[1] / e ** 2
    return dict(c_U=float(coef[0]), c2_U=float(coef[1]),
                observed_over_predicted=[dict(n=n, eps=e, ratio=m / pred(n, e)) for n, e, m in rows if n > 16])


# ---------------------------------------------------------------- Q3 / Pr6

def q3(src, tuning):
    cfgs = rb.eval_blocks()["q3"][2]
    recs = rb.load(src, "q3")
    out = {}
    for ci_, cfg in enumerate(cfgs):
        rs = sorted([r for r in recs if r["config"] == ci_], key=lambda r: r["seed"])
        if not rs:
            continue
        truth = np.array([r["truth"] for r in rs])
        est = np.array([r["est"] for r in rs])
        m = cfg["mech"]
        res = dict(s2=m["s2"], s3=m["s3"], e_tail=m["e_tail"], R=len(rs), budgets=rb.SMALL,
                   ustat_rmse=np.sqrt(((est - truth[:, None]) ** 2).mean(0)).tolist(),
                   mc_oracle_k_precision=np.mean([r["oracle_k_prec"] for r in rs], 0).tolist(),
                   mc_oracle_k_recall=np.mean([r["oracle_k_rec"] for r in rs], 0).tolist(),
                   oracle_k_note="top-k with k = true support size: privileged information, diagnostic only",
                   mc_bonferroni_precision=np.mean([r["bonf_prec"] for r in rs], 0).tolist(),
                   mc_bonferroni_recall=np.mean([r["bonf_rec"] for r in rs], 0).tolist())
        if cfg.get("lasso"):
            Ms = [str(M) for M in rb.SMALL]
            le = np.array([[r["lasso_est"][M] for M in Ms] for r in rs])
            res.update(lasso_rmse=np.sqrt(((le - truth[:, None]) ** 2).mean(0)).tolist(),
                       lasso_precision=np.mean([[r["lasso_prec"][M] for M in Ms] for r in rs], 0).tolist(),
                       lasso_recall=np.mean([[r["lasso_rec"][M] for M in Ms] for r in rs], 0).tolist(),
                       lasso_convergence_warnings=int(sum(r["lasso_diag"][M]["convergence_warnings"] for r in rs for M in Ms)),
                       lasso_cpu_path=np.mean([[r["lasso_times"][M]["cpu_s"] for M in Ms] for r in rs], 0).tolist(),
                       lasso_cpu_selected_alpha=np.mean([[r["lasso_single_times"][M]["cpu_s"] for M in Ms] for r in rs], 0).tolist(),
                       lasso_cost_note="cost comparisons use lasso_cpu_selected_alpha, and only at budgets where "
                                       "lasso_cost_attributable is true: elsewhere the single fit is not the same estimate")
            diff = np.abs(le - np.array([[r["lasso_single_est"][M] for M in Ms] for r in rs])).max(0)
            res.update(lasso_path_vs_single_max_diff=diff.tolist(), lasso_cost_attributable=(diff <= LASSO_EQUIV_TOL).tolist())
            om = [M for M in Ms if M in rs[0]["ols_est"]]
            oe = np.array([[r["ols_est"][M] for M in om] for r in rs])
            res["ols_rmse"] = {M: float(v) for M, v in zip(om, np.sqrt(((oe - truth[:, None]) ** 2).mean(0)))}
        out[f"s2_{m['s2']}_s3_{m['s3']}_E_{m['e_tail']}"] = res
    return out


def pr6(src):
    cfgs = rb.eval_blocks()["q3"][2]
    recs = rb.load(src, "q3")
    pick = lambda s2: next(i for i, c in enumerate(cfgs) if c.get("lasso") and c["mech"]["s2"] == s2)
    r1, r30 = by_seed([r for r in recs if r["config"] == pick(1)]), by_seed([r for r in recs if r["config"] == pick(30)])
    seeds = sorted(set(r1) & set(r30))
    if not seeds:
        return dict(verdict="inconclusive", note="no data")
    M, k = "10000", rb.SMALL.index(10 ** 4)
    def sq(d, kind):
        return np.array([((d[s]["est"][k] if kind == "u" else d[s]["lasso_est"][M]) - d[s]["truth"]) ** 2 for s in seeds])
    u1, u30, l1, l30 = sq(r1, "u"), sq(r30, "u"), sq(r1, "l"), sq(r30, "l")
    stat = lambda i: abs(math.sqrt(u30[i].mean() / u1[i].mean()) - 1) - abs(math.sqrt(l30[i].mean() / l1[i].mean()) - 1)
    allidx = np.arange(len(seeds))
    reps = np.array([stat(i) for i in boot_idx(len(seeds))])
    lo, hi = ci(reps)
    v = "confirmed" if hi < 0 else "refuted" if lo > 0 else "inconclusive"
    return dict(verdict=v, M=10 ** 4, ratio_ustat=math.sqrt(u30.mean() / u1.mean()), ratio_lasso=math.sqrt(l30.mean() / l1.mean()),
                stat=stat(allidx), stat_ci=[lo, hi],
                rule="stat = |ratio_U - 1| - |ratio_LASSO - 1| at M = 1e4 (ratio = RMSE(s2=30)/RMSE(s2=1)); paired bootstrap "
                     "over seeds; confirmed if CI < 0, refuted if CI > 0, else inconclusive")


# ---------------------------------------------------------------- Q4

def q4(src):
    cfgs = rb.eval_blocks()["q4"][2]
    recs = rb.load(src, "q4")
    out, size_cells = {}, []
    for ci_, cfg in enumerate(cfgs):
        rs = [r for r in recs if r["config"] == ci_]
        if not rs:
            continue
        e = cfg["mech"]["e_tail"]
        res = {}
        for M in cfg["budgets"]:
            for a in ("0.05", "0.01"):
                lb = np.array([r["lb"][str(M)][a] for r in rs])
                for test, thr in (("presence", 0.0), ("relevance", b.ETA)):
                    k = int((lb > thr).sum())
                    cell = dict(rate=k / len(rs), k=k, R=len(rs), wilson95=list(b.wilson(k, len(rs))))
                    res[f"{test}/M{M}/a{a}"] = cell
                    is_size = (test == "presence" and e == 0) or (test == "relevance" and e in (0.0015, b.ETA))
                    if is_size:
                        size_cells.append((f"E{e}/{test}/M{M}/a{a}", k, len(rs), float(a)))
        out[f"E_{e}"] = res
    C = len(size_cells)
    out["size_verdicts"] = {name: b.coverage_verdict(k, R, a, C) for name, k, R, a in size_cells}
    out["note"] = "batch-t is an approximate fixed-sample reference; its size is judged with the A1.4 rule, never claimed as a guarantee"
    return out


# ---------------------------------------------------------------- Q5 / Pr3 / Pr4 / Pr5

def km_boot(times, M_max, idx):
    t = np.array([x if x is not None else M_max for x in times], float)
    c = np.array([x is None for x in times])
    point = b.km_median(t, c)
    reps = np.array([b.km_median(t[i], c[i]) for i in idx])
    return point, reps


def m_point_reps(tdir):
    """Bootstrap of M_point over the tuning seeds: independent of the evaluation bootstrap, paired across
    configurations (A09). inf = FWER ≤ α never reached on the grid."""
    recs, out = rb.load(tdir, "tune_mpoint"), {}
    for i, cfg in enumerate(rb.tuning_blocks()["tune_mpoint"][2]):
        E = np.array([r["error"] for r in sorted((r for r in recs if r["config"] == i), key=lambda r: r["seed"])])
        out[cfg["name"]] = np.array([rb.m_point_from(E[j], cfg.get("alpha", 0.05)) or math.inf
                                     for j in boot_idx(len(E), seed=BOOT_SEED + 1)])
    return out


def ratio_ci(reps, M_max, mpt, conf=0.95):
    """CI of M_cert / M_point; mpt is the frozen constant or its bootstrap replicates."""
    return ci(np.minimum(reps, M_max) / mpt, reps / np.minimum(mpt, rb.MPOINT_GRID[-1]), conf)


def q5(src, tuning, mreps):
    blocks = rb.eval_blocks()
    cert_cfgs = [("q5_cert", i, c) for i, c in enumerate(blocks["q5_cert"][2])] + [("p5", 0, blocks["p5"][2][0])]
    point_cfgs = blocks["q5_point"][2]
    C_cert = len(cert_cfgs)
    out, cert_verdicts = {"certified": {}, "point": {}}, {}
    kmseries = {}
    for blk, ci_, cfg in cert_cfgs:
        rs = sorted([r for r in rb.load(src, blk) if r["config"] == ci_], key=lambda r: r["seed"])
        if not rs:
            continue
        R, k = len(rs), sum(r["any_error"] for r in rs)
        idx = boot_idx(R)
        ex, ex_reps = km_boot([r["m_cert_exact"] for r in rs], cfg["M_max"], idx)
        exe, exe_reps = km_boot([r["m_cert_executed"] if r["completed"] else None for r in rs], cfg["M_max"], idx)
        M_max = cfg["M_max"]                      # a censored median lies in [M_max, ∞)
        kmseries[cfg["name"]] = (ex, ex_reps, exe, exe_reps, M_max)
        verdict = b.coverage_verdict(k, R, cfg["alpha"], C_cert)
        cert_verdicts[cfg["name"]] = verdict
        out["certified"][cfg["name"]] = dict(
            n=cfg["n"], alpha=cfg["alpha"], R=R, fwer=k / R, k=k, wilson95=list(b.wilson(k, R)), verdict=verdict,
            target_fwer=sum(r["target_error"] for r in rs) / R, completed=sum(r["completed"] for r in rs) / R,
            km_median_exact=jf(ex), km_median_exact_ci=ci(np.minimum(ex_reps, M_max), ex_reps),
            km_median_executed=jf(exe), km_median_executed_ci=ci(np.minimum(exe_reps, M_max), exe_reps),
            grid=rs[0]["grid"], abstention=np.mean([r["abstention"] for r in rs], 0).tolist(),
            correct_certified=np.mean([r["correct_certified"] for r in rs], 0).tolist(),
            conflicts=sum(r["conflict"] for r in rs))
        if blk == "p5":
            decided = sum(any(x > 0 for x in r["threshold_labels"]) for r in rs)
            out["certified"]["p5"]["threshold_decided"] = decided / R
            out["certified"]["p5"]["threshold_note"] = ("threshold coefficients are observed until the target set is "
                                                        "certified (or 1e5), not necessarily for 1e5 evaluations")
    recs = rb.load(src, "q5_point")
    for ci_, cfg in enumerate(point_cfgs):
        rs = [r for r in recs if r["config"] == ci_]
        if not rs:
            continue
        a = cfg.get("alpha", 0.05)
        grid = rs[0]["grid"]; err = np.mean([r["error"] for r in rs], 0)
        mpt = tuning["m_point"].get(cfg["name"])
        entry = dict(alpha=a, m_point=mpt, grid=grid, fwer=err.tolist(), R=len(rs))
        if mpt in grid:
            k = int(sum(r["error"][grid.index(mpt)] for r in rs))
            entry.update(fwer_at_m_point=k / len(rs), wilson95=list(b.wilson(k, len(rs))),
                         verdict=b.coverage_verdict(k, len(rs), a, len(point_cfgs)))
        out["point"][cfg["name"]] = entry
    # R_cert
    out["r_cert"] = {}
    for name, (ex, ex_reps, exe, exe_reps, M_max) in kmseries.items():
        mpt = tuning["m_point"].get(name)
        if mpt:
            base = out["point"].get(name, {}).get("verdict", "no data")
            out["r_cert"][name] = dict(
                exact=jf(ex / mpt), exact_ci=ratio_ci(ex_reps, M_max, mpt), executed=jf(exe / mpt),
                executed_ci=ratio_ci(exe_reps, M_max, mpt), m_point=mpt,
                exact_ci_with_m_point_uncertainty=ratio_ci(ex_reps, M_max, mreps[name]),
                baseline_fwer_verdict=base, equal_risk_interpretable=base == "conservative")
    return out, cert_verdicts, kmseries


def pr3(cert_verdicts, src, tuning):
    recs = rb.load(src, "pr3_lasso")
    lasso = {}
    for M in ("1000", "10000", "100000"):
        k = sum(r["error"][M] for r in recs)
        lasso[M] = dict(fwer=k / max(1, len(recs)), k=k, R=len(recs), wilson95=list(b.wilson(k, len(recs))),
                        verdict=b.coverage_verdict(k, len(recs), 0.05, 3),
                        ols_fwer=sum(r["ols_error"].get(M, False) for r in recs) / max(1, len(recs)))
    cert_viol = [n for n, v in cert_verdicts.items() if v == "violation"]
    lasso_viol = [M for M, d in lasso.items() if d["verdict"] == "violation"]
    v = "refuted" if cert_viol else "confirmed" if lasso_viol else "inconclusive"
    return dict(verdict=v, certified_cells=cert_verdicts, lasso_cells=lasso, conditional_on="Appendix A",
                note="no evidence of violation is not proof of coverage; cells marked inconclusive or conservative are "
                     "reported as such (A1.4)")


def pr4(q5out):
    p = q5out["certified"].get("p5")
    if not p:
        return dict(verdict="inconclusive", note="no data")
    R = p["R"]; k = round(p["threshold_decided"] * R)
    L, U = b.wilson(k, R)
    v = "confirmed" if U < 0.05 else "refuted" if L > 0.05 else "inconclusive"
    return dict(verdict=v, decided_fraction=k / R, wilson95=[L, U],
                rule="decided = any threshold label given; confirmed if Wilson-95 upper < alpha, refuted if lower > alpha")


def pr5(q5out, kmseries, tuning, mreps):
    rc = q5out["r_cert"].get("n32")
    if not rc:
        return dict(verdict="inconclusive", note="no data")
    # Either part alone refutes, so refuting uses CIs at 1 − 0.05/2; confirming needs both and uses 95 % (A07)
    lo, hi = rc["exact_ci"]
    rlo, rhi = ratio_ci(kmseries["n32"][1], kmseries["n32"][4], rc["m_point"], 0.975)
    part1 = "confirmed" if (lo >= 1.5 and hi <= 10) else "refuted" if (rhi < 1.5 or rlo > 10) else "inconclusive"
    names = [f"n{n}" for n in (6, 10, 16, 32, 64)]
    xs, ys_reps, ys, ys_prop = [], [], [], []
    for nm in names:
        if nm not in kmseries or not tuning["m_point"].get(nm):
            continue
        n = int(nm[1:]); mpt = tuning["m_point"][nm]
        ex, ex_reps = kmseries[nm][0], kmseries[nm][1]
        xs.append(math.log(math.log(b.n2(n)))); ys.append(math.log(ex / mpt) if math.isfinite(ex) else math.inf)
        ys_reps.append(np.log(ex_reps / mpt)); ys_prop.append(np.log(ex_reps) - np.log(mreps[nm]))
    part2, slope, slope_ci, prop_ci = "inconclusive", None, [-math.inf, math.inf], [-math.inf, math.inf]
    if len(xs) == len(names) and all(math.isfinite(y) for y in ys):
        X = np.array(xs)
        fit = lambda y: float(np.polyfit(X, y, 1)[0])
        slope = fit(np.array(ys))
        # (B, n): replicates share the bootstrap index (same seeds); any censored median leaves the slope unknown (NaN)
        slopes = lambda reps: np.array([fit(r) if np.all(np.isfinite(r)) else np.nan for r in np.array(reps).T])
        sl = slopes(ys_reps)
        slope_ci, prop_ci = ci(sl), ci(slopes(ys_prop))
        part2 = "confirmed" if slope_ci[1] < 1 else "refuted" if ci(sl, conf=0.975)[0] > 1 else "inconclusive"
    v = "refuted" if "refuted" in (part1, part2) else "confirmed" if part1 == part2 == "confirmed" else "inconclusive"
    equal = [bool(q5out["r_cert"].get(nm, {}).get("equal_risk_interpretable")) for nm in names]
    return dict(verdict=v, scope="price relative to the frozen M_point; a price at equal effective risk only where "
                                 "equal_risk_interpretable is true",
                centre=dict(r_cert_exact=rc["exact"], ci=rc["exact_ci"], r_cert_executed=rc["executed"],
                            executed_ci=rc["executed_ci"], verdict=part1,
                            ci_with_m_point_uncertainty=rc["exact_ci_with_m_point_uncertainty"],
                            baseline_fwer_verdict=rc["baseline_fwer_verdict"],
                            equal_risk_interpretable=rc["equal_risk_interpretable"]),
                growth=dict(slope_log_R_vs_log_log_N2=slope, ci=slope_ci, verdict=part2,
                            ci_with_m_point_uncertainty=prop_ci, equal_risk_interpretable=all(equal)),
                rule="centre: confirmed if the bootstrap CI of R_cert (exact) lies in [1.5, 10], refuted if entirely "
                     "outside; growth: slope of log R_cert on log log N2 over n in {6,10,16,32,64}, confirmed if CI < 1, "
                     "refuted if CI > 1; refutations use 97.5 % CIs (two parts), confirmations 95 %")


def pr7(src):
    recs = rb.load(src, "control")
    if not recs:
        return {}, dict(verdict="inconclusive", note="no data")
    lad = recs[0]["ladder"]
    add_ok = lad["additive_linear/logit"]["energy_above_1"] <= 1e-12 and lad["additive_sigmoid/logit"]["energy_above_1"] <= 1e-12
    sig = lad["additive_sigmoid/prob"]["energy_above_1"] > 1e-12
    return recs[0], dict(verdict="confirmed" if (add_ok and sig) else "refuted",
                         additive_logit_energy=[lad["additive_linear/logit"]["energy_above_1"], lad["additive_sigmoid/logit"]["energy_above_1"]],
                         sigmoid_prob_energy=lad["additive_sigmoid/prob"]["energy_above_1"])


# ---------------------------------------------------------------- integrity (A06, A10)

def _reject_constant(name):
    raise ValueError(f"non-finite number {name}")


def check_records(src, tuning):
    """Problems that forbid verdicts: the records must be exactly the planned evaluation, produced by this code, this
    tuning.json (both are in the version hash) and one clean, compatible environment."""
    problems, seen, versions, envs = [], Counter(), Counter(), Counter()
    for p in sorted(Path(src).glob("*.jsonl")):
        for ln, line in enumerate(p.read_text().splitlines(), 1):
            try:
                r = json.loads(line, parse_constant=_reject_constant)
            except ValueError as e:
                problems.append(f"{p.name}:{ln}: unreadable record ({e})")
                continue
            if r.get("block") != p.stem or r.get("blas_threads") != 1:
                problems.append(f"{p.name}:{ln}: block {r.get('block')}, {r.get('blas_threads')} BLAS threads")
            seen[(r.get("block"), r.get("config"), r.get("seed"))] += 1
            versions[r.get("version")] += 1
            envs[json.dumps(r.get("env"), sort_keys=True)] += 1
    expected = {(t[0], t[1], t[3]) for t in rb.make_tasks(rb.eval_blocks(), rb.eval_seeds, tuning)}
    for what, keys in (("missing", expected - set(seen)), ("unexpected", set(seen) - expected),
                       ("duplicated", {k for k, c in seen.items() if c > 1})):
        if keys:
            problems.append(f"{len(keys)} {what} (block, config, seed), e.g. {sorted(keys, key=str)[:3]}")
    version = rb.version_hash(tuning)
    if set(versions) - {version}:
        problems.append(f"record versions {dict(versions)}; this code and tuning.json give {version}")
    if len(envs) > 1:
        problems.append(f"{len(envs)} different environments or commits")
    here = rb.environment()
    for e in map(json.loads, envs):
        if not e or not e.get("commit") or e.get("dirty") is not False:
            problems.append(f"records without a clean commit: {e}")
        elif any(e.get(k) != here[k] for k in ("numpy", "scipy", "sklearn")):
            problems.append(f"records made with {e}, analysis runs with {here}")
    return problems


def check_tuning(tuning, tdir):
    """tuning.json must follow from the tuning records next to it (M_point is recomputed)."""
    recs = rb.load(tdir, "tune_mpoint")
    versions = sorted({r["version"] for r in recs})
    if versions != tuning.get("records_version"):
        return [f"tuning records are version {versions}, tuning.json says {tuning.get('records_version')}"]
    again = {cfg["name"]: rb.m_point_from([r["error"] for r in recs if r["config"] == i], cfg.get("alpha", 0.05))
             for i, cfg in enumerate(rb.tuning_blocks()["tune_mpoint"][2])}
    return [] if again == tuning["m_point"] else [f"M_point from the tuning records {again} != tuning.json {tuning['m_point']}"]


VERDICT_KEYS = {"verdict", "size_verdicts", "certified_cells", "better", "refutes", "baseline_fwer_verdict",
                "equal_risk_interpretable"}


def clean(x, diagnostic=False):
    """Strict JSON (inf → 'inf'); in diagnostic mode every verdict field is blanked."""
    if isinstance(x, dict):
        return {k: "diagnostic" if diagnostic and k in VERDICT_KEYS else clean(v, diagnostic) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v, diagnostic) for v in x]
    return jf(x) if isinstance(x, float) else x


def provenance(src):
    """A05: analysis hash, current environment, and the record versions / environments found in src."""
    import hashlib
    versions, envs = set(), set()
    for p in Path(src).glob("*.jsonl"):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            versions.add(r.get("version"))
            envs.add(json.dumps(r.get("env"), sort_keys=True))
    return dict(analysis_hash=hashlib.sha256((HERE / "analyze.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12],
                analysis_env=rb.environment(), record_versions=sorted(v for v in versions if v),
                record_envs=[json.loads(e) for e in sorted(envs)])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(rb.RESULTS / "eval"))
    ap.add_argument("--out", help="default: results, or results/diagnostic with --diagnostic")
    ap.add_argument("--tuning", default=str(rb.RESULTS / "tuning.json"))
    ap.add_argument("--diagnostic", action="store_true", help="accept incomplete records; no verdict is given")
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out or (rb.RESULTS / "diagnostic" if a.diagnostic else rb.RESULTS))
    tuning, tdir = json.loads(Path(a.tuning).read_text()), Path(a.tuning).parent / "tuning"
    problems = check_records(src, tuning) + check_tuning(tuning, tdir)
    if problems and not a.diagnostic:
        sys.exit("no verdicts: the records are not the planned evaluation (--diagnostic for a partial look)\n  "
                 + "\n  ".join(problems))
    out.mkdir(parents=True, exist_ok=True)
    mreps = m_point_reps(tdir)
    q1, cells = q12(src, tuning)
    q3o = q3(src, tuning)
    q5o, cert_v, km = q5(src, tuning, mreps)
    ctrl, p7 = pr7(src)
    verdicts = dict(
        Pr1=dict(pr_from_cells(cells.get("Pr1", []), "the U-statistic"), rate_fit=rate_fit(q1)),
        Pr2=dict(pr_from_cells(cells.get("Pr2", []), f"Chebyshev D={tuning['cheb_D']}")),
        Pr3=pr3(cert_v, src, tuning), Pr4=pr4(q5o), Pr5=pr5(q5o, km, tuning, mreps), Pr6=pr6(src), Pr7=p7,
        mode="diagnostic" if a.diagnostic else "final", integrity_problems=problems, source=str(src), tuning_version=tuning.get("version"), provenance=provenance(src))
    verdicts = clean(verdicts, a.diagnostic)
    for name, obj in (("q1.json", q1), ("q3.json", q3o), ("q4.json", q4(src)), ("q5.json", q5o), ("control.json", ctrl),
                      ("verdicts.json", verdicts)):
        (out / name).write_text(json.dumps(clean(obj, a.diagnostic), indent=1, allow_nan=False))
    return verdicts


if __name__ == "__main__":
    v = main()
    print(json.dumps({k: d.get("verdict") for k, d in v.items() if isinstance(d, dict)}, indent=1))
