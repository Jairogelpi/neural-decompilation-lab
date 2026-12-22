"""INV-01.05: conventions, scores and decision rules. No evaluation seed (≥ 2000) of Phase A is used."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

D = Path(__file__).resolve().parents[1] / "research" / "INV-01.05"
sys.path.insert(0, str(D))
import analyze as an  # noqa: E402
import methods as m  # noqa: E402
import phase_b_spec as spec  # noqa: E402
import run_phase_a as ra  # noqa: E402
from ndl.walsh import fwht  # noqa: E402


def test_design_signs_match_the_exact_transform_at_orders_1_2_3():
    n, rng = 6, np.random.default_rng(500)
    X = (np.arange(2 ** n)[:, None] >> np.arange(n) & 1)
    v = rng.normal(size=2 ** n)
    exact = fwht(v)[[sum(1 << i for i in S) for S in m.low_sets(n, 3)]]
    np.testing.assert_allclose(m.design(X, 3).T @ v / 2 ** n, exact, atol=1e-12)


def test_and_gate_coefficients():
    f = m.planted(ra.CELLS["and5"], 0)
    X = np.random.default_rng(500).integers(0, 2, (4000, 32))
    X[:50] = 1
    on = X[:, list(f.supports[-1])].all(1)
    np.testing.assert_allclose(f(X), on.astype(float), atol=1e-12)


def test_every_target_is_above_tau_and_dense_terms_are_below():
    for name, cfg in ra.CELLS.items():
        t = m.truth(m.planted(cfg, 0))
        assert all(abs(c) >= 0.024 for S, c in t.items() if 1 <= len(S) <= 3), name
        if cfg["dense"]:
            assert all(abs(c) < m.TAU for S, c in t.items() if len(S) >= 4)


def test_zero_estimator_scores():
    s = m.score({}, m.truth(m.planted(ra.CELLS["centre"], 0)), (1, 2, 3))
    assert all(m.nrmse(r) == 1 and m.f1(r["tau"]["tp"], r["tau"]["reported"], r["relevant"]) == 0 for r in s.values())


def test_lasso_recovers_a_noiseless_low_order_function():
    recs = ra.run(("tail_0", 0, "lasso2", 1344))
    assert an.f1_of(recs[0], 2) == 1


def test_spex_positive_control_and_repeatability():
    pytest.importorskip("sparse_transform")
    f = m.planted(ra.CELLS["centre"], 0)
    a, b = (m.spex(f, 32, (3, 4), 0) for _ in range(2))
    assert a == b
    assert [x[1] for x in a.values()] == [672, 1344] and all(x[3] is None for x in a.values())
    est, true = a[4][0], m.truth(f)
    assert all(abs(est.get(S, 0) - c) < 1e-3 for S, c in true.items())             # peeling leaves ~1e-5; includes the signs of orders 1-3


def test_vendored_spex_file_is_the_original():
    body = (D / "third_party" / "spex_support_recovery.py").read_bytes().replace(b"\r\n", b"\n").split(b"\n", 3)[3]
    assert hashlib.sha1(b"blob %d\0" % len(body) + body).hexdigest() == "e614a4730593d9db96c286afe6fdb59493bda834"


def test_m90_needs_every_larger_budget():
    ok = np.ones((10, 4)); ok[:2, 1] = 0
    assert an.m90(ok, [1, 2, 4, 8]) == 4
    ok[:2, 3] = 0
    assert math.isinf(an.m90(ok, [1, 2, 4, 8]))


def test_censored_ratios_and_intervals():
    inf = math.inf
    assert an.ratio(2, 4, 8) == (0.5, 0.5)
    assert an.ratio(inf, 4, 8) == (2, inf) and an.ratio(4, inf, 8) == (0, 0.5) and an.ratio(inf, inf, 8) == (0, inf)
    assert an.interval([(0, inf)] * 100) == (0, inf) and an.interval([0.5] * 100) == (0.5, 0.5)


def test_censoring_alone_never_confirms():
    """Audit finding 1. SPEX never succeeds and LASSO only at the largest budget: the ratio is only known to be below 1."""
    v = an.verdicts_a(_recs(lambda cell, method, M: method == "lasso2" and M >= 10000))
    assert v["Pr1"]["cells"]["centre"]["ratio_bounds"] == (0, 1) and v["Pr1"]["verdict"] == "inconclusive"
    # SPEX needs the largest budget at the centre and more than that in the dense cell: growth is only known to be above 1
    v = an.verdicts_a(_recs(lambda cell, method, M: M >= (200 if method == "lasso2" else 10000) and (method, cell) != ("spex", "dense")))
    assert v["Pr3"]["spex"]["growth_bounds"][0] == 1 and v["Pr3"]["verdict"] == "inconclusive"


def test_censoring_still_decides_when_the_bound_is_enough():
    v = an.verdicts_a(_recs(lambda cell, method, M: method == "lasso2" and M >= 200))
    assert v["Pr1"]["verdict"] == "confirmed"
    v = an.verdicts_a(_recs(lambda cell, method, M: method == "spex"))
    assert v["Pr1"]["verdict"] == "refuted"


def _tables(folder):
    rng = np.random.default_rng(500)
    base = rng.normal(size=(4096, 512)).astype(np.float32)
    for arm, (heads, _, _) in spec.ARMS.items():
        np.savez(folder / f"{arm}.npz", values=base, mean=base.mean(1, dtype=np.float64), heads=np.array(heads),
                 lengths=np.repeat([13, 15], 256), texts=np.array([f"p{i}" for i in range(512)]))
        side = dict(arm=arm, version=spec.version(), commit="c", dirty=False, authors_commit=spec.AUTHORS_COMMIT, gpt2_revision=spec.GPT2_REVISION,
                    configs=4096, sha256=hashlib.sha256((folder / f"{arm}.npz").read_bytes()).hexdigest(), reference_mean=float(base[-1].mean(dtype=np.float64)))
        (folder / f"{arm}.json").write_text(json.dumps(side))


def test_tables_need_matching_provenance(tmp_path):
    """Audit finding 2."""
    _tables(tmp_path)
    assert all(spec.table_problems(tmp_path, a, "c") == [] for a in spec.ARMS)
    assert "commit" in spec.table_problems(tmp_path, "B2", "other")[0]
    for key, value in dict(version="x", dirty=True, gpt2_revision="x", configs=64, reference_mean=9.0).items():
        side = json.loads((tmp_path / "B2.json").read_text())
        (tmp_path / "B4.json").write_text(json.dumps(dict(side, arm="B4", sha256=hashlib.sha256((tmp_path / "B4.npz").read_bytes()).hexdigest(), **{key: value})))
        assert len(spec.table_problems(tmp_path, "B4", "c")) == 1, key
    with open(tmp_path / "B3.npz", "ab") as fh:
        fh.write(b"0")
    assert "sha256" in spec.table_problems(tmp_path, "B3", "c")[0]
    (tmp_path / "B1.json").unlink()
    assert "missing" in spec.table_problems(tmp_path, "B1", "c")[0]


def test_arms_must_share_prompts_and_agree_without_padding(tmp_path):
    _tables(tmp_path)
    t = {a: dict(np.load(tmp_path / f"{a}.npz")) for a in spec.ARMS}
    assert spec.cross_problems(t) == []
    t["B5"]["values"] = t["B5"]["values"].copy(); t["B5"]["values"][:, :256] += 1       # padded prompts may differ
    assert spec.cross_problems(t) == []
    t["B5"]["values"][7, 400] += 1
    assert len(spec.cross_problems(t)) == 1
    t["B2"]["texts"] = t["B2"]["texts"][::-1]
    assert "prompts" in spec.cross_problems(t)[0]


def test_budget_is_reserved_before_submitting():
    """Audit finding 3."""
    pytest.importorskip("modal")
    import modal_phase_a as mp
    assert mp.admitted(0, 9999) == 120 and mp.admitted(0, 7) == 7
    for spent in (0, 1e5, 143_000, 144_000, 2e5):
        k = mp.admitted(spent, 9999)
        assert k == 0 or spent + k * mp.FIT_TIMEOUT_S <= mp.CPU_LIMIT_H * 3600
    assert mp.admitted(143_000, 9999) == 0


def _recs(success, err_spex=0.1, err_lasso=0.4):
    """Synthetic records: success(cell, method, M) decides whether pairs are recovered."""
    out = []
    for cell in ("centre", "n64", "n128", "dense"):
        bs = ra.budgets(ra.CELLS[cell]["n"])
        for seed in range(20):
            for method, Ms, e in (("spex", bs[3:], err_spex), ("lasso2", bs, err_lasso)):
                for M in Ms:
                    k = 5 if success(cell, method, M) else 0
                    row = dict(tau=dict(tp=k, reported=k), raw=dict(tp=k, reported=k), relevant=5, err2=e * e, norm2=1.0)
                    out.append(dict(cell=cell, seed=seed, method=method, M=M, scores={"2": row}))
    return out


def test_verdicts_confirm_and_refute():
    def yes(cell, method, M):
        return M >= (200 if method == "lasso2" else 2000 if cell == "dense" else 600)
    v = an.verdicts_a(_recs(yes))
    assert [v[k]["verdict"] for k in ("Pr1", "Pr2", "Pr3")] == ["confirmed"] * 3

    def no(cell, method, M):
        return M >= (600 if method == "spex" else 5000 if cell == "dense" else 600)
    v = an.verdicts_a(_recs(no, 0.4, 0.4))
    assert [v[k]["verdict"] for k in ("Pr1", "Pr2", "Pr3")] == ["refuted"] * 3
    v = an.verdicts_a(_recs(lambda *_: False))
    assert v["Pr1"]["verdict"] == "inconclusive" and v["Pr3"]["verdict"] == "inconclusive"


def test_phase_b_on_a_known_table():
    rng = np.random.default_rng(500)
    c = np.zeros(2 ** 12); c[0] = 3; c[an.INDEX] = rng.normal(size=78) * np.r_[np.ones(12), 0.1 * np.ones(66)]
    from ndl.walsh import ifwht
    v = ifwht(c)
    _, e = an.spectrum(v)
    assert abs(e[:2].sum() - 1) < 1e-9
    i = rng.permutation(4096)[:624]
    s = an.scores_b(m.ols(m.design(an.CONFIGS[i], 2), v[i]), c[an.INDEX])
    assert s["r_pairs"] > 1 - 1e-9 and s["nrmse_pairs"] < 1e-9 and s["sign_top10"] == 1
