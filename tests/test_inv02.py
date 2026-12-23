"""INV-02: soundness of the verifier on random networks and its three answers. No case of the fixed controls is used (indices from 1000)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "INV-02"))
import access  # noqa: E402
import controls as C  # noqa: E402
import f4 as F  # noqa: E402
import f4_learning as L  # noqa: E402
import rounding as R  # noqa: E402
import search as S  # noqa: E402
import verifier as V  # noqa: E402

A, B, G = ("x", 0), ("x", 1), ("x", 2)


@pytest.mark.parametrize("seed", range(6))
def test_bound_is_never_below_the_error_of_sampled_points(seed):
    rng = np.random.default_rng([seed, 1002])
    net = [(rng.normal(size=(a, b)), rng.normal(size=b)) for a, b in ((3, 8), (8, 6), (6, 1))]
    expr = ("-", ("*", ("+", A, float(rng.normal())), ("*", B, G)), ("*", 2.5, A))
    lo = rng.uniform(-1, .5, (20, 3))
    hi = lo + rng.uniform(.01, .8, (20, 3))
    side = rng.choice([-1, 0, 1], (20, 14), p=[.1, .8, .1]).astype(np.int8)
    known = np.tile(np.array([[-np.inf], [np.inf]]), (20, 1, 14))
    ub = np.min([V.bounds(net, expr, lo, hi, side, known, inner)[0] for inner in {i for i, _ in V.PLAN}], 0)
    seen = 0
    for i in range(20):
        x = rng.uniform(lo[i], hi[i], (4000, 3))
        z1 = x @ net[0][0] + net[0][1]
        z = np.hstack([z1, np.maximum(z1, 0) @ net[1][0] + net[1][1]])
        x = x[(z * side[i] >= 0).all(1)]            # only the part of the box where the fixed units are on their side
        if len(x):
            seen += 1
            assert abs(V.output(net, x) - V.values(expr, x)).max() <= ub[i]
    assert seen


@pytest.mark.parametrize("family, i", [("V1", 1000), ("V1", 1001), ("V3", 1000), ("V3", 1001), ("V4", 1000), ("V4", 1002)])
def test_known_answers(family, i):
    r = C.solve((family, i))
    assert r["status"] == r["right"] and r["sound"]


def test_no_budget_gives_undetermined_and_never_a_verdict():
    net, prog, dom, truth, eps = C.case("V3", 1001)
    r = V.verify(net, prog, dom, eps, seconds=0)
    assert r["status"] == "undetermined" and r["bound"] >= truth


def test_program_with_two_conditions_is_split_into_the_right_boxes():
    prog = ("if", [(0, ">", 0.0), (1, "<=", .5)], 1.0, 2.0)
    parts = V.cells(prog, -np.ones(2), np.ones(2))
    assert sorted(np.prod(b - a) * e for a, b, e in parts) == [.5 * 2, 1.5, 2 * 2]


def test_largest_error_at_the_edge_of_an_if_is_found_at_once():
    net = [(np.eye(1), np.zeros(1)), (np.zeros((1, 1)), np.zeros(1))]             # N = 0; the program is 1 - x for x > 0, largest at the open edge
    prog = ("if", [(0, "<=", 0.0)], ("*", 0.1, ("x", 0)), ("-", 1.0, ("x", 0)))
    r = V.verify(net, prog, [(-np.ones(1), np.ones(1))], 0.99)
    assert r["status"] == "counterexample" and r["boxes"] < 10


def test_underflow_does_not_give_a_false_certificate():
    net = [(np.zeros((2, 1)), np.zeros(1)), (np.zeros((1, 1)), np.zeros(1))]      # N = 0 and the product is about 1e-400, which is 0 in floats
    r = V.verify(net, ("*", A, B), [(np.full(2, 1e-200), np.full(2, 2e-200))], 0.0, seconds=.5)
    assert r["status"] != "certified"


@pytest.mark.parametrize("weight, constant", [(np.nan, 1.0), (1e13, 1.0), (1.0, float("inf"))])
def test_numbers_outside_the_proof_are_refused(weight, constant):
    net = [(np.full((1, 1), weight), np.zeros(1)), (np.ones((1, 1)), np.zeros(1))]
    with pytest.raises(ValueError):
        V.verify(net, constant, [(-np.ones(1), np.ones(1))], 1.0)


ZERO, CUBE = [(np.zeros((2, 1)), np.zeros(1)), (np.zeros((1, 1)), np.zeros(1))], [(-np.ones(2), np.ones(2))]


@pytest.mark.parametrize("net, prog, domain", [
    (ZERO, ("if", [(0, ">=", 0.0)], 1.0, 0.0), CUBE),                            # was read as <=
    (ZERO, ("/", A, 4.0), CUBE),                                                 # was read as a product
    (ZERO, ("+", ("if", [(0, ">", 0.0)], 1.0, 0.0), 0.0), CUBE),
    (ZERO, ("x", -1), CUBE), (ZERO, ("x", 2), CUBE),
    (ZERO, 0.0, []), (ZERO, 0.0, [(np.ones(2), -np.ones(2))]), (ZERO, 0.0, [(-np.ones(3), np.ones(3))]),
    ([(W.astype(np.float32), b) for W, b in ZERO], 0.0, CUBE),
    ([(W.astype(np.int64), b) for W, b in ZERO], 0.0, CUBE),
    (ZERO[:1] * 11, 0.0, CUBE)])
def test_what_is_not_covered_by_the_proof_is_refused(net, prog, domain):
    with pytest.raises(ValueError):
        V.verify(net, prog, domain, 100.0)


def test_margin_covers_the_rounding():
    assert R.run(1000)["largest_share"] < .25


RARE = ("if", [(0, ">", .4), (2, "<=", -.3)], ("*", A, B), ("+", A, B))


def test_search_finds_a_conjunction_and_abstains_on_noise():
    rng = np.random.default_rng(1003)
    x, new = rng.uniform(-1, 1, (2, 3000, 3))
    exprs, lo, hi = S.library(3, 1, rng), -np.ones(3), np.ones(3)
    found = S.from_failures(S.Fits(exprs, x, S.value(RARE, x), .01), lo, hi)
    assert len(found[1]) == 2 and np.mean(abs(S.value(found, new) - S.value(RARE, new)) > 1e-9) < .02
    noise = S.Fits(exprs, x, rng.normal(size=3000), .01)
    assert S.from_failures(noise, lo, hi) is None and S.from_folds([(0, 0.0)])(noise, lo, hi) is None


def test_folds_are_read_from_the_first_layer():
    net = [(np.array([[2., 0], [0, 0], [.1, -1]]), np.array([-1., .2])), (np.ones((2, 1)), np.zeros(1))]
    assert S.folds(net, -np.ones(3), np.ones(3)) == [(0, .5), (2, .2)]


@pytest.mark.parametrize("method", "BDE")
def test_methods_certify_an_exact_network(method):
    r = S.discover([(np.array([[1., -1], [0, 0]]), np.zeros(2)), (np.ones((2, 1)), np.zeros(1))], [(-np.ones(2), np.ones(2))], .01, method, 0)   # |x0| = if x0 > 0 then x0 else -x0
    assert r["reason"] == "certified"


@pytest.mark.parametrize("k", (2, 4, 6))
def test_rare_branch_task_has_the_declared_domain(k):
    prog, domain, keys = F.task(k, 1000)
    rng = np.random.default_rng(1004)
    for x in (F.batch(rng, keys, 3000), S.sample(domain, 3000, rng)):
        homes = np.sum([((x >= lo) & (x <= hi)).all(1) for lo, hi in domain], 0)
        assert (homes == 1).all()
    v = S.sample(domain[1:], 3000, rng)[:, keys]
    assert (v <= F.OUT).any(1).all()
    assert len(prog[1]) == k and not set(keys) & {prog[2][1][1], prog[2][2][1]}


@pytest.mark.parametrize("k, seed", [(2, 1000), (4, 1001), (6, 1002)])
def test_the_rare_branch_can_be_represented(k, seed):
    prog, domain, keys = F.task(k, seed)
    net = L.built(prog, keys, 32, np.random.default_rng(0))
    assert max(F.largest_error(net, prog, [q], np.random.default_rng(1)) for q in domain) < .1


def test_moving_points_to_the_edges_keeps_their_side_and_the_domain():
    _, domain, keys = F.task(4, 1000)
    rng = np.random.default_rng(0)
    x = F.batch(rng, keys, 3000)
    y = L.to_edges(x, keys, rng)
    inside = lambda z: (z[:, keys] >= F.IN).all(1)
    assert (inside(x) == inside(y)).all() and (x != y).any()
    assert np.any([((y >= lo) & (y <= hi)).all(1) for lo, hi in domain], 0).all()


def test_training_with_counterexamples_of_the_verifier_runs():
    r = L.certify(("verifier", 2, 1000), steps=300, rounds=2, extra=100, short=1.0, long=1.0)
    assert [q["status"] for q in r["rounds"]] == ["counterexample"] * 2 and r["true_program"]["status"] == "counterexample"


def test_gradient_from_the_weights_is_the_one_estimated_with_questions():
    rng = np.random.default_rng(3)
    net = [(rng.normal(size=(a, b)), rng.normal(size=b)) for a, b in ((4, 9), (9, 7), (7, 1))]
    x, e = rng.uniform(-1, 1, (50, 4)), 1e-6
    g = np.stack([(V.output(net, x + e * v) - V.output(net, x - e * v)) / (2 * e) for v in np.eye(4)], 1)
    assert np.median(abs(access.slope(net, lambda z: 0, x) - g).max(1)) < 1e-6


@pytest.mark.parametrize("method", access.METHODS + ("uniform",))
def test_every_level_of_access_finds_an_easy_branch_and_reports_a_checked_point(method):
    prog, domain, keys = F.task(2, 1000)
    net, cube = L.built(prog, keys, 32, np.random.default_rng(0)), [(-np.ones(10), np.ones(10))]
    r = access.refute(method, net, prog[3], cube, 1.0, 10.0, 0)
    assert r["found"] and V.exact_error(net, prog[3], r["x"]) > 1
    assert not access.refute(method, net, prog, domain, 0.2, 1.0, 0)["found"]


@pytest.mark.parametrize("k", (2, 8))
def test_the_hidden_window_is_exact_outside_and_its_samples_are_on_the_right_side(k):
    prog, keys, c = access.window(k, 5)
    net, rng = access.window_built(prog, keys, c, np.random.default_rng(0)), np.random.default_rng(1)
    x = access.window_batch(keys, c)(None, 0, 30000, rng)
    far = abs(x[:, keys] - c)
    assert (far[:10000] <= access.NEAR + 1e-9).all() and (far[10000:20000] >= access.FAR - 1e-9).any(1).all()
    assert ((far <= access.NEAR + 1e-9).all(1) | (far >= access.FAR - 1e-9).any(1)).all()
    assert abs(access.V.output(net, x) - access.S.value(prog, x)).max() < 1 / 16 + 1e-6


def test_a_function_of_the_middle_step_expands_to_the_same_function_and_a_fit_finds_it():
    import middle_step as M
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (300, 3))
    for _ in range(20):
        u, y = M.function(rng, 3, 3, 3)
        times, outside = M.inside(y, u)
        assert times > 1 or outside & M.inside(u, None)[1]
        assert np.allclose(sum(c * np.prod(x ** np.array(k), 1) for k, c in M.expand(y, 3).items()), V.values(y, x))
    y = ("*", ("+", ("*", ("x", 0), ("x", 1)), ("x", 2)), ("-", ("x", 0), ("x", 2)))
    degree, powers, c = M.fit(lambda q: V.values(y, q), 3, rng, 4.)
    assert degree <= 3 and abs(M.basis(x, powers, degree) @ c - V.values(y, x)).max() < .2
