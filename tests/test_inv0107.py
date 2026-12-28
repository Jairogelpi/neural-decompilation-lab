"""INV-01.07: hand-built mechanisms, code checks of the method and of the score. No evaluation seed."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "INV-01.07"))
sys.path.append(str(Path(__file__).resolve().parents[1] / "research" / "INV-02"))  # verifier
import common as C  # noqa: E402
import directions as D  # noqa: E402
import method as M  # noqa: E402
import nets as N  # noqa: E402
import shares  # noqa: E402
import shares_h1 as H  # noqa: E402
import stored as S  # noqa: E402

OPS = ("a+b", "a*b")
X = N.inputs(np.random.default_rng(0), 1000)


@pytest.mark.parametrize("kind", ["K1", "K2", "K3", "K4", "K5", "K6"])
def test_hand_built_networks_compute_the_task(kind):
    net = N.hand_built(kind)[0]
    assert N.rmse(net, "T1") < 0.01
    assert M.find_ops(net, X) == OPS


@pytest.mark.parametrize("layer, form", [(0, "select"), (1, "gated")])
def test_true_labels_of_k1_predict_every_interchange_only_with_the_true_form(layer, form):
    net, truth = N.hand_built("K1")
    s = {f: v["balanced"] for f, v in M.battery(net, layer, np.array(truth[layer]), OPS, np.random.default_rng(1)).items()}
    assert s[form] > 0.99 and s["opaque"] == 0.5
    assert all(v < 0.7 for f, v in s.items() if f != form)


def test_k3_hides_the_second_layer_of_k1_behind_a_rotation():
    net, k1 = N.hand_built("K3")[0], N.hand_built("K1")[0]
    Q, bias = net[2]
    np.testing.assert_allclose((N.hidden(net, X)[2] - bias) @ Q.T, N.hidden(k1, X)[1], atol=1e-9)


def test_units_of_the_last_hidden_layer_never_interact():
    net = N.init(np.random.default_rng(2))
    h = N.hidden(net, X)[1]
    assert M.pair_energy(net, 1, h, X[:, 2] > 0, np.zeros(N.WIDTH)).max() < 1e-20


def test_score_separates_changed_and_unchanged_by_the_network_not_by_the_program():
    base, actual = np.zeros(4), np.array([1.0, 1.0, 0.0, 0.1])
    assert M.score(base, actual, base) == dict(balanced=0.5, changed=0.0, unchanged=1.0, share_changed=0.5, nrmse=1.0)
    assert M.score(base, actual, np.ones(4))["balanced"] == 0.5   # always predicting a change does not help either


def test_training_reduces_the_error():
    assert N.rmse(N.train("T1", 999, steps=600), "T1") < 0.3


def test_replacing_units_by_their_maximum_finds_both_gate_units_of_k1():
    net = N.hand_built("K1")[0]
    assert [i for i, t in enumerate(M.labels(net, 0, X, "pairs")[0]) if t == "gate"] == [0]
    assert [i for i, t in enumerate(M.labels(net, 0, X, "pairs+max")[0]) if t == "gate"] == [0, 1]


@pytest.mark.parametrize("name", D.RIVALS)
def test_rival_programs_give_the_right_output_with_branches_that_differ(name):
    net = N.hand_built("K1")[0]
    for ops, y in ((OPS, N.target("T1", X)), (None, N.output(net, X))):
        v = D.program(net, ops, name)(X)
        np.testing.assert_allclose(M.readout("select", v), y)
        assert np.std(v["f1"] - v["f0"]) > 0.3


def test_gradient_through_the_rest_of_the_network():
    net, rng = N.init(np.random.default_rng(3)), np.random.default_rng(4)
    h, d = N.hidden(net, X)[0], 1e-6 * rng.normal(size=(len(X), N.WIDTH))
    g = D.tail_grad(net, 0, h)[1](np.ones(len(X)))
    assert np.isclose((g * d).sum(), (N.tail(net, 0, h + d) - N.tail(net, 0, h - d)).sum() / 2, rtol=1e-4)


def test_directions_hidden_by_a_rotation_are_learned_and_predict_new_pairs():
    net = N.hand_built("K3")[0]
    prog = D.program(net, OPS)
    R, _ = D.learn(net, 2, "gated", prog, 1, np.random.default_rng(5), starts=1, steps=1000)
    np.testing.assert_allclose(R.T @ R, np.eye(2), atol=1e-9)
    s = D.test(net, 2, "gated", prog, R, 1, np.random.default_rng(6))
    assert s["single"]["balanced"] > 0.95 and s["pair"]["balanced"] > 0.95


def test_a_linear_reader_cannot_tell_the_gated_classes_apart():
    """Why the controls of revision 3 fail: the three classes are the same regression of the output."""
    net, h = N.hand_built("K4")[0], np.random.default_rng(7).normal(size=(50, N.WIDTH))
    prog = D.program(net, OPS)
    a, b, c = (C.reader(net, 1, C.CLASSES[k], prog, np.random.default_rng(8), 2000)(h) for k in ("gated", "correct0", "correct1"))
    np.testing.assert_allclose(a, b, atol=1e-9)
    np.testing.assert_allclose(a, c, atol=1e-9)


def known_blocks():
    """Directions of the unused product and of the condition in layer 1 of K1, read from its weights."""
    W2 = N.hand_built("K1")[0][1][0]
    U, G = W2[:, 2].copy(), np.zeros(N.WIDTH)
    U[:2], G[:2] = 0, (1, -1)
    return np.stack([U / np.linalg.norm(U), G / np.linalg.norm(G)], 1)


def test_two_step_interchange_recovers_the_unused_branch_of_k1_only_with_the_right_content():
    net, R = N.hand_built("K1")[0], known_blocks()
    assert S.test(net, 0, 1, "right", R, 1, np.random.default_rng(9))["score"] > 0.99
    assert S.test(net, 0, 1, "max", R, 1, np.random.default_rng(9))["score"] < 0.5


def test_two_blocks_never_interact_in_a_last_hidden_layer():
    """Why the question of revision 4 cannot be asked there."""
    net, rng = N.init(np.random.default_rng(10)), np.random.default_rng(11)
    R = D.retract(rng.normal(size=(N.WIDTH, 8)))
    h, hs, ht = (N.hidden(net, N.inputs(rng, 500))[1] for _ in range(3))
    u, g = (hs - h) @ R[:, :4] @ R[:, :4].T, (ht - h) @ R[:, 4:] @ R[:, 4:].T
    np.testing.assert_allclose(N.tail(net, 1, h + u + g) - N.tail(net, 1, h + u) - N.tail(net, 1, h + g) + N.tail(net, 1, h), 0, atol=1e-9)


def test_k5_and_k6_switch_off_one_branch_while_it_is_unused():
    rng = np.random.default_rng(12)
    for kind, sign, units in (("K5", 1, slice(2, 4)), ("K6", -1, slice(0, 2))):
        net = N.hand_built(kind)[0]
        assert N.hidden(net, S.side(rng, 500, sign))[1][:, units].max() < 1e-9
        assert N.hidden(net, S.side(rng, 500, -sign))[1][:, units].max() > 0.5


def test_the_share_bound_is_below_the_error_of_every_group_and_reaches_a_known_one():
    rng = np.random.default_rng(5)
    M_, y = rng.normal(size=(60, 6)), rng.normal(size=60)
    bound = shares.fit(M_, y, 0, 1)
    for bits in range(64):
        r = M_[:, [j for j in range(6) if bits >> j & 1]].sum(1) - y
        assert bound <= np.ptp(r) / 2 + 1e-7                        # the best constant leaves half of the range
    assert shares.fit(M_, M_[:, [0, 3]].sum(1) + 2, 0, 1) < 1e-7


@pytest.mark.parametrize("arm, i", [("main", 1000), ("main", 1001), ("main", 1002), ("pairs32", 1000), ("rotated", 1002)])
def test_the_networks_of_h1_compute_their_function_and_hold_their_mechanism(arm, i, monkeypatch):
    monkeypatch.setattr(H, "NOISE", 0.0)
    net, truth, f1, f0 = H.build(arm, i)
    error, bound = H.analyse(net, f1, f0)
    assert f1 != f0 and truth == "ABC"[i % 3] and error < 0.04      # a * b is interpolated: 1/64
    assert arm == "rotated" or bound[truth] < 0.04


# ---------------------------------------------------------------- H4: order of the computation

import order  # noqa: E402


def test_moves_keep_the_output_and_each_order_computes_it():
    rng = np.random.default_rng(0)
    for m in order.MOVES:
        p, q = order.pairs(rng, m, 500)
        assert abs(order.target(p) - order.target(q)).max() < 1e-12 and abs(p - q).max(1).min() > 0
    x = order.inputs(rng, 5000)
    for t in "ABC":
        net = order.plain(t, rng)
        net = [(*q, np.eye(len(q[1]))) for q in net[:-1]] + net[-1:]
        assert abs(order.forward(net, x)[2] - order.target(x)).max() < .02


def test_gradients_of_every_layer():
    net, _ = order.build("both", 1000)
    x, e = order.inputs(np.random.default_rng(1), 40), 1e-6
    for l, g in enumerate(order.gradients(net, x)):
        h, v = order.forward(net, x)[0][l], np.random.default_rng(2).normal(size=g.shape[1])
        tail = net[l + 1:]
        out = lambda z: order.forward(tail, z)[2]
        assert np.median(abs((out(h + e * v) - out(h - e * v)) / (2 * e) - g @ v)) < 1e-4


@pytest.mark.parametrize("kind", ("step", "gradient"))
def test_the_fingerprint_ignores_coordinates_and_exact_pairs(kind):
    rng = np.random.default_rng(3)
    net = order.plain("A", rng)
    full = lambda n: [(W, b, np.eye(len(b))) for W, b in n[:-1]] + [n[-1]]
    base, more = order.fingerprint(full(net), kind), order.fingerprint(full(order.with_pairs(net, 64, rng)), kind)
    R = [rng.normal(size=(len(b), len(b))) for _, b in net[:-1]]
    turned = [(W if l == 0 else np.linalg.inv(R[l - 1]) @ W, b, R[l]) for l, (W, b) in enumerate(net[:-1])] + [(np.linalg.inv(R[-1]) @ net[-1][0], net[-1][1])]
    for other in (more, order.fingerprint(turned, kind)):
        assert max(abs(p[m] - q[m]) for p, q in zip(base, other) for m in order.MOVES) < 1e-6


def test_folded_units_do_not_change_the_output():
    net = order.plain("B", np.random.default_rng(4))
    full = lambda n: [(W, b, np.eye(len(b))) for W, b in n[:-1]] + [n[-1]]
    x = order.inputs(np.random.default_rng(5), 2000)
    assert abs(order.forward(full(net), x)[2] - order.forward(full(order.folded(net)), x)[2]).max() < 1e-9


def test_in_the_last_layer_a_becomes_b_with_a_pair_and_a_change_of_coordinates():
    """INVARIANCE.md, section 2, with numbers: H1 keeps A and refutes B before, and the opposite after, for the same output."""
    x = shares.points(np.random.default_rng(12))
    a, b, g = x[:, 0], x[:, 1], (x[:, 2] > 0) * 1.
    f1, f0 = a + b, a - b
    p, q, p2, q2 = g * f1, (1 - g) * f0, f0, g * (f1 - f0)
    h = np.stack([p, q, p2, p2], 1)                                 # the parts of A, and the pair with weights 1 and -1
    w = np.array([1., 1, 1, -1])
    R = np.array([[1, 1, 0, -1], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 1, -1.]])
    h2, w2 = h @ R.T, np.linalg.inv(R).T @ w
    assert abs(np.linalg.det(R)) > .5 and np.allclose(h2 @ w2, h @ w) and np.allclose(w2, [1, 1, 0, 0]) and np.allclose(h2[:, 0], q2)
    fit = lambda k, z: shares.fit(k, z, 0, 1)
    start, end = h[:, :2] * w[:2], h2[:, :2] * w2[:2]
    assert fit(start, p) < 1e-6 < .2 < fit(start, p2) and fit(end, p2) < 1e-6 < .2 < fit(end, p)


import order_limits  # noqa: E402


@pytest.mark.parametrize("truth", "ABC")
def test_the_true_program_is_used_in_full_at_its_middle_step_and_the_others_are_not(truth):
    net = order.plain(truth, np.random.default_rng(6))
    net = [(*q, np.eye(len(q[1]))) for q in net[:-1]] + net[-1:]
    u = order_limits.use(net)[0 if truth == "B" else 1]
    assert u[truth] < .05 and min(v for p, v in u.items() if p != truth) > .5


def test_training_from_a_given_network_starts_there():
    net = order_limits.train(2, 8, 0, steps=3)
    same = order_limits.train(2, 8, 1, steps=1, lr=0, start=net)
    assert all(np.allclose(p, q) for a, b in zip(net, same) for p, q in zip(a, b))


import order_curved  # noqa: E402


def test_curved_redundancy_keeps_the_output_and_hides_what_was_forgotten():
    net = order_limits.train(4, 8, 0, steps=1)
    x = order.inputs(np.random.default_rng(0), 3000)
    more = order_curved.curve(net, 1., np.random.default_rng(1))
    assert np.allclose(order.forward(net, x)[2], order.forward(more, x)[2])
    d = lambda n: order.fingerprint(n)[1]["flip_b"]
    assert abs(d(net) - d(more)) > 1e-3


def test_two_networks_with_the_same_function_become_each_other():
    """H4_CURVED.md, section 1: side by side, the output can be taken from either one and no real input notices."""
    A, B = (order.plain(t, np.random.default_rng(7)) for t in "AC")
    both = [(np.hstack([A[0][0], B[0][0]]), np.append(A[0][1], B[0][1]))] + [(np.block([[p[0], np.zeros((len(p[0]), q[0].shape[1]))], [np.zeros((len(q[0]), p[0].shape[1])), q[0]]]), np.append(p[1], q[1])) for p, q in zip(A[1:-1], B[1:-1])]
    full = lambda last: [(W, b, np.eye(len(b))) for W, b in both] + [(last, np.zeros(1))]
    first, second = np.vstack([A[-1][0], 0 * B[-1][0]]), np.vstack([0 * A[-1][0], B[-1][0]])
    x = order.inputs(np.random.default_rng(8), 3000)
    assert abs(order.forward(full(first), x)[2] - order.forward(full(second), x)[2]).max() < .02
    one, other = (order.fingerprint(full(last))[1] for last in (first, second))
    assert one["flip_b"] < .05 < .5 < one["flip_a"] and other["flip_a"] < .05 < .5 < other["flip_b"]


def test_repair_leaves_a_true_program_alone():
    net = [(*q, np.eye(len(q[1]))) for q in order.plain("A", np.random.default_rng(9))[:-1]] + order.plain("A", np.random.default_rng(9))[-1:]
    r = order_curved.repair(net, 1, "A", 0, steps=20)
    assert r["shifted_before"] < .05 and r["moved"] < .05


import order_when  # noqa: E402


@pytest.mark.parametrize("program", "AB")
def test_the_shared_outputs_need_only_the_middle_step(program):
    rng, goal = np.random.default_rng(10), order_when.shared(program)
    for m in order.MOVES:
        p, q = order.pairs(rng, m, 300)
        assert np.allclose(goal(p), goal(q)) == (m in order.PROGRAMS[program])


def test_the_decoy_does_not_change_the_output():
    a, b = (order_limits.train(4, 8, s, steps=1) for s in (0, 1))
    x = order.inputs(np.random.default_rng(11), 500)
    assert np.allclose(order.forward(a, x)[2], order.forward(order_curved.beside(a, b), x)[2])


def test_an_order_is_found_only_if_the_other_changes_are_clearly_kept():
    f = lambda *v: dict(zip(order.MOVES, v))
    end = f(0, 0, 0, 0)
    assert order_when.order_found(dict(worst=[f(1.4, 1.3, .06, .05), end])) == "B"
    assert order_when.order_found(dict(worst=[f(.05, 1.3, 1.2, .4), end])) == "A"
    assert order_when.order_found(dict(worst=[f(.05, .05, .03, .15), end])) is None and order_when.order_found(dict(worst=[f(1, 1, 1, .4), f(1, 1, .01, .01)])) is None


def test_cost_changes_keep_y_and_only_join_bc_first_keeps_few_values():
    import order_cost as K
    rng = np.random.default_rng(0)
    for c in K.CHANGES:
        x, x2 = K.pairs(rng, c, 200)
        assert len(x) == 200 and np.allclose(K.goal(x), K.goal(x2))
        joined = {j: x[:, "abc".index(j[0])] * x[:, "abc".index(j[1])] - x2[:, "abc".index(j[0])] * x2[:, "abc".index(j[1])] for j in K.JOINS}
        assert [j for j in K.JOINS if np.allclose(joined[j], 0)] == [c[-2:]]
    x, q = K.cheap(rng, 4000), K.independent(rng, 4000)
    assert len(np.unique(np.round(x[:, 1] * x[:, 2], 9))) == 4 < len(np.unique(np.round(q[:, 1] * q[:, 2], 9)))


def test_only_the_true_program_can_replace_the_first_layers():
    import order_cost as K
    for truth in "ABC":
        s = K.swap(order_limits.O.build("base", {"A": 0, "B": 1, "C": 2}[truth])[0], n=100)
        best = min(s[:-1], key=lambda r: r[truth])                # in the last layer only y is read, and every program can replace it
        assert best[truth] < .05 and all(best[p] > .1 for p in "ABCy" if p != truth), (truth, s)


def test_each_pair_sees_a_program_that_is_followed_only_in_part():
    import order_why as Y
    rng = np.random.default_rng(0)
    net, z = order.build("base", 1)[0], order.inputs(rng, 100)                       # B
    x, x2 = order.pairs(rng, "flip_ab", 200)
    y, y2 = order.pairs(rng, "flip_a", 200)
    d, e = Y.each_pair(net, 0, x, x2, z), Y.each_pair(net, 0, y, y2, z)
    assert d.max() < .1 < np.median(e)
    mixed = Y.each_pair(net, 0, np.vstack([x[:120], y[:80]]), np.vstack([x2[:120], y2[:80]]), z)
    assert np.median(mixed) < .1 and (mixed > .1).mean() > .2                      # the median hides the 40 %


def test_regions_are_found_without_being_told():
    import order_regions as R
    rng = np.random.default_rng(0)
    x, x2 = R.points(rng, 600)
    assert all(np.allclose(order.target(x), order.target(q)) for q in x2.values())
    label = np.where((x[:, 0] > 0) == (x[:, 2] > 0), 12, 0)                           # two questions at once: no single one helps
    leaves = R.leaves(R.best_tree(x, label, 2), x)
    assert np.mean(sum(on * (label == k) for _, on, k in leaves)) > .95
    one = R.best_tree(x, np.where(x[:, 2] > 0, 12, 0), 2)
    assert R.leaves(one, x) and np.mean(sum(on * (np.where(x[:, 2] > 0, 12, 0) == k) for _, on, k in R.leaves(one, x))) > .95


@pytest.mark.parametrize("i, truth", [pytest.param(0, "A", marks=pytest.mark.xfail(strict=True, reason="known defect: it invents regions, see H4_REGIONS.md")), (1, "B"), (2, "C")])
def test_regions_give_one_region_and_its_program_when_the_order_is_the_same_everywhere(i, truth):
    import order_regions as R
    layers = R.regions(order.build("base", i)[0], n=300)
    assert any(r["depth"] == 0 and r["regions"][0]["program"] == truth for r in layers)


def test_expressions_keep_one_of_each_and_become_programs():
    import extract as X
    x = order.inputs(np.random.default_rng(0), 300)
    names = [X.show(e) for e in X.expressions(x, 2, True)]
    assert len(set(names)) == len(names) and "(a + a)" not in names and {"a", "sign(c)", "(a * b)", "(a + b)"} <= set(names)
    e = ("*", ("*", ("x", 0), ("x", 1)), ("sign", ("x", 2)))
    p = X.program(e)
    import verifier
    assert np.allclose([verifier.run(p, q) for q in x], order.target(x)) and np.allclose(X.value(e, x), order.target(x))
    assert X.program(("sign", ("*", ("x", 0), ("x", 1)))) is None


def test_extraction_finds_the_middle_step_and_knows_when_two_sets_say_the_same(monkeypatch):
    import extract as X
    a, b, c = ("x", 0), ("x", 1), ("x", 2)
    s = ("sign", c)
    monkeypatch.setattr(X, "expressions", lambda v, ops, scale, real=X.expressions: [a, b, c, s, ("*", a, b), ("*", s, a), ("*", s, b)] if scale else real(v, 1, scale))
    monkeypatch.setattr(X, "CLOSE", .03)                                             # the hand-built networks have an error of up to 0.015 by themselves
    x = order.inputs(np.random.default_rng(1), 21000)
    small, turn = dict(seconds=1, bank=30000, tests=300), np.random.default_rng(2)
    for i, truth in enumerate("ABC"):
        net = order.build("base", i)[0]
        small["own_error"] = X.rms(order.forward(net, x)[2] - order.target(x))
        r = [q for q in X.extract(net, **small)["layers"] if q["why"] == "found"]
        assert r and X.same_knowledge(r[0]["parts"], order_limits.state(truth, x), x), (truth, r)
        assert np.allclose(X.value(X.join(("*", ("x", 0), ("x", 1)), r[0]["parts"]), x), order.target(x))
        l = r[0]["layer"] - 1                                                       # the same network with the layer rotated: same middle step, same readability
        W, k, R = net[l]
        Q = np.linalg.qr(turn.normal(size=(R.shape[1],) * 2))[0]
        turned = net[:l] + [(W, k, R @ Q), (Q.T @ net[l + 1][0], *net[l + 1][1:])] + net[l + 2:]
        q = X.extract(turned, **small)["layers"][l]
        assert q["middle"] == r[0]["middle"] and np.allclose([v for v, _ in q["readable"]], [v for v, _ in r[0]["readable"]], atol=1e-6)
    y = order.target(x)[:, None]
    assert X.same_knowledge([("*", a, b), s], np.hstack([y, np.sign(x[:, 2:])]), x)      # EXTRACT.md, section 1
    assert not X.same_knowledge([("*", a, b), s], y, x)


def test_cases_of_the_evaluation_and_its_reading():
    import extract as X
    x = order.inputs(np.random.default_rng(3), 500)
    a, b, c = x.T
    for name in X.FIRST:
        state, last = X.CASES[name]
        y = {"(": (a + b) * c, "a": a * b * c}.get(name[0], order.target(x)) if "aa" not in name and "a+b, a-b" not in name else a * a - b * b
        assert np.allclose(last(state(x))[:, 0], y), name
    good, bad = dict(why="found", right=True, status="certified"), dict(why="no set", right=False)
    row = lambda truth, layer, rival: dict(kind="case", truth=truth, layers=[bad, layer], rival=dict(right=rival, status="certified"))
    r = X.reading([row("x", good, False)] * 7 + [row("x", bad, True), row("trap: x", bad, False), row("trap: y", good, False)])
    assert (r["X1"], r["of"], r["X2"], r["traps"], r["X3"]["only_ours"], r["X3"]["only_rival"]) == (7, 8, 1, 2, 7, 1) and np.isclose(r["X3"]["p"], 9 / 256)


def test_new_functions_two_ways_give_the_same_and_the_second_reading():
    import extract as X
    x = order.inputs(np.random.default_rng(4), 500)
    a, b, c = x.T
    y = {"(a-b)s": (a - b) * np.sign(c), "aab": a * a * b, "(a-c)(b+c)": (a - c) * (b + c), "ab(b+c)": a * b * (b + c), "ab(a-b)": a * b * (a - b), "ab+c": a * b + c}
    for name, (state, last) in X.NEW.items():
        assert np.allclose(last(state(x))[:, 0], y[name.split(": ")[-1].split(",")[0]]), name
    good, bad = dict(why="found", right=True, status="certified"), dict(why="finished", right=False)
    row = lambda truth, layer, rival: dict(kind="case", truth=truth, layers=[bad, layer], rival=dict(right=rival))
    r = X.reading2([row("aab, aa first", good, False)] * 8 + [row("sum: ab+c", bad, False), row("trap: (a-b)s", bad, False), row("trap: (a-b)s", good, False)])
    assert (r["Y1"], r["of"], r["Y2"], r["others"], r["expected_answer"]) == (8, 8, 1, 3, 1) and np.isclose(r["Y3"]["p"], 1 / 256)


# ---------------------------------------------------------------- LIMITS_OF_USE.md: the claims, with numbers

def test_a_layer_and_what_is_read_linearly_from_it_give_the_same_numbers():
    rng = np.random.default_rng(0)
    u, V = rng.normal(size=(200, 5)), rng.normal(size=(5, 2))
    g = lambda q: np.sin(q[:, 0]) * q[:, 1] ** 2
    w = rng.normal(size=(300, 200))
    w[:, 0] += 1 - w.sum(1)                                                     # any combination with weights that add up to 1, not only means
    assert np.allclose(g(w @ u @ V), g(w @ (u @ V)))
    a, b, s = rng.uniform(-1, 1, 1000), rng.uniform(-1, 1, 1000), rng.choice([-1, 1], 1000)
    group = rng.integers(0, 20, 1000)
    m = lambda q: np.array([q[group == k].mean() for k in range(20)])
    assert np.allclose((m(a) - m(b)) * m(s), m(a - b) * m(s))                   # (a - b)·s: keeping a and b, or a - b


def test_acceptance_is_not_a_property_of_the_real_inputs_and_may_have_no_least_set():
    T = lambda u, v: (1 - u ** 2) * (1 - v ** 2)
    u, v = np.array([1, 1, -1, -1.]), np.array([1, -1, 1, -1.])
    assert not T(u, v).any()                                                    # for real inputs the output is always 0
    assert all(T(u[q].mean(), v[q].mean()) == 0 for q in (u > 0, u < 0, v > 0, v < 0))      # u is enough, and v is enough
    assert T(u.mean(), v.mean()) == 1                                           # what both know, nothing, is not


def test_the_loss_of_a_product_is_the_covariance_inside_each_group():
    rng = np.random.default_rng(1)
    u, v = rng.uniform(-1, 1, 5000), rng.uniform(-1, 1, 5000)
    assert np.isclose(u.mean() * v.mean() - (u * v).mean(), -np.cov(u, v, bias=True)[0, 1])


def test_flat_level_sets_hide_a_step_and_curved_ones_show_a_sum():
    a = np.linspace(-.5, 1, 50)
    b = .5 - a                                                                  # all with a + b = 0.5
    assert np.isclose(np.exp(a.mean() + b.mean()), np.exp(.5))
    assert np.log(np.exp(a).mean()) + np.log(np.exp(b).mean()) > .6
    s = np.array([1., -1])                                                      # y = 0.3 kept as (y, s) or as (a·b, s)
    assert np.isclose(np.array([.3, .3]).mean(), .3) and np.isclose((.3 * s).mean() * s.mean(), 0)
    t, p, y = np.array([.2, .7]), np.array([.2, .7]), .5                        # a·b + c = y is flat along a fixed and along b fixed
    assert np.isclose(.4 * t.mean() + (y - .4 * t).mean(), y) and np.isclose(p.mean() * -.3 + (y + .3 * p).mean(), y)


def test_a_layer_may_be_finished_and_the_next_one_not():
    k = np.linspace(-1, 1, 101)
    T2 = lambda y, p, q: y + abs(p) - q                                         # the next layer keeps y, k and |k|
    assert np.allclose(T2(.3, k, abs(k)), .3)                                   # seen from the layer before, k does nothing
    assert abs(T2(.3, k.mean(), abs(k).mean()) - .3) > .4                       # seen from this one, forgetting k breaks the output


def test_the_method_on_formulas_uses_the_same_code():
    import limits_of_use as U
    N = U.Ideal(U.FORMULAS["B"], bank=5000, tests=200, ops=1)
    x = order.inputs(np.random.default_rng(3), 50)
    assert np.allclose(N.rest(0, N.whole(x)[0][0]), N.whole(x)[1]) and np.allclose(N.whole(x)[1], order.target(x))
    assert set(U.THEORY) == set(U.FORMULAS) and len(U.TRAINED) == 50
    r = U.judge(N, 0, "B")
    assert r["agrees"] and r["why"] == "found"
    assert U.verdict([dict(case="new: a, b; (a+b)^2", agrees=True)] * 3)["new: a, b; (a+b)^2"] == 3


def small_blocks(seed=0):
    rng = np.random.default_rng(seed)
    one, two = ([(rng.normal(size=(n, m)), rng.normal(size=m)) for n, m in ((3, 5), (5, 4), (4, 1))] for _ in range(2))
    return one, two, rng


def test_two_blocks_together_are_their_sum_and_the_split_gives_them_back():
    import same_parts as P
    one, two, rng = small_blocks()
    net, split = P.together(one, two, rng)
    x = order.inputs(rng, 200)
    assert np.allclose(P.output(net, x), P.output(one, x) + P.output(two, x))
    assert np.allclose(P.output(P.only(net, split), x), P.output(one, x) + two[-1][1])          # the constant of the output stays in both groups
    masks = [np.tile(k.astype(float), (200, 1)) for k in split]
    assert np.isclose(P.mask_gradient(net, x, masks)[0], ((P.output(P.only(net, split), x) - order.target(x)) ** 2).mean())


def test_the_use_of_a_unit_does_not_change_if_it_is_rescaled_and_is_the_change_of_the_output():
    import same_parts as P
    one, _, rng = small_blocks()
    x = order.inputs(rng, 300)
    k = np.array([2., .5, 3, 1, 10])
    (A, a), (B, b), last = one
    assert all(np.allclose(p, q) for p, q in zip(P.uses(one, x), P.uses([(A * k, a * k), (B / k[:, None], b), last], x)))
    changed = 0.
    for i in range(4):                                                          # unit 0 of the first layer: 3 weights and its constant
        W, c = A.copy(), a.copy()
        if i < 3:
            W[i, 0] *= 1 + 1e-6
        else:
            c[0] *= 1 + 1e-6
        changed += (((P.output([(W, c), (B, b), last], x) - P.output(one, x)) / 1e-6) ** 2).mean()
    assert np.isclose(changed, P.uses(one, x)[0][0], rtol=1e-3)


def test_the_gradient_of_the_learned_split():
    import same_parts as P
    one, _, rng = small_blocks()
    x = order.inputs(rng, 6)
    m = [rng.uniform(.2, .8, (6, n)) for n in (5, 4)]
    _, g = P.mask_gradient(one, x, m)
    for l, i, j in ((0, 2, 1), (1, 3, 2), (0, 0, 4), (1, 5, 0)):
        up, down = ([q.copy() for q in m] for _ in range(2))
        up[l][i, j] += 1e-6
        down[l][i, j] -= 1e-6
        assert np.isclose((P.mask_gradient(one, x, up)[0] - P.mask_gradient(one, x, down)[0]) / 2e-6, g[l][i, j], atol=1e-6)


def test_a_known_split_is_certified_and_two_copies_are_not_different_parts(monkeypatch):
    import same_parts as P
    monkeypatch.setattr(P, "SIDES", {1: (("x", 0), [([-1., -1, .2], [1., 1, 1])]), -1: (("-", 0., ("x", 0)), [([-1., -1, -1], [1., 1, -.2])])})
    monkeypatch.setattr(order, "target", lambda x: np.sign(x[:, 2]) * x[:, 0])
    gate = lambda s: [(np.array([[1., -1], [0, 0], [5 * s, 5 * s]]), np.array([0., 0])), (np.array([[.5], [-.5]]) * s, np.zeros(1))]      # s a if s c > 0, else 0
    rng = np.random.default_rng(0)
    net, split = P.together(gate(1), gate(-1), rng)
    x = order.inputs(rng, 5000)
    assert P.judge(net, split, x)["status"] == "certified"
    assert P.judge(net, [~k for k in split], x)["status"] == "refuted by samples"
    assert all((a == b).all() for a, b in zip(P.by(P.uses, net, x), split))
    whole = [(np.hstack([gate(1)[0][0], gate(-1)[0][0]]), np.zeros(4)), (np.vstack([gate(1)[1][0], gate(-1)[1][0]]), np.zeros(1))]
    copies = [(np.hstack([whole[0][0]] * 2), np.zeros(8)), (np.vstack([whole[1][0]] * 2), np.zeros(1))]
    assert P.judge(copies, [np.arange(8) < 4], x)["status"] == "swapped groups do not fail"


def test_shared_errors_four_inputs_and_what_the_reading_can_and_cannot_say():
    import shared_errors as E
    x = E.fours(np.random.default_rng(0), 500)
    y = order.target(x)
    assert (y.reshape(-1, 4) == y.reshape(-1, 4)[:, :1]).all() and (abs(x.reshape(-1, 4, 3)) == abs(x.reshape(-1, 4, 3)[:, :1])).all()
    assert len(np.unique(np.sign(x[:4]), axis=0)) == 4
    assert E.reading(np.zeros(len(y)))["answer"] is None                        # exact network
    assert E.reading(.01 * (x[:, 0] * x[:, 1]) ** 2)["answer"] is None          # (a b)^2 = y^2: only a function of y
    assert E.reading(1e-15 * np.random.default_rng(1).normal(size=len(y)))["answer"] is None
    for p in "ABC":                                                             # an error made after joining is only in the part of its order
        u = order_limits.state(p, x)
        r = E.reading(np.sin(3 * u[:, 0] + 1) * np.cos(2 * u[:, 1] - 1))
        assert r["answer"] == p and np.isclose(r["shares"][p], 1)
    a, v = x[:, 0], np.sign(x[:, 2]) * x[:, 1] + .01 * x[:, 1]                  # order A with an error before joining: known failure
    assert E.reading(a * v - y)["answer"] == "B"
