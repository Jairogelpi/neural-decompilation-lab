"""INV-03: the networks built by hand do what they say, and the check tells an easy true program from a false one."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

for d in ("INV-02", "INV-03"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / d))
import one_step as O  # noqa: E402


@pytest.mark.parametrize("task", O.TASKS)
@pytest.mark.parametrize("n", [1, 4])
def test_the_network_follows_its_program_and_the_trap_only_for_a_while(task, n):
    rng = np.random.default_rng(5)
    net, start, read = O.network(task, n, 0, rng)
    H, s = O.play(net, start, O.programs(task)["true"], task, rng, 100, 100)
    assert abs(H @ read - s).max() < .02
    if n > 1:
        net, start, read = O.network(task, n, 1, rng)
        H, s = O.play(net, start, O.programs(task)["true"], task, rng, 100, 60)
        gap = abs(H @ read - s).reshape(60, 100).max(1)
        assert gap[:40].max() < .02 and gap[50:].max() > .05


def test_the_check_accepts_the_true_average_and_not_the_near_one():
    rng = np.random.default_rng(6)
    net, start, _ = O.network("average", 4, 0, rng)
    P = O.programs("average")
    assert O.check(net, start, P["true"], "average", rng)["every_length"]
    assert not O.check(net, start, P["near"], "average", rng)["every_length"]


def test_several_steps_at_once_are_the_same_as_one_after_another():
    import several_steps as Q
    rng = np.random.default_rng(7)
    net, start, _ = O.network("product", 4, 0, rng)
    h, x = rng.normal(size=(50, 4)) * .3, rng.uniform(-.8, .8, (50, 3))
    many = O.out(Q.unroll(net, 4, 1, 3), np.hstack([h, x]))
    for j in range(3):
        h = O.out(net, np.hstack([h, x[:, j:j + 1]]))
    assert np.allclose(many, h)


def test_the_check_by_several_steps_accepts_the_true_average_and_not_the_near_one():
    import several_steps as Q
    net, start, read = O.network("average", 4, 0, np.random.default_rng(8))
    P = O.programs("average")
    assert Q.check(net, start, read, P["true"], "average", np.random.default_rng(0))["every_length"]
    assert not Q.check(net, start, read, P["near"], "average", np.random.default_rng(0))["every_length"]


def test_a_reading_that_is_always_zero_agrees_with_the_product_and_is_not_accepted():
    import several_steps as Q
    net, start, read = O.network("product", 4, 0, np.random.default_rng(9))
    p = O.programs("product")["true"]
    q = Q.check(net, start, read, p, "product", np.random.default_rng(0), reading=(1e-9 * read, 0.))
    assert not q["every_length"] and any(t["relation"] == "certified" for t in q["tried"])


def test_the_slopes_used_in_training_agree_with_small_changes_of_the_weights():
    import trained as T
    rng = np.random.default_rng(10)
    p = T.start(3, 5, rng)
    x, s = T.draw("product", 20, 4, rng)
    g = T.slopes(p, x, s)[1]
    for k in p:
        for i in np.ndindex(p[k].shape):
            up, down = ({a: v.copy() for a, v in p.items()} for _ in range(2))
            up[k][i] += 1e-6
            down[k][i] -= 1e-6
            assert abs((T.slopes(up, x, s)[0] - T.slopes(down, x, s)[0]) / 2e-6 - g[k][i]) < 1e-6


def by_hand(seed=11):
    """A network built by hand for the average, written like the trained ones."""
    net, start, read = O.network("average", 4, 0, np.random.default_rng(seed))
    (W, b), (V, c) = net
    return dict(W=W, b=b, V=V, c=c, r=read, d=np.zeros(1), u=start)


def test_the_program_is_found_from_the_answers_and_proved_and_a_wrong_one_is_not():
    import prove as R
    row = dict(task="average", arm="C", seed=0, net=by_hand())
    good = R.run((row, "proof"))
    assert good["program"] == {"s": .5, "x": .5} and good["proved"] and not good["broken"] and abs(good["limit"] - .15) < 1e-9
    assert not R.run((row, "wrong coefficient"))["proved"] and not R.run((row, "other task"))["proved"]
    assert R.run((row, "unroll 2"))["proved"]


def test_the_value_added_to_the_output_counts():
    import prove as R
    p = by_hand()
    p["d"] = np.array([.2])
    q = R.Q.check([(p["W"], p["b"]), (p["V"], p["c"])], p["u"], p["r"], (R.program({"s": .5, "x": .5}), None), "average", np.random.default_rng(0), d=.2, eta=.05)
    assert not q["every_length"]


def test_a_program_that_does_not_fade_has_no_bound():
    import prove as R
    assert R.bound({"s": 1.}, -1, 1, 1, 0)[1] is None
    rho, limit = R.bound({"sx": 1.}, -1, 1, .5, 0)
    assert rho == .5 and abs(limit - .15) < 1e-9
    assert R.bound({"ss": .45}, -1, 1, .5, 0)[1] is None                 # it fades from -1 to 1, but not where the error can take the program


def test_the_slopes_of_the_rest_agree_with_small_changes():
    import shadow as C
    import trained as T
    p = T.start(3, 5, np.random.default_rng(13))
    prog = C.Program({"s": .5, "sx": .3, "xx": .2, "ss": .1})
    for kind in ("line", "units"):
        rng = np.random.default_rng(12)
        a, M, size = C.describe(p, prog, kind, 1., rng, 50, 8)
        d, k = len(size), 2
        which, sign = np.arange(d + 1), np.ones(d + 1)
        z = rng.uniform(-.5, .5, (d + 1, d + k + 2))
        g = C.ends(p, prog, kind, a, M, size, k, z, which, sign)[1]
        for i in range(z.shape[1]):
            e = np.zeros(z.shape[1]); e[i] = 1e-6
            up, down = (C.ends(p, prog, kind, a, M, size, k, z + q * e, which, sign)[0] for q in (1, -1))
            assert np.allclose((up - down) / 2e-6, g[:, i], atol=1e-4 * (1 + abs(g[:, i]).max()))


def test_the_program_as_coordinates_proves_the_right_program_and_not_the_wrong_ones():
    import shadow as C
    p = {k: np.array(v) for k, v in by_hand().items()}
    net = [(p["W"], p["b"]), (p["V"], p["c"])]
    ask = lambda coef: any(C.certify(p, net, coef, "line", parts, 1., np.random.default_rng(0))["proved"] for parts in ((1,), (2,), (1, 1), (2, 2)))
    assert ask({"s": .5, "x": .5})
    assert not ask({"s": .2, "x": .5}) and not ask({"sx": 1.})


def test_a_program_that_grows_has_no_range():
    import shadow as C
    assert C.Program({"s": 1.1, "x": .5}).range(1.) is None
    assert C.Program({"sx": 1.}).range(.5) == 1 and C.Program({"s": .5, "x": .5}).range(1.) == 1


def test_the_change_of_a_unit_is_inside_its_bounds():
    import difference as D
    rng = np.random.default_rng(20)
    la, l = rng.normal(size=(2, 4000)); ua, u = la + rng.exponential(size=4000), l + rng.exponential(size=4000)
    slope, centre, error = D.change(la, ua, l, u)
    for _ in range(200):
        a, b = la + (ua - la) * rng.choice([0, 1, rng.random()], 4000), l + (u - l) * rng.choice([0, 1, rng.random()], 4000)
        assert (abs(np.maximum(a + b, 0) - np.maximum(a, 0) - slope * b - centre) <= error + 1e-12).all()


def test_the_bounds_of_the_difference_hold_for_points_and_get_tight():
    import difference as D
    import shadow as C
    import trained as T
    p, rng = T.start(3, 6, np.random.default_rng(21)), np.random.default_rng(22)
    prog = C.Program({"s": .5, "sx": .4, "x": .2})
    for kind in ("line", "units"):
        for start in (False, True):
            a, M, size = C.describe(p, prog, kind, 1., rng, 50, 8)
            d, k = len(size), 2
            q = D.Question(p, prog, kind, a, k, M, size, M, size, start)
            mid = rng.uniform(-.6, .6, (300, q.q + q.d)); rad = rng.choice([1e-9, .1, .4], (300, 1))
            b, _, sure = q.bound(mid - rad, mid + rad)
            for _ in range(40):
                t = mid + rad * rng.uniform(-1, 1, mid.shape)
                if start:                                             # the same, computed step by step
                    h, s = t[:, :1] * p["u"], t[:, 0]
                    for i in range(k):
                        z = np.maximum(np.column_stack([h, t[:, 1 + i]]) @ p["W"] + p["b"], 0)
                        h, s = z @ p["V"] + p["c"], prog.step(s, t[:, 1 + i])
                    A = np.column_stack([np.ones(300), s, t[:, k]]) @ a
                    y = np.column_stack([(z - A) / size if kind == "units" else (h - A) @ M / size, (h @ p["r"] + p["d"] - s) / C.EPS])
                else:
                    y = np.column_stack([C.ends(p, prog, kind, a, M, size, k, t, np.full(300, j), np.ones(300))[0] for j in range(d + 1)])
                    y[:, -1] /= C.EPS
                assert (abs(y) <= b + 1e-9).all()
                small = rad[:, 0] < 1e-6
                assert np.allclose(abs(y[small]), b[small], atol=1e-5)
            assert (sure <= b + 1e-9).all()


def test_the_difference_proves_the_right_program_and_not_the_wrong_ones():
    import difference as D
    import shadow as C
    p = {k: np.array(v) for k, v in by_hand().items()}
    net = [(p["W"], p["b"]), (p["V"], p["c"])]
    ask = lambda coef: any(C.certify(p, net, coef, "line", parts, 1., np.random.default_rng(0), D.engine)["proved"] for parts in ((1,), (2,), (2, 2)))
    assert ask({"s": .5, "x": .5})
    assert not ask({"s": .2, "x": .5}) and not ask({"sx": 1.})


def test_the_bounds_with_the_restarted_network_hold_for_points_and_get_tight():
    import restart as Z
    import shadow as C
    import trained as T
    p, rng = T.start(3, 6, np.random.default_rng(23)), np.random.default_rng(24)
    prog = C.Program({"s": .5, "sx": .4, "x": .2})
    go = lambda h, x: np.maximum(np.column_stack([h, x]) @ p["W"] + p["b"], 0) @ p["V"] + p["c"]
    M, size = np.linalg.qr(rng.normal(size=(3, 3)))[0], np.array([.2, .1, .3])
    for j, k in ((0, 1), (1, 2), (2, 1), (2, 2), (3, 2)):
        for with_rest in (False, True):
            q = Z.Question(p, prog, j, k, size[:, None] * np.linalg.inv(M) if with_rest else None, np.hstack([M / size, np.zeros((3, 1))]))
            mid = rng.uniform(-.6, .6, (300, q.q + q.d)); rad = rng.choice([1e-9, .1, .4], (300, 1))
            b, _, sure = q.bound(mid - rad, mid + rad)
            assert (sure <= b + 1e-9).all()
            for _ in range(30):
                t = mid + rad * rng.uniform(-1, 1, mid.shape)
                h, s, g = t[:, :1] * p["u"], t[:, 0], None
                for i in range(j + k + 1):
                    if i == j and with_rest:
                        h = h + t[:, q.q:] * size @ np.linalg.inv(M)
                    if i == k:
                        g = s[:, None] * p["u"]
                    if i < j + k:
                        x = t[:, 1 + i]
                        h, s, g = go(h, x), prog.step(s, x), None if g is None else go(g, x)
                y = abs((h - g) @ M / size)
                assert (y <= b[:, :3] + 1e-9).all()
                small = rad[:, 0] < 1e-6
                assert np.allclose(y[small], b[small, :3], atol=1e-5)


def test_the_restarted_network_proves_the_right_program_and_not_the_wrong_ones():
    import restart as Z
    p = {k: np.array(v) for k, v in by_hand().items()}
    ask = lambda coef: any(Z.certify(p, coef, j, k, 1., np.random.default_rng(0), 40)["proved"] for j, k in ((1, 1), (1, 2)))
    assert ask({"s": .5, "x": .5})
    assert not ask({"s": .2, "x": .5}) and not ask({"sx": 1.})


def test_the_output_bound_holds_even_if_the_first_guess_is_too_small():
    import restart as Z
    import shadow as C
    p, rng = {k: np.array(v) for k, v in by_hand().items()}, np.random.default_rng(31)
    prog = C.Program({"s": .3, "x": .6})                                # not the program of this network: there is a distance to bound
    wide = prog.range(1.)
    far = Z.distance(p, prog, 2, wide, 1., rng, 0., factor=.2)
    s = rng.choice([-1, 1], 2000) * wide
    h, seen = s[:, None] * p["u"], 0.
    for _ in range(2):
        x = rng.choice([-1., 1.], 2000)
        h, s = np.maximum(np.column_stack([h, x]) @ p["W"] + p["b"], 0) @ p["V"] + p["c"], prog.step(s, x)
        seen = max(seen, abs(h @ p["r"] + p["d"][0] - s).max())
    assert .1 < seen <= far


@pytest.mark.parametrize("task, right", [("average", 1), ("lag", 1), ("pair", 2), ("variance", 2), ("absolute", None)])
def test_the_variables_of_an_exact_machine_are_found_without_those_not_used(task, right):
    import hidden as H
    size, step, out = H.TASKS[task]
    rng = np.random.default_rng(41)
    turn = np.linalg.qr(rng.normal(size=(size + 2, size + 2)))[0]      # the memory: the variables, the output and a number never used, rotated

    def move(h, x):
        z = (h @ turn.T).T
        new = step(tuple(z[:size]), x)
        return np.column_stack([*new, out(tuple(z[:size]), new, x), .9 * z[-1] + x ** 3]) @ turn
    net = np.zeros(size + 2), move, lambda h: (h @ turn.T)[:, size]
    got, reading = H.discover(net, rng, runs=600, starts=4)
    assert got["found"] == right, got["tried"]
    if right:
        same, output = H.swap(net, reading, rng, 1000)
        assert same < .15 and (task == "average" or output > 2 * same)


def test_the_gradient_with_a_fixed_start_and_the_joined_network():
    import hidden as H
    import trained as T
    rng = np.random.default_rng(42)
    p = T.start(3, 5, rng)
    x, y, one = H.draw("variance", 7, 4, rng)
    g = T.slopes(p, x, y, one)[1]
    for k in p:
        for i in np.ndindex(p[k].shape):
            q = {a: b.copy() for a, b in p.items()}
            q[k][i] += 1e-6; up = T.slopes(q, x, y, one)[0]
            q[k][i] -= 2e-6
            assert abs((up - T.slopes(q, x, y, one)[0]) / 2e-6 - g[k][i]) < 1e-5
    a, b = H.system(p), H.system(H.join(p, T.start(2, 4, rng), rng))
    x = H.inputs(20, 6, rng)
    assert np.allclose(H.play(a, H.begin(a, 20), x)[1], H.play(b, H.begin(b, 20), x)[1])


def test_the_faces_from_the_future_never_accept_a_wrong_program_and_the_mix_of_faces_is_right():
    import futures as U
    p, rng = {k: np.array(v) for k, v in by_hand().items()}, np.random.default_rng(51)
    for coef in ({"s": .2, "x": .5}, {"sx": 1.}):
        assert not U.certify(p, coef, 1, 2.5, 1., np.random.default_rng(0), 30)["proved"]
    F, w = rng.normal(size=(4, 9)), rng.normal(size=9)
    d = rng.normal(size=(2000, 4)); d /= abs(d @ F).max(1, keepdims=True)
    assert abs(d @ (F @ w)).max() <= U.weight(F, F @ w) + 1e-7 <= abs(w).sum() + 1e-6


def test_the_count_of_the_evaluation_of_hidden_variables():
    import hidden_eval as E
    rng = np.random.default_rng(61)
    x = rng.uniform(-1, 1, (50, 7))
    y = {t: E.H.truth(t, x)[0][-1] for t in [*E.INSIDE, *E.OUTSIDE]}
    assert np.allclose(y["three in a row"], x[:, 6] * x[:, 5] * x[:, 4]) and np.allclose(y["two back"], x[:, 6] * x[:, 4])
    assert np.allclose(y["four back"], x[:, 6] * x[:, 2]) and np.allclose(y["fold"], abs(x[:, 6] + x[:, 5]))

    def rows(bad=(), false=0, forget=0, poor=()):
        out = []
        for t in [*E.INSIDE, *E.OUTSIDE]:
            right = E.H.TASKS[t][0]
            for seed in range(5):
                hit = t in E.INSIDE and t not in bad
                got = right if hit else None
                if t == "fold" and seed < false:
                    got = 1
                r = dict(task=t, seed=seed, good=not (t in poor and seed < 3), right=right, found=got, way="answers", r2=[1.], far_1000=.05)
                out += [r | dict(unused_memory=False), r | dict(unused_memory=True, found=7 if t == "gate" and seed < forget else got)]
        return out
    word = lambda **k: E.verdict(rows(**k))["verdict"]
    names = list(E.INSIDE)
    assert word() == word(bad=names[:1]) == word(false=1) == "works in its language"
    assert word(bad=names[:2]) == word(false=2) == word(bad=names[:3]) == word(poor=names[:2]) == "partial"
    assert word(bad=names[:4]) == word(false=4) == "refuted"
    far = rows()
    for r in far:
        r["far_1000"] = .101
    assert E.verdict(far)["verdict"] == "refuted"


VARIANCE = {(0,): (.5, 0., 0.), (1,): (0., .5, .25), (2,): (1., 0., 0.), (2, 2): (0., 1., .25), (0, 2): (0., 0., -.25), (0, 0): (0., 0., -.0625)}


def variance_law():
    import hidden as H
    return np.array([VARIANCE.get(t, (0., 0., 0.)) for t in H.powers(2)])


def test_the_cells_of_the_program_hold_it_and_leave_out_the_impossible():
    import hidden as H
    import whole as U
    law = variance_law()
    lo, hi = U.area(law)
    x = H.inputs(2000, 60, np.random.default_rng(71))
    z = H.run_alone(law, x)[0]
    assert ((z[:, None] >= lo) & (z[:, None] <= hi)).all(2).any(1).all()
    assert not ((lo <= [1.8, .3]) & (hi >= [1.8, .3])).all(1).any()        # average .9 and average of the squares .15: impossible


def test_the_bounds_with_several_hidden_variables_hold_at_points_and_get_tight():
    import hidden as H
    import trained as T
    import whole as U
    rng = np.random.default_rng(72)
    p, law = T.start(2, 9, rng), variance_law()
    terms = U.monomials(2, 2)
    E, M, size = rng.normal(size=(len(terms), 2)), rng.normal(size=(2, 2)), np.array([.2, .4])
    net = H.system(p)
    for k in (1, 2):
        q = U.Question(p, law, terms, E, k, M, size)
        mid = rng.uniform(-.7, .7, (200, 4 + k))
        for width in (1e-7, .2):
            total, _, sure = q.bound(mid - width, mid + width)
            for _ in range(20):
                v = mid + width * rng.uniform(-1, 1, mid.shape)
                z, h = v[:, :2], U.table_of(v[:, :2], terms) @ E + v[:, 2 + k:] * size @ np.linalg.inv(M)
                for t in range(k):
                    new = H.features(z, v[:, 2 + t]) @ law
                    z, y, h = new[:, :2], new[:, 2], net[1](h, v[:, 2 + t])
                real = abs(np.column_stack([(h - U.table_of(z, terms) @ E) @ M / size, (net[2](h) - y) / U.EPS]))
                assert (real <= total + 1e-9).all()
                if width < 1e-6:
                    assert np.allclose(real, total, atol=1e-3) and np.allclose(real, sure, atol=1e-3)


def test_the_search_finishes_when_some_inputs_are_fixed():
    import trained as T
    import whole as U
    p, law = T.start(2, 9, np.random.default_rng(73)), variance_law()
    terms, x = U.monomials(2, 1), np.linspace(-1, 1, 2001)
    E, M = np.zeros((3, 2)), np.eye(2)
    points = np.column_stack([np.zeros((2001, 2)), x, np.zeros((2001, 2))])
    most = U.Question(p, law, terms, E, 1, M, np.ones(2)).bound(points, points)[0][:, :2].max()
    q = U.Question(p, law, terms, E, 1, M, np.ones(2) * most * 1.05)
    q.last[-1], q.p = 0., q.p | dict(r=np.zeros(2), d=np.zeros(1))                 # only the memory
    low, high = np.zeros((1, 5)), np.zeros((1, 5))
    low[0, 2], high[0, 2] = -1, 1
    answer = q.solve(low, high, 20)
    assert answer["status"] == "certified" and answer["regions"] < 2000


def test_the_laws_of_the_whole_evaluation_are_in_the_language():
    import hidden as H
    import whole_eval as V2
    x = H.inputs(500, 60, np.random.default_rng(74))
    for t in V2.INSIDE:
        z, y = H.run_alone(V2.true_law(t), x)
        right = H.truth(t, x)
        assert np.allclose(y, right[0][1:].T, atol=1e-8) and np.allclose(z, right[1], atol=1e-8)


def test_the_shared_search_says_the_same_as_the_one_of_development(monkeypatch):
    import trained as T
    import whole as U
    import whole_eval as V2
    monkeypatch.setattr(V2, "CORES", 2)
    rng = np.random.default_rng(75)
    p, terms = T.start(2, 9, rng), U.monomials(2, 1)
    p |= dict(r=np.zeros(2), d=np.zeros(1))
    side = np.linspace(-.5, .5, 13)
    low = np.array([[a, b, -1, -1, -1] for a in side[:-1] for b in side[:-1]])
    high = low + np.array([1 / 12, 1 / 12, 2, 2, 2])
    seen = set()
    for size in (.05, 30.):
        q = U.Question(p, variance_law(), terms, np.zeros((3, 2)), 1, np.eye(2), np.ones(2) * size)
        q.last[-1] = 0.
        one, many = V2.SOLVE(q, low, high, 60), V2.solve(q, low, high, 60)
        assert one["status"] == many["status"]
        seen.add(one["status"])
    assert seen == {"counterexample", "certified"}


def test_the_count_of_the_whole_evaluation():
    import whole_eval as V2
    good = [(t, s) for t in [*V2.INSIDE, *V2.OUTSIDE] for s in range(5)]
    programs = [dict(task=t, found=2 if t in V2.INSIDE else None) for t, _ in good]
    proofs = [dict(task=t, seed=s, case="right", proved=t in V2.INSIDE) for t, s in good]
    fine = dict(conditions=[.9], left_the_cells=0, runs_error=.1)
    word = lambda **k: V2.verdict(**(dict(good=good, programs=programs, proofs=proofs, wrongs=[dict(wrong=True, proved=False), dict(wrong=False)], audits=[fine]) | k))["verdict"]
    assert word() == "works in its scope"
    assert word(wrongs=[dict(wrong=True, proved=True)]) == word(audits=[fine | dict(conditions=[1.1])]) == word(audits=[fine | dict(runs_error=.2)]) == "refuted"
    some = list(V2.INSIDE)
    assert word(proofs=[r for r in proofs if r["task"] not in some[:2]]) == "partial"
    assert word(proofs=[r for r in proofs if r["task"] not in some[:4]]) == "refuted"


def test_the_two_trainings_of_a_pair_differ_only_in_the_inputs(monkeypatch):
    import extremes as X
    import hidden as H
    import trained as T
    x, y, _ = X.wide("variance 0.6", 3000, 10, np.random.default_rng(76))
    assert np.allclose(y, H.truth("variance 0.6", x)[0])
    ends = (abs(x) == 1).mean(1)
    assert (ends[::3] == 0).all() and .45 < ends[1::3].mean() < .55 and (ends[2::3] == 1).all()
    assert .25 < (x[2::3, 1:] != x[2::3, :-1]).mean() < .35 and abs(x[2::3].mean()) < .1
    firsts = []
    monkeypatch.setattr(H, "RECIPE", (10, 16, 1e-2, 2))
    monkeypatch.setattr(T, "learn", lambda p, task, steps, batch, rate, rng, look=None, draw=None: (firsts.append((p["W"].copy(), draw)) or p, []))
    X.train(("variance 0.6", 200)), X.train(("variance 0.6", 1200))
    assert all(np.array_equal(a[0], b[0]) and a[1] is H.draw and b[1] is X.wide for a, b in zip(firsts[:2], firsts[3:5]))          # the third is the best of the two, chosen with the inputs of each training


def test_the_count_of_the_pairs():
    import extremes as X
    pairs = [(t, s) for t in X.LAWS for s in range(200, 215)]
    every = [(t, s + w) for t, s in pairs for w in (0, X.WIDE)]

    def word(ordinary, wide, far=(.1, .01), wrongs=()):
        """How many are proved in each law, the ordinary ones the first and the wide ones the last."""
        proofs = [dict(task=t, seed=s, case="right", proved=(s % 1000 - 200 < ordinary) if s < X.WIDE else (1214 - s < wide)) for t, s in every]
        programs = [dict(task=t, seed=s, found=2, law_far=dict(method=[0, 0, far[s >= X.WIDE]])) for t, s in every]
        return X.count(every, programs, proofs, list(wrongs), [])
    assert word(5, 10)["verdict"] == "supported" and word(5, 10)["gains"] == 40 and word(5, 10)["losses"] == 20
    assert word(8, 8)["verdict"] == word(8, 4)["verdict"] == "refuted"
    assert word(6, 8)["verdict"] == "not decided"
    assert word(5, 10, (.1, .1))["verdict"] == "not tested"
    assert word(5, 10, wrongs=[dict(wrong=True, proved=True)])["verdict"] == "false proof"


def test_the_same_program_in_other_coordinates():
    import hidden as H
    import sharp as S
    x = H.inputs(200, 200, np.random.default_rng(77))
    for law in (variance_law(), S.V.true_law("damped swing")):
        y = H.run_alone(law, x)[1]
        other = S.rewritten(law, np.array([[.6, -.8], [.8, .5]]))
        assert np.allclose(H.run_alone(other, x)[1], y, atol=1e-9) and np.allclose(H.run_alone(S.scaled(law), x)[1], y, atol=1e-9)
    assert S.region(law) is not None or S.for_proof(law, np.random.default_rng(78))[1] is not None


def test_the_evaluation_of_sharp_goes_on_where_it_stopped_and_is_judged_as_written(tmp_path, monkeypatch):
    import sharp as S
    for f in ("extremes_train.json", "extremes_programs.json", "extremes_proofs.json", "sharp_dev_log.txt"):    # and nothing of what is saved as it goes on
        (tmp_path / f).write_bytes((S.RESULTS / f).read_bytes())
    monkeypatch.setattr(S, "RESULTS", tmp_path)
    dev, held = S.jobs("sharp_dev"), S.jobs("sharp_held")
    assert (len(dev), len(held)) == (75, 224) and [j[3] for j in held[:56]] == ["both"] * 56
    assert all(j[0]["seed"] % 1000 >= S.HOLD for j in held) and all(j[0]["seed"] % 1000 < S.HOLD for j in dev)
    old = {(r["task"], r["seed"]) for r in json.loads((S.RESULTS / "extremes_proofs.json").read_text(encoding="utf8")) if r["proved"]}
    names = sorted({(j[0]["task"], j[0]["seed"]) for j in held}, key=lambda k: k not in old)
    before = len(old & set(names))

    def verdict(proved, left=0, directs=(), broken=0.):
        rows = [dict(task=t, seed=s, way="both", proved=i < proved) for i, (t, s) in enumerate(names)]
        audits = [dict(conditions=[broken], left_the_cells=0, runs_error=0.)] * proved
        return S.summary(rows, audits, directs, len(rows) + left)["verdict"]
    assert [verdict(before + n) for n in (0, 3, 4, 8, 9)] == ["it does not", "it does not", "not decided", "not decided", "it works"]
    assert verdict(before + 9, left=1) == "not finished"
    assert verdict(before + 9, directs=[dict(wrong=True, proved=True, why="")]) == verdict(before + 9, broken=1.1) == "it does not"
    (tmp_path / "sharp_held.json").write_text(json.dumps([dict(task=j[0]["task"], seed=j[0]["seed"], way=j[3]) for j in held[:60]]), encoding="utf8")
    assert len(S.jobs("sharp_held")) == 164


def test_a_wrong_program_goes_straight_to_the_verifier(monkeypatch):
    import sharp as S
    monkeypatch.setattr(S.U.Question, "solve", S.V.SOLVE)
    monkeypatch.setattr(S.V, "CORES", S.V.CORES)
    proof = next(r for r in json.loads((S.RESULTS / "sharp_pilot.json").read_text(encoding="utf8")) if r["proved"])
    row = next(r for r in S.nets() if (r["task"], r["seed"]) == (proof["task"], proof["seed"]))
    out = S.direct((row, proof))
    assert out["wrong"] and out["proved"] is False and out["why"].endswith("counterexample")


def test_the_slopes_of_the_whole_run_and_that_a_term_of_the_coordinates_goes_away():
    import hidden as H
    import sharp as S
    rng = np.random.default_rng(79)
    law, x = S.V.true_law("twice smoothed"), H.inputs(60, 20, rng)
    free = np.nonzero(np.ones(law.shape, bool))
    J = S.follow(law, x, free)[1]
    for c in (0, 7, 13, 29):
        step = np.zeros(law.shape); step[free[0][c], free[1][c]] = 1e-6
        slope = (S.follow(law + step, x, free)[0] - S.follow(law - step, x, free)[0]) / 2e-6
        assert np.allclose(slope, J[:, c], atol=1e-6)
    mixed = S.rewritten(law, np.array([[1., .4], [-.3, 1.]]))                       # every variable mixed: more terms, the same outputs
    right = H.run_alone(law, x)[1].T.ravel()
    short, on, _, size = S.shorten(mixed, x, right)
    assert (mixed != 0).sum() > on.sum() and on.sum() <= (law != 0).sum() + 1 and size < 1e-3


def halves(**changes):
    """A network that calculates z/2 + x/2 without error, with one number of memory, and its certificate."""
    return dict(W=[[.5, -.5], [.5, -.5]], b=[0., 0.], V=[[1.], [-1.]], c=[0.], r=[1.], o=0., u=[0.], terms=[(0,), (1,)], law=[[.5, .5], [.5, .5]], Q=None,
                nodes=[np.linspace(-1.1, 1.1, 23).tolist()], on=[True] * 22, E_terms=[(0,)], E=[[1.]], M=[[1.]], size=[.01], k=1, eps=.05, eta=1e-12) | changes


def test_the_checker_accepts_a_true_certificate_and_only_that():
    import checker as C
    assert C.check(halves(), 60)["answer"] == "accepted" and C.check(halves(k=2), 60)["answer"] == "accepted"
    assert C.check(halves(Q=[[-3.]], nodes=[np.linspace(-3.3, 3.3, 23).tolist()], E=[[-1 / 3]]), 60)["answer"] == "accepted"      # in other coordinates
    assert C.check(halves(law=[[.4, .4], [.5, .5]]), 60)["answer"] == "refuted"      # its region is closed, and the network leaves it by .1 z
    assert C.check(halves(law=[[.6, .6], [.5, .5]]), 60)["answer"] == "don't know"   # its region is not closed
    assert C.check(halves(u=[.5]), 60)["answer"] == "refuted"                       # the real start is outside the box
    assert C.check(halves(on=[True] * 21 + [False]), 60)["answer"] == "don't know"
    assert C.check(halves(eta=1e-18), 60)["why"] == "a run can make a larger error than eta"
    assert C.check(halves(eta=.004), 5)["answer"] == "don't know"                   # .005 + .004 + .004 > .01
    assert C.check(halves(eta=.002), 60)["answer"] == "accepted"
    for bad in (dict(E=[[float("nan")]]), dict(size=[-1.]), dict(M=[[0.]]), dict(on=[True]), dict(k=1001)):
        assert C.check(halves(**bad), 5)["why"].startswith("not a valid certificate"), bad


def test_the_bars_of_the_checker_hold_the_values_in_fractions():
    from fractions import Fraction
    import checker as C
    rng = np.random.default_rng(80)
    n, m, d = 2, 7, 2
    terms = [(), (0,), (1,), (2,), (0, 0), (0, 2), (1, 2), (2, 2)]
    for Q in (None, [[1.1, .3], [-.2, .9]]):
        given = dict(W=rng.normal(size=(n + 1, m)), b=rng.normal(size=m), V=rng.normal(size=(m, n)) / 3, c=rng.normal(size=n), r=rng.normal(size=n), o=.1, u=rng.normal(size=n),
                     terms=terms, law=rng.normal(size=(len(terms), d + 1)).round(2) / 2, Q=Q, nodes=[np.linspace(-1, 1, 5)] * 2, on=np.ones((4, 4), bool), E_terms=[(), (0,), (1,), (0, 1)],
                     E=rng.normal(size=(4, n)), M=rng.normal(size=(n, n)) + 2 * np.eye(n), size=[.3, .2], k=2, eps=.15, eta=0.)
        cert = C.Certificate(given)
        for start, q in ((False, d + 2 + n), (True, 2)):
            for width in (0., 1e-9, .1):
                low = rng.uniform(-.8, .6, (6, q))
                high = low + width
                f, _ = cert.conditions(low, high, 2, start)
                bar = f.reach()[0] + f.s
                if not width:
                    assert bar.max() < 1e-10                                         # only rounding, and little
                for i in range(6):
                    for _ in range(3):
                        point = np.clip(low[i] + (high[i] - low[i]) * rng.random(q), low[i], high[i])
                        for value, c, r in zip(cert.exact(point, 2, start), f.c[i], bar[i]):
                            assert abs(value - Fraction(float(c))) <= Fraction(float(r))


def test_the_network_with_two_modes_built_by_hand_is_its_law():
    import hidden as H
    import hybrid as Y
    x = Y.inputs(500, 200, np.random.default_rng(81))
    net = H.system(Y.by_hand())
    assert abs(H.play(net, H.begin(net, 500), x)[1] - Y.truth(x)[1:].T).max() < 1e-9


def test_modes_are_found_only_where_there_are_modes():
    import hybrid as Y
    for row in Y.controls():
        out = Y.run(row)
        assert out["modes"] == row["right"], out
        if row["right"]:
            assert out["far_1000"] <= .1 and out["variables"] == [1] * row["right"], out
        if row["right"] == 2:
            assert out["right_table"] and out["agree"] == 1, out


def test_unused_memory_never_matters_and_used_memory_does():
    import kept as Q
    import trained as T
    rng = np.random.default_rng(82)
    p = T.start(4, 32, rng)
    none = np.zeros(34, bool)
    assert [Q.never_matters(q, none, none).shape[1] for _, q in Q.controls(p, rng)] == [1, 1, 1, 0]


def test_a_network_that_loses_its_mode_is_told_from_one_that_keeps_it():
    import hybrid as Y
    import hybrid_why as Q
    keeps, loses = Y.by_hand(), Y.by_hand()
    loses["V"][:, 0] *= .45                                           # the mode comes back at 0.45, too small to survive an input near 0 or below
    for p, lost in ((keeps, False), (loses, True)):
        rows = Q.run(dict(task="by hand", seed=0, good=True, net=p))["rows"]
        assert all((a["lost"][50] > .9) == lost and (a["lost"][1000] > 0) == lost for a in rows if a["mode"] == 1), rows
        assert all(a["lost"][1000] == 0 for a in rows if a["mode"] == 0), rows


def test_the_bounds_along_a_way_between_modes_hold_the_values():
    import hybrid as Y
    import modes as M
    import trained as T
    rng, program = np.random.default_rng(83), next(r["program"] for r in M.jobs() if r["case"] == "right" and r["task"].startswith("by hand"))
    p = T.start(3, 16, rng)
    maps = [(rng.normal(size=(3, 3)) * .3, np.eye(3) + .2 * rng.normal(size=(3, 3)), rng.uniform(.05, .5, 3)) for _ in range(2)]
    for q in (0, 1):
        for laws, end in M.paths(program, q, 2):
            low, high = M.limits(np.array([[-1.5, 1.5]]), laws, 3)
            low, high = np.repeat(low, 40, 0), np.repeat(high, 40, 0)
            a, b = np.sort(rng.random((2, *low.shape)), 0)
            low, high = low + (high - low) * a, low + (high - low) * b
            bound = M.Way(p, laws, 2, maps[q], maps[end]).bound(low, high)[0]
            for _ in range(50):
                v = low + (high - low) * rng.integers(0, 2, low.shape) if rng.random() < .5 else low + (high - low) * rng.random(low.shape)
                assert (abs(M.values(p, laws, 2, maps[q], maps[end], v)) <= bound + 1e-9).all()


def test_the_verifier_with_modes_proves_the_right_program_and_no_wrong_one():
    import modes as M
    row = next(r for r in M.jobs() if r["task"].startswith("by hand"))
    p = {a: np.array(b, float) for a, b in row["net"].items()}
    got = M.certify(p, row["program"], 1, 1, np.random.default_rng(84), 120)
    assert got["proved"], got
    for case in M.WRONG:
        got = M.certify(p, M.changed(row["program"], case), 1, 1, np.random.default_rng(84), 30, False)
        assert not got["proved"] and "counterexample" in got["why"], (case, got)


def test_the_attack_finds_more_than_chance_and_stays_in_the_allowed_inputs():
    import hidden as H
    import hybrid as Y
    import modes_attack as A
    import trained as T
    x, e, first = A.evolve(H.system(T.start(2, 16, np.random.default_rng(89))), np.random.default_rng(90), 500, 15, 12)
    assert x.shape == (500, 12) and e.max() > first
    assert ((abs(x) <= .7) | ((abs(x) >= .9) & (abs(x) <= 1))).all()
    assert A.evolve(H.system(Y.by_hand()), np.random.default_rng(91), 500, 5)[1].max() < 1e-9


def test_the_attack_in_fractions_gives_the_same_error_and_only_allowed_inputs():
    import hidden as H
    import hybrid as Y
    import modes_attack as A
    import trained as T
    rng = np.random.default_rng(85)
    x = A.allowed(rng.uniform(-1.1, 1.1, (5, 12)))
    assert ((abs(x) <= .7) | ((abs(x) >= .9) & (abs(x) <= 1))).all()
    assert A.exact(Y.by_hand(), x[0]) < 1e-9
    p = T.start(3, 16, rng)
    assert abs(A.exact(p, x[1]) - A.errors(H.system(p), x[1:2]).max()) < 1e-9


def a_region(name, config):
    import cells as K
    import modes as M
    row = next(r for r in M.jobs() if r["task"].endswith(name) and r["seed"] in (0, 1) and r["case"] == "right")
    p = {a: np.array(b, float) for a, b in row["net"].items()}
    return K, p, row["program"], K.Region(p, row["program"], np.random.default_rng(86), **config)


def test_the_two_bounds_of_one_step_hold_the_real_step():
    import hidden as H
    import cells
    K, p, program, g = a_region("memory 4", cells.CONFIGS[0])
    rng, net = np.random.default_rng(87), H.system(p)
    for a in g.E:
        for law in program["modes"][a]:
            lo = np.column_stack([rng.uniform(-2, 2, 300), rng.uniform(-1, 1, 300), rng.uniform(-.3, .3, (300, 3)), rng.uniform(law["low"], law["high"], 300)])
            hi = lo + rng.uniform(0, .2, lo.shape)
            hi[:, -1] = np.minimum(hi[:, -1], law["high"])
            x, y, gap = g.quick(a, lo, hi, law)[:3]
            state, far = g.step(a, lo, hi, law)
            (sx, sy), (fx, fy) = g.ends(state), g.ends(far)
            for _ in range(30):
                v = lo + (hi - lo) * (rng.integers(0, 2, lo.shape) if rng.random() < .5 else rng.random(lo.shape))
                E = lambda b, s: K.U.table_of(s[:, :2], K.TERMS) @ g.E[b]
                h = np.column_stack([v[:, 1], E(a, v) + v[:, 2:5]]) @ g.back
                new = H.features(v[:, :1], (v[:, 5] - (law["low"] + law["high"]) / 2) / ((law["high"] - law["low"]) / 2)) @ np.array(law["law"])
                h = net[1](h, v[:, 5])
                c = np.column_stack([new[:, 0], h @ g.T])
                c[:, 2:] -= E(law["to"], c)
                out = net[2](h) - new[:, 1]
                assert (x <= c + 1e-9).all() and (c <= y + 1e-9).all() and (abs(out) <= gap + 1e-9).all()
                assert (sx <= c + 1e-9).all() and (c <= sy + 1e-9).all() and (fx[:, 0] <= out + 1e-9).all() and (out <= fy[:, 0] + 1e-9).all()


def test_the_repetition_proves_each_network_once_and_is_judged_by_what_was_fixed():
    import fresh
    old = [r | dict(net=None) for r in fresh.read("sturdy")]
    nets = {(r["task"], r["seed"]): {} for r in old}
    parts = {p: fresh.proof_jobs(p, old, nets) for p in fresh.LIMITS}
    right = [(r["task"], r["seed"]) for part in parts.values() for r in part if r["case"] == "right"]
    passing = [(r["task"], r["seed"]) for r in old if r["passes"]]
    assert sorted(right) == sorted(passing) and len(parts["fresh_wrong"]) == 21 and all(r["limit"] == fresh.LIMITS[p] for p, part in parts.items() for r in part)
    assert all(r["program"] != next(o for o in old if (o["task"], o["seed"]) == (r["task"], r["seed"]))["program"] for r in parts["fresh_wrong"])
    proof = lambda k, case="right", proved=True, contradiction=False: dict(task=k[0], seed=k[1], case=case, proved=proved, contradiction=contradiction, why="")
    says = lambda n, *more: fresh.verdict(old, [proof(k, proved=i < n) for i, k in enumerate(passing)] + list(more))["says"]
    assert [says(n) for n in (0, 1, 2, 4, 5)] == ["FAILURE", "FAILURE", "HALF", "HALF", "SUCCESS"]
    assert says(9, proof(passing[0], "change missing")) == says(9, proof(passing[0], contradiction=True)) == "INVALID"
    assert fresh.verdict(old, [])["missing"] == sorted(passing)


def test_a_region_is_proved_only_if_it_is_whole():
    import cells
    K, p, program, g = a_region("two modes", cells.HAND)
    assert g.close(60)["closed"]
    assert g.verify() < .01 and g.run_error() < K.ETA
    assert g.holds(*K.sequences(p, program, np.random.default_rng(88), 300)).all()
    keys, low, high = g.keys, g.low, g.high
    for i in (0, len(keys) // 2):                                     # without one cell, or with one a little narrower, it is not a proof
        g.keys, g.low, g.high = np.delete(keys, i), np.delete(low, i, 0), np.delete(high, i, 0)
        assert g.verify() is None
    g.keys, g.low, g.high = keys, low, high.copy()
    assert a_region("two modes", cells.HAND)[3].close(0)["why"] == "time over"
    g.high[:, -1] -= .3 * (high - low)[:, -1]
    assert g.verify() is None


def test_two_ways_to_the_same_state_tell_a_memory_that_is_a_function_of_it_from_one_that_is_not(monkeypatch):
    import map_why as M
    law, rng = M.V.true_law("damped swing"), np.random.default_rng(3)
    step = lambda z, x: M.H.features(z, x) @ law[:, :-1]
    bent = lambda z: z + np.maximum(z[:, :1], 0) * 2                               # a fold: a function of the state, but no polynomial

    def fake(extra):                                                              # the state, and beside it a number that is forgotten slowly
        def go(h, x):
            z = step(h[:, :2], x)
            return np.column_stack([z, bent(z), .8 * h[:, 4] + extra * abs(x)])
        return np.zeros(5), go, lambda h: h[:, 0]
    out = {}
    for extra in (0., 1.):
        monkeypatch.setattr(M.H, "system", lambda p: fake(extra))
        out[extra] = M.maps(dict(u=np.zeros(5)), law, rng), M.two_ways(dict(u=np.zeros(5)), law, rng, 4000)
    m, w = out[0.]
    assert m["degree 2"][2] > .2 and m["near"][1] < .02 and w["gap"] < 1e-9 and w["difference"][2] < 1e-9
    m, w = out[1.]
    assert m["near"][1] > .3 and w["difference"][1] > .3 and w["after"][10][2] < w["after"][0][2] / 5


def test_the_start_can_be_out_of_the_box_but_not_wrong(monkeypatch):
    import sharp as S
    monkeypatch.setattr(S.U.Question, "solve", S.V.SOLVE)
    monkeypatch.setattr(S.V, "CORES", S.V.CORES)
    proof = min((r for r in json.loads((S.RESULTS / "sharp_dev.json").read_text(encoding="utf8")) if r["proved"] and r["way"] == "both"), key=lambda r: r["regions"])
    row = next(r for r in S.nets() if (r["task"], r["seed"]) == (proof["task"], proof["seed"]))
    p, law, parts = S.V.net(row), np.array(proof["law"]), [np.array(proof[a]) for a in ("E", "M", "box")]
    few = tuple(c[:1] for c in S.region(law))                                     # one cell: here only the first steps matter
    away = np.linalg.svd(np.column_stack([p["W"][:len(p["u"])]]))[0][:, -1]       # where a move of the start is least seen
    ask = lambda size, inside: S.decide(p | dict(u=p["u"] + size * away), law, few, *parts, proof["degree"], proof["k"], 20., inside)["why"]
    assert ask(3., True) == "the start is outside the box" and ask(3., False) == "start, step 1: counterexample"
    edge = 1.001 / abs(away @ parts[1] / parts[2]).max()                          # just out of the box if it was in the centre
    sizes = [s * edge for s in (1, 1.5, 2, 2.5)]
    assert any(ask(s, True) == "the start is outside the box" and not ask(s, False).startswith("start") for s in sizes)
    assert S.bad_start((row, proof))["wrong"] and S.bad_start((row, proof))["why"].startswith("start, step")


def test_the_extreme_sequences_refute_what_they_say_and_no_proved_network():
    import extreme_runs as X
    rows = json.loads((X.S.RESULTS / "extreme_runs.json").read_text(encoding="utf8"))
    of = {(held, n["task"], n["seed"]): (n, r) for held, n, r in X.jobs()}
    assert len(rows) == len(of) and not any(r["refuted"] and r["proved"] for r in rows)
    for r in rows:
        n, saved = of[r["held"], r["task"], r["seed"]]
        net, x = X.H.system(X.V.net(n)), np.array([r["inputs"]])
        far = abs(X.H.play(net, X.H.begin(net, 1), x)[1] - X.H.run_alone(np.array(saved["reading"]), x)[1]).max()
        assert abs(x).max() <= 1 and abs(far - r["largest"]) < 1e-6 and r["refuted"] == (far > X.S.U.EPS)


def test_the_finer_region_is_smaller_and_no_run_leaves_it(monkeypatch):
    import box_why as B
    law = B.V.true_law("variance 0.6")
    size = {}
    for grid in (1, 2, 4):
        cells = B.region(law, grid)
        size[grid] = (cells[1] - cells[0]).prod(1).sum()
        on, place, seen = B.visited(law, cells, np.random.default_rng(5))
        assert seen <= {tuple(q) for q in place((cells[0] + cells[1]) / 2)} and on.any()
    assert size[4] < size[2] < size[1]
    monkeypatch.setattr(B.U.Question, "solve", B.V.SOLVE)
    monkeypatch.setattr(B.V, "CORES", B.V.CORES)
    proof = min((r for r in json.loads((B.S.RESULTS / "sharp_dev.json").read_text(encoding="utf8")) if r["proved"] and r["way"] == "both"), key=lambda r: r["regions"])
    row = next(r for r in B.S.nets() if (r["task"], r["seed"]) == (proof["task"], proof["seed"]))
    out = B.verify((row, proof | dict(grid=2, way="cells / 2"), True))
    assert out["wrong"] and not out["proved"]


def test_the_shapes_have_true_bounds_and_the_verifier_rejects_a_shape_that_does_not_hold_a_wrong_program_and_a_bad_start():
    import shapes as Z
    row = next(r for r in Z.S.nets() if (r["task"], r["seed"]) == ("damped swing", 1200))
    p, rng = Z.V.net(row), np.random.default_rng(8)
    case = Z.Case(p, Z.V.true_law("damped swing"), rng)
    turn = np.array([[.8, -.6], [.6, .8]]) * 1.7
    for side, k, Q in ((10, 1, None), (0, 2, turn)):
        shape = Z.Shape(case, side, k, Q)
        shape.slack = .03
        shape.add(case.z, shape.rest(case.z, case.h))
        shape.fill()
        n = 300
        c, wide = rng.integers(0, len(shape.home), n), rng.random((n, k + 4)) * .3
        lo = np.hstack([case.cells[0][c], rng.uniform(-1, .7, (n, k)), rng.uniform(-.2, .2, (n, 2))])
        hi = lo + np.hstack([wide[:, :2] * case.wide * 3, wide[:, 2:]])
        centre, radius, _, nz, rz, _ = Z.Check(shape).bound(lo, hi)
        for _ in range(40):                                                   # with corners, where a bound breaks first
            t = rng.random(lo.shape)
            v = lo + (hi - lo) * np.where(rng.random(lo.shape) < .5, np.round(t), t)
            z, e, out = shape.after(v[:, :2], v[:, 2:2 + k], v[:, 2 + k:])
            assert (abs(z - nz) <= rz).all() and (abs(e @ Z.UNIT - centre[:, :Z.M]) <= radius[:, :Z.M]).all()
            assert (out <= abs(centre[:, Z.M]) + radius[:, Z.M] + 1e-12).all()
    few = case.cells[0][:40], case.cells[1][:40]                              # the verifier, in some cells
    shape = Z.Shape(case, 0, 2)
    shape.slack, shape.more = .03, .1
    shape.add(case.z, shape.rest(case.z, case.h))
    assert shape.grow(rng, 30)["closed"]
    case.cells, shape.home = few, shape.home[:40]
    good = shape.lo.copy(), shape.hi.copy()
    assert Z.verify(shape, 4., 1, True)["status"] in ("certified", "undetermined")
    away = (shape.mid + .3) @ Z.UNIT                                             # it forgets towards 0, so it leaves this one
    shape.lo, shape.hi = away - .01, away + .01
    assert Z.verify(shape, 20., 1, True)["status"] == "counterexample"
    shape.lo, shape.hi = good
    right = case.law.copy()
    case.law = right.copy()
    case.law[1, 2] += .4
    assert Z.verify(shape, 20., 1, True)["status"] == "counterexample"
    case.law, case.p = right, p | dict(u=p["u"] + 1.)
    r = Z.verify(shape, 20., 1, True)
    assert r["status"] == "counterexample" and r["where"].startswith("start")


def test_the_compiled_verifier_has_the_same_bounds_and_answers():
    pytest.importorskip("numba")
    import fast as F
    Z = F.Z
    row = next(r for r in Z.S.nets() if (r["task"], r["seed"]) == ("variance 0.6", 203))
    p, rng = Z.V.net(row), np.random.default_rng(9)
    case = Z.Case(p, Z.V.true_law("variance 0.6"), rng)
    for side, k, Q in ((10, 1, None), (0, 3, np.array([[.8, -.6], [.6, .8]]) * 1.7)):
        shape = Z.Shape(case, side, k, Q)
        shape.slack = .05
        shape.add(case.z, shape.rest(case.z, case.h))
        shape.fill()
        n, D, m = 200, k + 4, Z.M
        c, wide = rng.integers(0, len(shape.home), n), rng.random((n, D)) * rng.choice([.02, .3, 1], (n, 1))
        lo = np.hstack([case.cells[0][c], rng.uniform(-1, 0, (n, k)), rng.uniform(-.2, .2, (n, 2))])
        hi = lo + np.hstack([wide[:, :2] * case.wide * 3, wide[:, 2:]])
        centre, radius, _, nz, rz, _ = Z.Check(shape).bound(lo, hi)
        for i in range(n):
            out = np.zeros(m + 1), np.zeros(m + 1), np.zeros((D, m + 1)), np.zeros(2), np.zeros(2), np.zeros((D, 2))
            F.bound((lo[i] + hi[i]) / 2, (hi[i] - lo[i]) / 2, *F.pack(shape).values(), *out)
            assert abs(out[0] - centre[i]).max() < 1e-11 and (abs(out[1] - radius[i]) <= 1e-7 * radius[i]).all()
            assert abs(out[3] - nz[i]).max() < 1e-11 and (abs(out[4] - rz[i]) <= 1e-7 * rz[i] + 1e-9).all()
    proofs = [r for r in json.loads((Z.S.RESULTS / "sharp_dev.json").read_text(encoding="utf8")) if r["proved"] and r["way"] == "both"]
    proof = min(proofs, key=lambda r: r["regions"])                           # the slow one accepted it
    row = next(r for r in Z.S.nets() if (r["task"], r["seed"]) == (proof["task"], proof["seed"]))
    shape = Z.load(Z.V.net(row), Z.square(proof, "box"))
    case = shape.case
    case.cells, shape.home = (case.cells[0][::100], case.cells[1][::100]), shape.home[::100]
    assert Z.verify(shape, 60., 2)["status"] == "certified"
    away = np.array([[.7, 0.]]) @ Z.UNIT
    shape.lo, shape.hi = away - .01, away + .01
    assert Z.verify(shape, 60., 2)["status"] == "counterexample"


def test_the_state_that_rules_out_one_shape():
    """Section 15: replayed one input at a time, without `ceiling.worst`. The state is in the region, its rest is small, and its future goes out of the limit."""
    import ceiling as C
    row = next(r for r in json.loads((C.S.RESULTS / "ceiling.json").read_text(encoding="utf8")) if r["seed"] == 207 and r["kind"] == "one shape, all the region")
    job = next(j for j in C.B.nets() if j[1]["seed"] == 207)
    p, rng = C.V.net(job[1]), C.V.key(job[1], 975)
    case = C.Z.Case(p, np.array(job[3]["reading"]) if "reading" in job[3] else C.S.program(*job[1:3])[0], rng)
    z = np.array([row["z"]])
    assert ((case.cells[0] <= z) & (z <= case.cells[1])).all(1).any()
    h, most = C.U.table_of(z, case.terms) @ case.E + row["rest"], 0.
    for x in row["inputs"]:
        out = C.H.features(z, np.array([x])) @ case.law
        h = case.net[1](h, np.array([x]))
        z, most = out[:, :2], max(most, abs(float(case.net[2](h)[0] - out[0, 2])))
    assert most > C.U.EPS and abs(most / C.U.EPS - row["largest"]) < 1e-6


def test_dead_cells_are_counted_as_by_hand():
    """Section 16: the count that decides if a cell can go to one that is not there."""
    pytest.importorskip("numba")
    import carve as C
    rng, n = np.random.default_rng(5), 9
    dead, total = (rng.random((n,) * 4) < .01).astype(np.uint8), np.zeros((n + 1,) * 4, np.int32)
    C.gone(dead, total)
    for _ in range(500):
        g = np.sort(rng.integers(0, n, (4, 2)), 1)
        assert C.lost(g.ravel().astype(np.uint8), total) == dead[tuple(slice(a, b + 1) for a, b in g)].sum()


def test_no_real_step_goes_to_a_cell_without_mark():
    """Section 17: a cell is marked with all that its points can do in one step, for any input."""
    pytest.importorskip("numba")
    import reach as C
    net = next(n for n in C.B.nets() if n[1]["seed"] == 202)
    case, rng = C.Z.Case(C.V.net(net[1]), C.Z.program(net), np.random.default_rng(3)), np.random.default_rng(4)
    c, _ = C.reach(case, C.A.Carve(case, case.cells, 64, 1.), 1, 64, seconds=0.)
    step, checked = 2 * c.half / 64, 0
    for p, q in c.place[rng.integers(len(c.place), size=12)]:
        i, seen, again = rng.integers(26, 38, 2), np.zeros((c.nz, c.nz, 64, 64), np.uint8), np.zeros((c.nz, c.nz), np.uint8)
        a, b = np.zeros((17, 5)), np.zeros((17, 5))
        a[0], b[0] = [*(c.low + np.array([p, q]) * c.wide), -1, *(i * step - c.half)], [*(c.low + np.array([p + 1, q + 1]) * c.wide), 1, *((i + 1) * step - c.half)]
        if C.spread(a, b, np.zeros(17, np.int64), seen, c.on, again, c.low, c.wide, c.half, step, 14, 4000, *c.fixed):
            continue
        low, high = np.array([*(c.low + np.array([p, q]) * c.wide), -1, *(i * step - c.half)]), np.array([*(c.low + np.array([p + 1, q + 1]) * c.wide), 1, *((i + 1) * step - c.half)])
        s = low + (high - low) * rng.random((5000, 5))
        z, h, out = case.go(s[:, :2], s[:, 2:3], C.U.table_of(s[:, :2], case.terms) @ case.E + s[:, 3:] @ np.linalg.inv(c.Q))
        c.dead = (seen == 0).view(np.uint8)
        assert c.has(z, h).all() and abs(out).max() <= C.U.EPS
        assert seen.any() and seen.mean() < .01                               # it does not mark everything
        checked += 1
    assert checked >= 4


def test_the_program_of_a_moved_network_stays_inside_the_proved_distance_and_a_wrong_one_does_not():
    pytest.importorskip("torch")
    folder = Path(__file__).resolve().parents[1] / "research" / "INV-03"
    sys.path.insert(0, str(folder / "moved"))
    import evaluate
    q = next(q for q in json.loads((folder / "results" / "moved_main.json").read_text(encoding="utf8")) if q["id"] == "sealed_eval_3_3")
    assert evaluate.along(q["data"], runs=200, long=60) < q["eps"] < .01
    assert all(evaluate.along(q["data"], p, 200, 60, False) > q["eps"] for p in q["wrong"])


def test_an_ordinary_network_with_16_numbers_stays_near_its_program_of_one_or_two_numbers():
    """BALL.md: the distance seen is under the one that was proved, also after an exchange of the memory with that of another past. A wrong program is not."""
    folder = Path(__file__).resolve().parents[1] / "research" / "INV-03"
    for q in [q for f in ("ball_dev", "ball_proved") for q in json.loads((folder / "results" / f"{f}.json").read_text(encoding="utf8"))]:
        W, X, b, V, o, c, off, h0 = (np.array(v) for v in q["net"][:8])
        N, C, F, m, R = (np.array(q[k]) for k in ("next", "out", "axes", "middle", "read"))
        read = lambda h: np.stack([np.prod(((h - m) @ F.T)[:, t], 1) for t in q["terms"]], 1) @ R.T
        x = np.random.default_rng(1).uniform(-1, 1, (3000, 40))
        x[::3] = np.sign(x[::3])

        def far(C):
            h, z, top = np.tile(h0, (3000, 1)), np.tile(q["z0"], (3000, 1)), 0.
            for t in range(40):
                if t in (12, 25):                                              # the memory of another past, and the program is told
                    h = h[::-1].copy()
                    z = read(h)
                p, one = x[:, t, None] ** np.arange(4), np.c_[np.ones(3000), z]
                h = np.maximum(h @ W.T + x[:, t, None] * X + b, 0) @ V.T + o
                top = max(top, abs(h @ c + off - np.einsum("ra,ab,rb->r", p, C, one)).max())
                z = np.einsum("ra,jab,rb->rj", p, N, one)
            return top
        assert len(h0) == 16 and far(C) < q["eps"] < .15
        assert far(C + 3 * q["eps"] * (abs(C) == abs(C).max())) > q["eps"]


def test_window_bounds_hold_every_real_sequence_of_their_cell():
    pytest.importorskip("numba")
    import window as D
    rng, n, j, k = np.random.default_rng(3), 4, 2, 2
    net = D.network("lag", 0)
    out, found = D.prove(net, j, k, n, 1, rounds=1, say=lambda s: None)
    grid, a, A, B, r, most, _ = found
    cells = rng.integers(0, n, (4000, j + k))
    e, s = (rng.choice([-1., 1., .3], (4000, q)) for q in (j + k, 16))
    x, c = grid[cells] + e / n, cells[:, 0] * n + cells[:, 1]
    h = a[c] + np.einsum("cia,ca->ci", A[c], e[:, :j]) + (r[c] * s) @ B.T
    y = D.play(net, h, x[:, j:])[1]
    far = abs(y - x[:, j:] * x[:, j - 1:-1])
    assert (far <= most[np.ravel_multi_index(cells.T, (n,) * 4)][:, j:]).all()
    assert abs(float(D.exact(net, x[0], 1, 1.)) - abs(D.play(net, net[-1][None], x[:1])[1] - np.r_[0, x[0, 1:] * x[0, :-1]]).max()) < 1e-12


def test_the_checker_with_whole_numbers_holds_the_points_of_the_sets_and_sees_a_small_change():
    pytest.importorskip("numba")
    import window as D
    import window_check as K
    path = Path(D.RESULTS) / "window_lag_0.json"
    certificate = json.loads(path.read_text(encoding="utf8"))
    net = next(r["net"] for r in json.loads((path.parent / "hidden_train.json").read_text(encoding="utf8")) if (r["task"], r["seed"]) == ("lag", 0))
    check, rng, u = K.Check(certificate, net), np.random.default_rng(4), 2. ** -30
    n = check.n
    for cells in [(0, 0, 0, 0), (15, 0, 15, 0), (3, 9, 8, 7)]:
        rest, out = check.block(cells)
        assert rest <= 1 and out <= K.Fraction(3, 20)
        old, to = cells[0] * n + cells[1], cells[2] * n + cells[3]
        e, s = (rng.choice([-1., 1., .2], (3000, q)) for q in (4, 16))
        a, A, B, r = (np.array(v, float) * u for v in (check.a, check.A, check.B, check.size))
        h = a[old] + e[:, :2] @ A[old].T + (r[old] * s) @ B.T
        x = (2 * np.array(cells) + 1 + e) / n - 1
        h, y = D.play(D.network("lag", 0), h, x[:, 2:])
        assert abs(y - x[:, 2:] * x[:, 1:-1]).max() <= out
        assert (abs((h - a[to] - e[:, 2:] @ A[to].T) @ np.linalg.inv(B).T) / r[to]).max() <= rest
    certificate["r"][50][3] //= 100
    assert max(K.Check(certificate, net).block((i, 0, 3, 2))[0] for i in range(0, 16, 5)) > 1


def test_sets_of_every_kind_of_network_hold_the_real_points():
    pytest.importorskip("numba")
    import gates
    rng = np.random.default_rng(0)
    assert max(gates.check(kind, rng, points=500)[0] for kind in (1, 2, 3) for _ in range(15)) <= 0


def test_a_table_is_proved_and_a_program_through_it_and_a_false_one_is_not():
    """A small tanh network that says nearly its input before: 2 tanh(tanh(x / 2))."""
    pytest.importorskip("numba")
    import tube as T
    net = np.array([[0., 0.], [1., 0.]]), np.array([.5, 0.]), np.zeros(2), np.eye(2), np.zeros(2), np.array([0., 2.]), 0., np.zeros(2), 1
    table = T.Tube(net, None, 2, 2, runs=20000)
    out, cert = table.prove([8, 8], 4)
    seen = T.replay(table, [8, 8], cert, np.random.default_rng(1), runs=2000)
    assert out["proved"] and seen <= out["output"] < .05
    law = np.zeros((6, 2))                                                # terms 1, a, x, a a, a x, x x; columns a next, output
    law[2, 0], law[1, 1] = 1, .9
    bound = T.link(table, [8, 8], cert, law)
    assert T.far_from(net, law, np.random.default_rng(2), 5000)[0] <= bound <= T.EPS
    for name, bad in T.wrong(net, law, np.random.default_rng(3)):
        assert T.far_from(net, bad, np.random.default_rng(4), 5000)[0] > T.EPS < T.link(table, [8, 8], cert, bad), name


def test_random_laws_are_the_same_for_the_same_seed_and_always_0_is_wrong():
    import sealed
    rules = [rule for kind, rule, _ in sealed.jobs(5, 10, 3)[::4]]
    assert rules == [rule for kind, rule, _ in sealed.jobs(5, 10, 3)[::4]] and [bool(r["odd"]) for r in rules] == [False] * 10 + [True] * 3
    x = np.random.default_rng(0).uniform(-1.5, 1.5, (4000, 20)).clip(-1, 1)
    assert min(abs(sealed.follow(rule, x)).max() for rule in rules) > .3


def test_sets_with_products_hold_every_real_memory():
    """All kinds, pieces of every size: the memory after some inputs is never out of its set, and the degree 2 part is evaluated right."""
    import curved
    from gates import play1
    rng = np.random.default_rng(5)
    for run in range(160):
        kind, m = run % 4, 4
        units = {0: 7, 1: 7, 2: 3 * m, 3: 2 * m}[kind]
        size = rng.choice([.3, 1, 3])
        V = rng.normal(size=(m, units)) / 3
        net = (size * rng.normal(size=(units, m)), size * rng.normal(size=units), rng.normal(size=units), V, rng.normal(size=m) / 5, rng.normal(size=m), .1, np.zeros(m), kind)
        n, k = 1 + run % 3, 3
        mid, half = rng.uniform(-.5, .5, n), rng.uniform(0, .5, n) * rng.choice([.01, .3, 1])
        h0, G0, act = rng.normal(size=m) / 2, rng.normal(size=(m, k)) * rng.choice([.001, .1, .5]), rng.integers(1, n + k + 1)
        S, no = n + k, np.zeros((m, 10))
        h, G, rho, y, Y, slack, _ = curved.follow(net, h0, np.hstack([np.zeros((m, n)), G0]), S, mid, half, act, n, (np.zeros(m), no, no, np.eye(m), np.full(m, np.inf)), np.inf)
        S, first = n + k, n + k + act * (act + 1) // 2
        e = rng.uniform(-1.5, 1.5, (300, S)).clip(-1, 1)
        real = h0 + e[:, n:] @ G0.T
        for t in range(n):
            real = play1(net, real, mid[t] + half[t] * e[:, t])
        for i in range(m):
            far = np.array([abs(real[q, i] - h[i] - curved.value(G[i], S, act, e[q])) for q in range(300)]).max()
            assert far <= np.abs(G[i, first:]).sum() + rho[i]
        far = max(abs(real[q] @ net[5] + net[6] - y - curved.value(Y, S, act, e[q])) for q in range(300))
        assert far <= np.abs(Y[first:]).sum() + slack


def test_a_nest_is_proved_with_its_table_and_a_nest_that_is_left_is_not():
    """A small tanh network that forgets is proved, and the table is near it on real sequences; one that remembers for ever, and a nest smaller than the real memories, are not."""
    import nest
    W, X, V = np.array([[.5, .2], [-.3, .4], [.6, -.1]]), np.array([1., -.7, .4]), np.array([[.5, .3, -.2], [-.2, .4, .5]])
    net = (W, X, np.array([.1, 0, -.2]), V, np.zeros(2), np.array([1., .7]), 0., np.zeros(2), 1)
    got = nest.prove(net, seconds=30)
    assert got["proved"] and got["seen"] <= .15 and got["nest_seen"] <= 1          # `seen` is the written program alone, without the network
    assert got["distance"] <= .15 and got["wrong_accepted"] == [False, False]
    keeps = (np.array([[3.], [0.]]), np.array([.5, 1.]), np.zeros(2), np.array([[1., 0.]]), np.zeros(1), np.ones(1), 0., np.zeros(1), 1)
    assert not nest.prove(keeps, seconds=30)["proved"]
    box, blank = nest.make(net)
    small = box[:4] + (box[4] / 3,)
    nests = nest.stack(small, small, small, loose=np.inf)
    assert not all(nest.cover(net, nests, blank, n, .15, False, start, 4, 20000)[1] for n, start in ((3, False), (1, True), (2, True)))


def test_no_real_run_from_a_piece_of_a_nest_is_out_of_what_is_proved_of_it():
    """All kinds, with a known part of any shape, held or not in a wider nest: how far the memories go in the last box, and the output, against the real network."""
    import nest
    from curved import FAR, value
    from gates import play1
    rng, K, m = np.random.default_rng(6), nest.K, 4
    for run in range(120):
        kind = run % 4
        units = {0: 7, 1: 7, 2: 3 * m, 3: 2 * m}[kind]
        net = (rng.normal(size=(units, m)), rng.normal(size=units), rng.normal(size=units), rng.normal(size=(m, units)) / 3, rng.normal(size=m) / 5, rng.normal(size=m), .1, np.zeros(m), kind)
        shape = rng.normal(size=m) / 3, rng.normal(size=(m, K)) / 9, rng.normal(size=(m, 10)) / 9, np.linalg.qr(rng.normal(size=(m, m)))[0]
        box, wide, goal = [shape + (np.full(m, q),) for q in (rng.choice([.01, .3]), 1e3, .5)]
        n, S = 1 + run % 5, 1 + run % 5 + K + m
        nests = nest.stack(box, wide, goal, loose=rng.choice([1e-9, np.inf]))
        mid, half = rng.uniform(-.5, .5, S), rng.uniform(0, .5, S) * rng.choice([.01, .3, 1])
        e = rng.uniform(-1.5, 1.5, (200, S)).clip(-1, 1)
        u = mid + half * e
        old = u[:, n:n + K][:, ::-1]
        h = shape[0] + nest.lags(old, K, np.zeros(K)) @ np.hstack(shape[1:3]).T + u[:, n + K:] * box[4] @ shape[3].T
        for t in range(n):
            h = play1(net, h, u[:, t])
        worst, _, _, _ = nest.look(net, nests, np.zeros(K), mid, half, n, .15, False)
        assert nest.outside(h, nest.lags(np.hstack([old, u[:, :n]]), K + n, np.zeros(K)), goal) <= worst
        doubt, _, y, Y = nest.look(net, nests, np.zeros(K), mid, half, n, .15, True)
        e[:, n + K:] = 0
        assert max(abs(a - y - value(Y, S, n + FAR, b)) for a, b in zip(h @ net[5] + net[6], e)) <= doubt * .15


def test_a_network_that_is_a_formula_gives_the_formula():
    """relu units that calculate 0.6 x0 - 0.3 x1, whatever came before: the program is those two terms, for every length."""
    import nest
    X, W = np.array([1., -1, 0, 0]), np.array([[0., 0], [0, 0], [1, 0], [-1, 0]])
    V, out = np.array([[1., -1, 0, 0], [0, 0, 1, -1]]), np.array([.6, -.3])                  # memory: the last input, and the one before
    got = nest.prove((W, X, np.zeros(4), V, np.zeros(2), out, 0., np.zeros(2), 0), seconds=20)
    assert got["proved"] and got["pieces"] == 1 and got["seen"] <= .15
    assert "+0.6 x0" in got["formula"] and "-0.3 x1" in got["formula"]


def test_every_operation_of_enough_is_never_farther_than_it_says():
    """The three kinds of network of kinds.py with random weights: values, slopes and second slopes at random points."""
    import enough as E
    import kinds as K
    rng, M, m0 = np.random.default_rng(0), [12, 12, 12], {"state space": 5, "attention": 4, "ode": 4}
    for kind in K.NAMES:
        p = {q: rng.normal(size=s) * (s[1] + 1) ** -.5 for q, s in K.SHAPES[kind].items()}
        m, step = m0[kind], K.step_of(kind, p)
        C, B, u = .1 * rng.normal(size=(m, 4, 3)), rng.normal(size=(m, m)) * .5, rng.uniform(-1, 1, (3, 200))
        v = [E.Near.variable(M, j) for j in range(3)]
        still = E.Jet(E.Near.constant(np.zeros((m, m, m)), M))
        F = step(E.Jet(E.poly(C, v[:2]), E.Jet(E.Near.constant(B, M), still)), E.Jet(v[2]))
        H = np.einsum("rab,ap,bp->rp", C, E.cheb(u[0], 4), E.cheb(u[1], 3))
        say = lambda N: np.einsum("rabc,ap,bp,cp->rp", E.table(N.V.reshape([-1] + M)), *[E.cheb(u[j], M[j]) for j in range(3)])
        slope = lambda H: np.stack([step(H + 1e-30j * B[:, i:i + 1], u[2:]).imag / 1e-30 for i in range(m)], 1)
        second = np.stack([(slope(H + 1e-4 * B[:, i:i + 1]) - slope(H - 1e-4 * B[:, i:i + 1])) / 2e-4 for i in range(m)], 2)
        for real, N in ((step(H, u[2:]), F.f), (slope(H), F.d.f), (second, F.d.d.f)):
            assert (abs(real.reshape(-1, 200) - say(N)).max(1) <= N.e.sum(-1).ravel() + 1e-6).all(), kind
        # with a rest: what is left after the slopes
        r, y = np.array([.02, .2]), rng.normal(size=(m, 200))
        y /= np.linalg.norm(y, axis=0)
        T = step(E.Tube(E.Jet(E.poly(C, v[:2]), E.Jet(E.Near.constant(B, M), still)), np.zeros((m, 2)), r), E.Tube(E.Jet(v[2]), np.zeros((1, 2)), r))
        for k in range(2):
            d = r[k] * y
            told = step(H, u[2:]) + np.einsum("rip,ip->rp", slope(H), d) + np.einsum("rijp,ip,jp->rp", second, d, d) / 2
            far = step(H + B @ d, u[2:]) - told
            assert (abs(far).max(1) <= T.left[:, k] + 1e-6).all(), kind


def test_a_small_program_is_proved_and_what_is_claimed_of_a_changed_one_is_true():
    import enough as E
    import lens
    W, X = np.array([[.3, .1, 0], [.1, -.2, .1], [0, .1, .1]]), np.array([[.8], [.3], [-.4]])
    net = (lambda h, x: E.curve("tanh", W @ h + X @ x + np.array([[.1], [0], [-.1]]))), np.zeros(3), np.array([1., .5, .2]), .1
    p = lens.extract(*net, sizes=((1, 1), (1, 2)), forces=(1e-3,))
    assert p is not None and p["proof"] <= .15
    said = lens.attacked(*net, p)
    assert said["sound"] and all(claimed > .15 for seen, claimed in said["changed"] if seen > .15)
    forever = (lambda h, x: h + .1 * E.curve("tanh", x)), np.zeros(1), np.ones(1), 0.      # it never forgets
    assert lens.extract(*forever, sizes=((1, 1),), forces=(1e-3,)) is None


def test_the_peak_of_a_norm_is_never_under_a_point_and_is_near_it():
    import enough as E
    rng = np.random.default_rng(2)
    C = rng.normal(size=(3, 4, 4, 4, 4)) / 3. ** np.indices((4, 4, 4, 4)).sum(0)
    v = rng.uniform(-1, 1, (4, 200000))
    v[:, ::2] = np.sign(v[:, ::2])
    B = [E.cheb(q, 4) for q in v]
    seen = np.linalg.norm(np.einsum("rabcd,ap,bp,cp,dp->rp", C, *B, optimize=True), axis=0).max()
    top = E.peak(C, 1e-3, lambda q: np.linalg.norm(q, axis=0))[0]
    assert seen <= top <= seen * 1.1


def test_closed_region_only_if_the_program_never_leaves_it():
    import region as G
    from lens import at
    rng = np.random.default_rng(3)
    z = rng.uniform(-.6, .6, (1, 4000))
    region = G.Region(np.vstack([z, .3 * z ** 2 + rng.uniform(-.1, .1, (1, 4000))]), .1)
    law = np.zeros((2, 2, 2, 2))                                             # a' = .3 a + .2 x, b' = .1 b
    law[0, 1, 0, 0], law[0, 0, 0, 1], law[1, 0, 1, 0] = .3, .2, .1
    out = law.copy()
    out[1, 0, 0, 1] = .5                                                     # now the input throws b out
    p = np.vstack([region.points(rng, 5000), np.sign(rng.uniform(-1, 1, (1, 5000)))])
    far = lambda law: region.out([at(law, p)[j:j + 1] for j in range(2)]).max()
    assert region.stays(law) and far(law) <= 0 and not region.stays(out) and far(out) > 0


def test_a_proof_with_chains_of_norms_is_true_and_better_than_with_one_norm():
    pytest.importorskip("torch")                                                           # only to propose the norm
    import enough as E
    import lens
    import region as G
    W, X = np.array([[.3, .1, 0], [.1, -.2, .1], [0, .1, .1]]), np.array([[.8], [.3], [-.4]])
    net = (lambda h, x: E.curve("tanh", W @ h + X @ x + np.array([[.1], [0], [-.1]]))), np.zeros(3), np.array([1., .5, .2]), .1
    p = G.extract(*net, limit=.4, sizes=((1, 1),))
    assert p is not None and p.get("links") and lens.attacked(*net, p)["sound"]
    one = lens.certificate(*net, p["law"], p["chain"], p["u"], p["L"], p["out"], p["region"])
    assert p["proof"] < one.get("proof", 9)
    wrong = p["links"][0][1:], p["links"][1]                                 # norms that are not a chain can only make the bound larger, never false
    said = lens.certificate(*net, p["law"], p["chain"], p["u"], p["L"], p["out"], p["region"], ([p["links"][0][0]] + [.1 * F[::-1] for F in wrong[0]], wrong[1][:-1] + [.1 * wrong[0][-1][::-1]]))
    assert said.get("proof", 9) >= max(lens.distances(*net, p["law"], p["out"], said.get("z0", p["z0"]))[3:])


def test_what_has_to_be_remembered_does_not_depend_on_the_coordinates_or_on_useless_memory():
    from past_future import hankel
    law = lambda h, x: np.stack([.5 * h[0] + .4 * x[0], h[0] * x[0]])
    curved = lambda h, x: np.vstack([np.arcsinh(law(np.stack([np.sinh(h[0]), h[1]]), x)[:1]), law(np.stack([np.sinh(h[0]), h[1]]), x)[1:], .9 * h[2:] + x])   # the same in a curved memory, with a number that nobody reads
    a, b = hankel(law, np.zeros(2), np.array([0, 1.]), True), hankel(curved, np.zeros(3), np.array([0, 1., 0]), True)
    assert np.allclose(a, b, atol=2e-5) and a[0] > .1 and a[1] < 1e-4


def test_a_network_that_never_forgets_is_proved_and_wrong_programs_are_not():
    """Word 1 changes the mode for ever, and the mode changes the sign of the answer. The table of modes is found and not given."""
    pytest.importorskip("torch")                                                           # only to propose the program
    import two as T
    W, X = np.array([[8., 0], [0, .5]]), np.array([[0, 16., -16.], [.4, 0, 0]])           # one number keeps the mode (word 1 up, word 2 down), the other one follows the input
    step = T.step_of("tanh", dict(W=W, X=X, b=np.zeros((2, 1)), V=np.array([[1., 0], [0, 1]]), o=np.zeros((2, 1))))

    def net(h, x, w):
        x = T.E.join(x, *[0. * x + float(w == k) for k in (1, 2)]) if isinstance(x, T.Range) else T.told(x, w, 3)
        g = step(h[:2], x)
        return T.E.join(g, g[:1] * g[1:])
    net = net, np.array([.99933, 0, 0]), np.array([0, 0, 1.]), 0., 3
    p, said = T.extract(net, limit=.15, sizes=(.02, .01))
    assert said["proved"] and p["go"].shape == (3, 2) and (p["go"][0] == [0, 1]).all()
    assert T.attacked(net, p, said)["sound"]
    assert said["distance"] >= T.seen_far(net, p)
    k = (0, 0)
    wrong = p | dict(outs=p["outs"] | {k: p["outs"][k] + np.eye(1, len(p["outs"][k]))[0] * .4})
    refused = T.searched(net, wrong, .15, said["size"], said["way"])
    assert not refused["proved"] and refused["really"] > .15                               # with the inputs that show it


def test_ranges_hold_what_happens_inside_them():
    import two as T
    rng = np.random.default_rng(4)
    W = rng.normal(size=(3, 4))
    f = lambda v: T.E.curve("tanh", W @ v) * T.E.curve("relu", v[:3]) + T.E.curve("logistic", v[1:]) - T.E.curve("softmax", v)[:3]
    mid, half = rng.normal(size=(4, 50)), rng.uniform(.01, .4, (4, 50))
    r = f(T.variables(mid, half))
    for _ in range(200):
        assert (abs(f(mid + half * rng.uniform(-1, 1, mid.shape).round(rng.integers(0, 3))) - r.v) <= r.reach(half)).all()


def test_a_program_comes_out_of_answers_alone():
    """Nothing is given but a function that answers. The law is found, the streams say how near it is, and a changed program is seen to be far."""
    pytest.importorskip("torch")
    import ask

    def answers(x, w):
        z, y = np.zeros(len(x)), []
        for t in range(x.shape[1]):
            z = .5 * z + .5 * x[:, t]
            y.append(.8 * z)
        return np.array(y).T
    p, far = ask.extract(answers, 1)
    assert p["numbers"] == 1 and ask.size(p) <= 6
    said, worst = ask.sampled(answers, p, 1, 3, part=1e-3)
    assert said["worst"] == worst.max() < .05 and said["streams"] == 20713
    assert ask.sampled(answers, p | dict(laws=-p["laws"]), 1, 3, part=1e-2)[0]["worst"] > .3
    x, w = ask.streams(np.random.default_rng(0), 5, 7, 3)
    assert x.shape == w.shape == (5, 7) and abs(x).max() <= 1 and set(w.ravel()) <= {0, 1, 2}


def test_balls_prove_a_near_program_for_every_stream_and_refuse_a_wrong_one():
    pytest.importorskip("numba")
    import cover
    import enough as E

    class Toy:
        """A network of one tanh and one relu, and a formula that is near, or that is not."""
        start = np.zeros(3)

        def __init__(self, a, b):
            self.a, self.b = a, b

        def step(self, s, x):
            u = .6 * s[:1] + .5 * x
            z = self.a * (.6 * s[2:3] + .5 * x)
            return E.join(E.curve("tanh", u), E.curve("relu", .3 * s[1:2] + .4 * x + .1), cover.clip(z + self.b * z * z * z))

        def apart(self, s, x):
            return s[:1] - s[2:3] + .1 * s[1:2] - .02

    class Bent(cover.Ruler):
        """A ruler that changes with the state, written by hand."""
        def __init__(self):
            self.middle, self.width, self.P = np.zeros(3), np.array([.4, .3, .4]), np.diag([1., .3, 1.])
            self.B = np.random.default_rng(3).uniform(-.08, .08, (3, 3, 3))

    ruler = Bent()
    good, bad = cover.cover(Toy(.97, -.22), ruler, .05, limit=.2), cover.cover(Toy(-.97, .22), ruler, .05, limit=.2)
    assert good["proved"] and not bad["proved"] and bad["why"] == "answers" and bad["replayed"] > .2      # refused with a list of inputs that really fails
    rng = np.random.default_rng(0)
    s, most = np.zeros((3, 5000)), 0
    for _ in range(60):
        x = rng.choice([-1., 1., 0.], (1, 5000)) * rng.random((1, 5000)) ** .2
        most, s = max(most, abs(Toy(.97, -.22).apart(s, x)).max()), Toy(.97, -.22).step(s, x)
    assert .05 < most <= good["distance"] <= .2
    c, r, a, h = rng.uniform(-.8, .8, (3, 40)), .2, rng.uniform(-.9, .9, 40), np.full(40, .1)       # and each look: no point of the ball goes farther than what is said
    _, far, U, there, still, moved, V, corners = cover.look(Toy(.97, -.22), ruler, c.T, np.full(40, r), a, h)
    for i in range(40):
        d = rng.normal(size=(3, 2000))
        inside, x = c[:, [i]] + np.linalg.inv(ruler(c.T[[i]])[0]) @ (r * d / np.linalg.norm(d, axis=0)), a[i] + h[i] * rng.uniform(-1, 1, (1, 2000))
        gone = np.linalg.norm(there[i] @ (Toy(.97, -.22).step(inside, x) - U.v[:, [i]]), axis=0).max()
        assert gone <= still[i] + moved[i] and abs(Toy(.97, -.22).apart(inside, x)).max() <= far[i]
        if not corners[i]:                                                                    # and the same in a part of the piece, that is not looked at again
            z, less, more = cover.finer(V, np.array([i]), np.array([.5]), np.array([.25]))
            part = a[i] + h[i] * (.5 + .25 * (x - a[i]) / h[i])
            assert np.linalg.norm(there[i] @ Toy(.97, -.22).step(inside, part) - z.T, axis=0).max() <= less[0] + more[0]


def test_the_printed_program_is_the_one_that_is_tested():
    pytest.importorskip("torch"), pytest.importorskip("numba")
    import ask
    import loop
    rng, es = np.random.default_rng(0), ask.powers(2, 3)
    p = ask.rounded(dict(go=np.zeros((1, 1), int), k0=0, z0=rng.normal(size=2) / 9, laws=rng.normal(size=(1, 2, len(es))) * .123456789, outs=rng.normal(size=(1, len(es))) * 1e-3, degree=3, numbers=2))
    p["laws"][0, 1, 3:9] = 0
    x, w = ask.streams(rng, 50, 40, 1)
    again = loop.back(ask.text(p))
    assert ask.text(again) == ask.text(p) and np.allclose(ask.run(again, x, w), ask.run(p, x, w), atol=1e-12)
