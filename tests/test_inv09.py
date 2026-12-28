"""Rules about the text, right for every text of every length (research/INV-09)."""
import sys
from pathlib import Path
import numpy as np, pytest
torch = pytest.importorskip("torch")
R = Path(__file__).resolve().parents[1] / "research"
for d in ("INV-04", "INV-05", "INV-08", "INV-09"): sys.path.insert(0, str(R / d))
import attack, rule, text  # noqa: E401,E402
def tiny(m=5, seed=2, large=1.):
    torch.manual_seed(seed); net = text.Net("qrnn", m).double(); return net, [(a.weight.detach().numpy() * large, a.bias.detach().numpy()) for a in (*net.l, net.o)]
def test_the_reader_is_the_network():
    net, N = tiny(); x = np.random.default_rng(0).integers(0, 96, (4, 9)); assert abs(attack.Reader(N, torch.float64).run(attack.Reader(N, torch.float64).hot(x)) - net(torch.tensor(x))[:, -1]).max() < 1e-12
@pytest.mark.parametrize("large", [1., 4.])
@pytest.mark.parametrize("wide", [1., 2.])
def test_no_text_goes_out_of_the_bound(large, wide):
    """Rules with letters that are free, texts of any length before them, also none, and letters found by going downhill."""
    _, N = tiny(large=large); B = rule.Bound(N, wide=wide, small=1e-2); X = attack.Reader(N, torch.float64); g = np.random.default_rng(3); some = g.integers(0, 96, 5000).astype(np.uint8); least = 9.
    for n in (1, 2, 3, 5, 9, 14):
        for free in (0, .3, .7):
            q = np.where(g.random(n) < free, rule.ANY, g.integers(0, 96, n)); st = B.read(q)[-1]
            for past in (0, 1, 3, 20):
                y = X.run(X.hot(attack.fill(q, some, g, 300, past)))
                for top in (0, 7): d = float(attack.room(y, top).min()) - B.room(st, top); least = min(least, d); assert d > 0
    assert least < 1.                                                         # and the bound is not empty
def test_the_states_that_were_read_can_be_used_again():
    _, N = tiny(); B = rule.Bound(N); q = np.array([3, 7, -1, 5, 9, 1]); st = B.read(q); p = q.copy(); p[3] = -1; assert B.room(B.read(p, st, 3)[-1], 2) == B.room(B.read(p)[-1], 2)
def test_a_smaller_rule_is_still_proved_and_a_wrong_one_is_seen():
    _, N = tiny(large=3.); B, R32, X = rule.Bound(N), attack.Reader(N), attack.Reader(N, torch.float64); g = np.random.default_rng(1); some = g.integers(0, 96, 5000).astype(np.uint8); proved = wrong = 0
    for _ in range(12):
        x = g.integers(0, 96, 24); top = int(X.run(X.hot(x[None])).argmax()); q, n = rule.smallest(B, x, top)
        if q is not None:
            proved += 1; k = q >= 0; assert (q[k] == x[24 - len(q):][k]).all() and k.sum() <= n and B.room(B.read(q)[-1], top) > 0; assert attack.letters(R32, X, q, top, some, g, past=8, starts=12, turns=6) is None
            t = attack.letters(R32, X, q[:0], top, some, g, past=8, starts=12, turns=6); wrong += t is not None and int(X.run(X.hot(t[None])).argmax()) != top
    assert proved and wrong
@pytest.mark.parametrize("large", [1., 4.])
def test_no_text_goes_out_of_the_bound_seen_from_the_answer(large):
    """Any prices, good or bad, with letters that are free and any text before, also none; and the best prices are better than the first bound."""
    import dual
    _, N = tiny(large=large); B = rule.Bound(N); Q = dual.Dual(B, far=4); X = attack.Reader(N, torch.float64); g = np.random.default_rng(5); some = g.integers(0, 96, 5000).astype(np.uint8); gain = []
    for n in (1, 2, 4, 7):
        for free in (0, .5):
            x = np.where(g.random(n) < free, rule.ANY, g.integers(0, 96, n)); x[0] = 5; S = Q.read(x); a, b, z = Q.first_prices(S)
            for top in (0, 7):
                least = min(float(attack.room(X.run(X.hot(attack.fill(x, some, g, 400, past))), top).min()) for past in (0, 1, 2, 9)); got = [Q.sure(S, top, (torch.tensor(a * k + z[0] * w * g.normal(size=a.shape)), torch.tensor(b * k + z[1] * w * g.normal(size=b.shape)))) for k, w in ((1, 0), (0, 0), (1, 1), (.5, .3))]
                best = Q.room(x, top, turns=40, stop=False)[0]; assert max(got + [best]) < max(least, 1e-8), (n, free, top); gain.append(best - B.room(B.read(x)[-1], top))
    assert np.mean(gain) > 0
def test_the_tree_of_texts_is_exact():
    """`tree` says yes only under the least of every text of 4 letters or fewer, and it does say yes just under it when the memory is short."""
    import dual
    _, N = tiny(); N[0] = (N[0][0], np.r_[N[0][1][:5], N[0][1][5:] - 6.]); B = rule.Bound(N); Q = dual.Dual(B); g = np.random.default_rng(8); w0, w1 = (torch.tensor(g.normal(size=5)) for _ in range(2)); x0 = 11
    def value(past):
        h, old = np.zeros(5), 96; c = [h]
        for a in [*past, x0]: h = B.F[:, a, old] * h + (1 - B.F[:, a, old]) * B.Z[:, a, old]; old = a; c.append(h)
        return float(w0.numpy() @ c[-2] + w1.numpy() @ c[-1])
    pasts = [()] + [(a,) for a in range(96)] + [tuple(g.integers(0, 96, 4)) for _ in range(3000)]; low = [(value((b, a)), (b, a)) for a in range(96) for b in range(96)]; least = min(min(map(value, pasts)), min(low)[0], *(value((c, *min(low)[1])) for c in range(96)))
    assert not Q.tree(w0, w1, x0, least + 1e-9) and Q.tree(w0, w1, x0, least - .02)
def test_the_cases_prove_only_what_is_true():
    """A rule that the bound alone does not prove and that its cases do: every pair of letters before it, none, and thousands of longer texts."""
    import dual, time
    _, N = tiny(large=2., seed=3); B = rule.Bound(N); Q = dual.Dual(B, far=4); X = attack.Reader(N, torch.float64); x = np.random.default_rng(6).integers(0, 96, 14); top = int(X.run(X.hot(x[None])).argmax()); n, p = dual.suffix(Q, x, top); q = x[14 - n + 1:]
    r, y = Q.room(q, top, turns=100, prices=tuple(v[:, 1:] for v in p), wait=True); W = dual.Split(Q, X, top, time.time() + 90); assert r <= 0 and W.holds(q, y) and W.cases > 10
    two = np.hstack([np.stack(np.meshgrid(range(96), range(96)), -1).reshape(-1, 2), np.tile(q, (96 ** 2, 1))]); some = np.random.default_rng(2).integers(0, 96, 5000).astype(np.uint8)
    for t in (q[None], two[:96, 1:] * 0 + np.c_[np.arange(96), np.tile(q, (96, 1))], two, *(attack.fill(q, some, np.random.default_rng(k), 4000, k) for k in (3, 12))): assert float(attack.room(X.run(X.hot(t)), top).min()) > 0
    changes = lambda k: bool((X.run(X.hot(np.c_[two[:, :2], np.tile(x[14 - k:], (96 ** 2, 1))])).argmax(1) != top).any()); k = max((k for k in range(1, n) if changes(k)), default=0); assert k
    r, y = Q.room(x[14 - k:], top); assert r <= 0 and not dual.Split(Q, X, top, time.time() + 5).holds(x[14 - k:], y)
def test_a_list_of_rules_speaks_only_where_it_fits():
    """Classes: a language where after a digit comes always "x", and after a quote what was before it. The wide rule is found, it is used again, and the words are those that a person sees."""
    import classes as C
    c = lambda s: np.array([95 if a == "\n" else ord(a) - 32 for a in s], np.uint8); w = C.words(c("a='b(' #('\n(x\n)y")); assert "".join(map(str, w[0])) == "00111000000000000"[:len(w[0])] and w[1].tolist() == [0] * 7 + [1] * 3 + [0] * 6 and w[2].tolist() == [0] * 11 + [1] * 3 + [0] * 2
    g = np.random.default_rng(0); t = g.integers(0, 96, 40000).astype(np.uint8); say = np.where(C.DIG[t], ord("x") - 32, 0).astype(np.uint8); D = C.prepare(t, say, 100, 39000); C.begin(D); i = int(np.flatnonzero(D["y"])[0]); rule = C.grow((i, 1.))
    assert rule == (((0, 96 + [n for n, _ in C.CLASSES].index("digit")),), ord("x") - 32) and C.tell(*rule) == "<digit> -> 'x'"; R = [rule, (((0, int(D["x"][0, i])),), rule[1])]; got = [C.score(q) for q in R]; j, base, spent = C.choose(R, got, D, 10); assert j == [0] and base == 0 and spent == 3
    D["y"][D["x"][0] == 17] = 5; R = [rule, (((0, 17),), 5)]; j, base, spent = C.choose(R, [C.score(q) for q in R], D, 10); assert j == [0, 1] and C.judge(R, base, D)["same"] == 1 and C.judge(R[::-1], base, D)["same"] < 1; D["y"] = C.prepare(t, say, 100, 39000)["y"]   # the narrow rule corrects the wide one
    q = C.judge([rule], base, D); assert q["same"] == 1 and q["right_where_it_speaks"] == 1 and abs(q["covered"] - 10 / 96) < .02
