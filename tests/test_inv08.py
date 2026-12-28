"""A program with short sentences, taken out of a trained network (research/INV-08)."""
import sys
from pathlib import Path
import numpy as np, pytest
torch = pytest.importorskip("torch")
R = Path(__file__).resolve().parents[1] / "research"
for d in ("INV-04", "INV-05", "INV-08"): sys.path.insert(0, str(R / d))
import judge, qcert, rules, short, table, text, write  # noqa: E401,E402
def tiny(m=6):
    torch.manual_seed(2); net = text.Net("qrnn", m); short.cut(net, (3, 3, 4), (torch.ones(192), torch.ones(2 * m), torch.ones(2 * m))); return short.take(net.double())
def test_no_sentence_has_more_terms_than_it_says():
    assert [int((W != 0).sum(1).max()) for W, _ in tiny()] == [3, 3, 4]
def test_the_text_is_the_program():
    """The file of Python alone, the matrices with numpy, and the network of torch say the same."""
    N = tiny(); d = 3; s, _ = write.write(N, d, "0"); space = {}; exec(s, space); words = "def f(x):\n    return x"; x = np.array([95 if c == "\n" else ord(c) - 32 for c in words]); P = [(W.round(d), b.round(d)) for W, b in N]
    say = np.array([[q[c] for c in space["LETTERS"]] for q in space["read"](words)]); assert abs(say - qcert.logits(P, x, 6, 96)).max() < 1e-9
    assert abs(say - short.go(short.put(P, torch.float64), torch.tensor(x)[None])[0][0].detach().numpy()).max() < 1e-9
def test_a_network_calculates_like_itself_and_not_like_another():
    a = short.put(tiny(), torch.float64); torch.manual_seed(9); b = text.Net("qrnn", 6).double(); g = np.random.default_rng(0); x = torch.tensor(g.integers(0, 96, (2, 5, 20))); f = lambda n: judge.effects(n, *x, at=15, after=4)
    p, q = f(a), f(b); assert p.shape[0] == 12 and np.isfinite(p).all() and abs(p).sum() > 0; assert abs(np.corrcoef(p.ravel(), q.ravel())[0, 1]) < .9
def test_an_effect_is_what_the_network_does_with_that_unit_changed():
    N = tiny(); net = short.put(N, torch.float64); g = np.random.default_rng(0); x = torch.tensor(g.integers(0, 96, (2, 1, 20))); e = judge.effects(net, *x, at=15, after=1)[6 + 2]; hs = [short.go(net, q)[1][1][0, 15] for q in x]; W = net.o.weight[:, 6 + 2]
    d = (W * (hs[1][2] - hs[0][2])).detach().numpy(); assert abs(e - (d - d.mean())).max() < 1e-9       # the last layer: only its own weights
def test_the_table_is_a_probability_and_has_the_numbers_it_says():
    v = np.random.default_rng(1).choice(5, 20000, p=[.5, .2, .1, .1, .1]).astype(np.uint8); v[1::2] = v[::2]; T = table.Table(v).cut(300); assert T.numbers <= 300 and all(abs(p.sum() - 1) < 1e-9 and (p > 0).all() for p in T.kept.values()); assert T.loss(v[:4000]) < 1.0
def test_a_rule_holds_for_every_memory_before_it():
    """Any memory in [-1, 1], also at the corners: no answer goes out of what `rules` says, and a letter that is decided does not change."""
    N = tiny(); net = short.put(N, torch.float64); g = np.random.default_rng(4); m = 6; out = decided = 0
    for n in (2, 4, 8, 16):
        x = g.integers(0, 96, (10, n)); top, ok, y, far = rules.says(N, x); decided += ok.sum(); one = torch.nn.functional.one_hot(torch.tensor(x), 96).double()
        for k in range(60):
            v = torch.tensor(g.uniform(-1, 1, (3, 10, m)) if k % 2 else g.choice([-1., 1.], (3, 10, m))); r = judge.Run(net); st = (v[0], v[1], v[0])
            for t in range(1, n): said, st = r.step(one[:, t], one[:, t - 1], st)
            s = said.detach().numpy(); out += (abs(s - y) > far + 1e-9).sum() + (s.argmax(1) != top)[ok].sum()
    assert out == 0 and decided > 0
