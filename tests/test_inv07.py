"""The copy that says how far it can be from the network while it reads (research/INV-07)."""
import os, subprocess, sys
from pathlib import Path
import numpy as np, pytest
torch = pytest.importorskip("torch")
R = Path(__file__).resolve().parents[1] / "research"
for d in ("INV-04", "INV-06", "INV-07"): sys.path.insert(0, str(R / d))
import live, nets  # noqa: E402
CHECK = os.environ.get("LIVECHECK", str(R.parent / "theory/.lake/build/bin/livecheck"))
def small(kind, n=8, T=5):
    torch.manual_seed(3); net = nets.torch_net(kind, n, T=T).double(); N = nets.write_as_net(kind, net, T if kind == "transformer" else None); g = np.random.default_rng(1); x = g.integers(0, 96, (1, T) if kind == "transformer" else (12, 1)); return N, x
@pytest.mark.parametrize("kind", ["gru", "lstm", "transformer"])
@pytest.mark.parametrize("keep", [1, 40])
def test_the_error_is_never_over_the_guarantee(kind, keep):
    N, x = small(kind); true = nets.run(N, x); last = np.inf
    for k in (3, 5, 7):
        L = live.Live(N, nets.Copy(N, k), keep, kind == "transformer"); worst = 0.
        for q, y in zip(x, true): c, b = L.step(q); assert (abs(c - y.reshape(-1)) <= b).all(); worst = max(worst, b.max())
        assert worst < last; last = worst
    assert last < 1e-3
def test_a_copy_that_is_wrong_enough_is_seen():
    N, x = small("gru"); C = nets.Copy(N, 6); P = C.net; L = live.Live(N, C, 40); i = next(i for i, h in enumerate(L.h) if P.ops[i][0] == nets.LIN and h > 0); o = P.ops[i]; P.ops[i] = (o[0], o[1], o[2] + .5, *o[3:])
    assert any((abs(c - y.reshape(-1)) > b).any() for (c, b), y in zip(map(L.step, x), nets.run(N, x)))
@pytest.mark.skipif(not Path(CHECK).exists(), reason="livecheck is not built")
@pytest.mark.parametrize("kind", ["gru", "lstm", "transformer"])
def test_the_program_of_the_theorem_says_nearly_the_same(kind, tmp_path):
    import lean
    N, x = small(kind); mint = kind == "transformer"; f = tmp_path / "live.txt"; f.write_text(lean.file_of(N, x, 5, 1, mint)); out = subprocess.run([CHECK, str(f)], capture_output=True, text=True, check=True).stdout.strip().split("\n"); L = live.Live(N, nets.Copy(N, 5), 1, mint); assert len(out) == len(x)
    for l, q, y in zip(out, x, nets.run(N, x)):
        g, c = l.split("|"); c = np.array([int(i) / lean.D for i in c.split()]); g = int(g) / lean.D; mine, b = L.step(q); assert abs(c - mine).max() < 1e-6 and abs(c - y.reshape(-1)).max() <= g and g == pytest.approx(b.max(), rel=.05)
