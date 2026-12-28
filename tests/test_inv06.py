import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "INV-06"))
import nets  # noqa: E402


@pytest.mark.parametrize("kind", ["gru", "lstm", "transformer"])
def test_the_list_of_operations_is_the_network_and_the_bound_holds(kind):
    torch.manual_seed(1)
    net = nets.torch_net(kind, 4, 5).double()
    if kind != "transformer":
        with torch.no_grad():
            net.g.weight_hh_l0 *= .1
            net.g.bias_hh_l0[:8 if kind == "gru" else 16] += net.g.bias_ih_l0[:8 if kind == "gru" else 16]
            net.g.bias_ih_l0[:8 if kind == "gru" else 16] = 0
    x = np.random.default_rng(0).integers(0, 96, (3, 5))
    want = net(torch.tensor(x)).detach().numpy()
    N = nets.write_as_net(kind, net, 5)
    assert abs(nets.run(N, x).reshape(want.shape) - want).max() < 1e-9
    for k in (30, 40) if kind == "transformer" else (12, 16):    # each normalization costs some 3 digits
        P = nets.Copy(N, k)
        r = nets.bounds(N, P, chip=0)
        assert r, "with these digits there is a bound"
        seen = abs(nets.run(N, x) - nets.run(P.net, x)).max()
        assert seen <= r[0][N.out].max() + 1e-11
    if kind == "transformer":
        return
    one = nets.write_as_net(kind, net, None)                      # one step, for ever: the same answers
    assert abs(nets.run(one, x[0][:, None]).reshape(want[0].shape) - want[0]).max() < 1e-9
    r = nets.bounds(one, nets.Copy(one, 12))
    if kind == "gru":
        assert r and (r[0][one.next] <= r[0][:one.m]).all() and (r[1][one.next] <= r[1][:one.m]).all()


def test_the_copies_have_the_digits_they_say():
    N = nets.Net()
    N.look(0, np.random.default_rng(0).normal(size=(3, 7)))
    N.out = N.layer(np.random.default_rng(1).normal(size=(2, 3)), [0, 1, 2], [.123456, 0.])
    P = nets.Copy(N, 3)
    for op, w, off in zip(N.ops, P.whole, P.off):
        for a, i, e in zip(nets.numbers(op), w, off):
            assert (abs(np.array(a) - np.array(i, float) / 1000) <= np.array(e) + 1e-15).all()
    assert P.whole[3][1] == [123]
