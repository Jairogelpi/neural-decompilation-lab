"""INV-00, pilot on storage: checks of the code with small networks, without training."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "research" / d) for d in ("INV-00", "INV-01.07")]
import storage as S  # noqa: E402

# 3 x + 5 through two layers, right for any x
NET = [(np.array([[1., -1, .5]]), np.zeros(3)), (np.array([[1., 0], [0, 1], [0, 0]]), np.zeros(2)), (np.array([[3.], [-3]]), np.array([5.]))]


def test_the_change_can_be_written_in_the_first_layer_or_in_the_last_one():
    assert np.allclose([S.line(NET)[k] for k in ("slope", "constant", "bend", "slope_far")], [3, 5, 0, 3])
    for where in ("first", "last"):
        q = S.line(S.by_hand(NET, where))
        assert np.allclose([q["slope"], q["constant"], q["bend"]], [7, 5, 0])


def test_matching_undoes_another_order_of_the_units():
    rng = np.random.default_rng(0)
    net = [(rng.normal(size=(1, 6)), rng.normal(size=6)), (rng.normal(size=(6, 6)), rng.normal(size=6) + 2), (rng.normal(size=(6, 1)), rng.normal(size=1))]
    orders = [rng.permutation(6), rng.permutation(6)]
    other, x = S.reorder(net, orders), np.linspace(-1, 1, 50)[:, None]
    assert np.allclose(S.forward(net, x)[1], S.forward(other, x)[1])
    assert np.allclose(S.forward(net, x)[0][1], S.forward(S.reorder(other, S.matching(net, other)), x)[0][1])


def test_add_changes_only_the_layers_asked_for():
    other = S.by_hand(NET, "last")
    assert all(np.allclose(a, b) for p, q in zip(S.add(NET, other, NET), other) for a, b in zip(p, q))
    assert np.allclose(S.line(S.add(NET, other, NET, [0, 1]))["slope"], 3)


def test_reading_counts_the_three_criteria():
    good, bad = dict(slope=7.2, constant=5.1), dict(slope=7.2, constant=6)
    row = {"all": good, "other start, matched": bad, "only 1": dict(slope=3.5), "only 2": dict(slope=6.5), "only 3": dict(slope=3)}
    assert S.reading([row, row]) == dict(P1=2, P2=[0, 2, 0], P3=0, of=2)
