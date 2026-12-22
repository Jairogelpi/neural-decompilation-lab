"""INV-01.07: hand-built mechanisms, code checks of the method and of the score. No evaluation seed."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "INV-01.07"))
import common as C  # noqa: E402
import directions as D  # noqa: E402
import method as M  # noqa: E402
import nets as N  # noqa: E402

OPS = ("a+b", "a*b")
X = N.inputs(np.random.default_rng(0), 1000)


@pytest.mark.parametrize("kind", ["K1", "K2", "K3", "K4"])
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
