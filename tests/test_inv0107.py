"""INV-01.07: hand-built mechanisms, code checks of the method and of the score. No evaluation seed."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "INV-01.07"))
import method as M  # noqa: E402
import nets as N  # noqa: E402

OPS = ("a+b", "a*b")
X = N.inputs(np.random.default_rng(0), 1000)


@pytest.mark.parametrize("kind", ["K1", "K2", "K3"])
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
