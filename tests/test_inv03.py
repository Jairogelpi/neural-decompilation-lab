"""INV-03: the networks built by hand do what they say, and the check tells an easy true program from a false one."""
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
