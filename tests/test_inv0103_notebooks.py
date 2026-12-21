"""INV-01.03 reproducibility: re-running each notebook prints exactly its stored outputs."""
import importlib.util
import json
from pathlib import Path

import pytest

D = Path(__file__).resolve().parents[1] / "research" / "INV-01.03"
spec = importlib.util.spec_from_file_location("run_notebooks", D / "run_notebooks.py")
rn = importlib.util.module_from_spec(spec); spec.loader.exec_module(rn)


@pytest.mark.parametrize("path", rn.notebooks(), ids=lambda p: p.stem)
def test_notebook_outputs(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    want = ["".join(o["text"]) for c in nb["cells"] if c["cell_type"] == "code" for o in (c["outputs"] or [{"text": ""}])]
    skip = lambda s: [l for l in s.splitlines() if not l.startswith("tiempo")]  # wall-clock timings vary by machine
    assert [skip(s) for s in rn.run(nb)] == [skip(s) for s in want]
