"""Execute the INV-01.03 notebooks and store each code cell's printed output (no Jupyter needed)."""
import contextlib
import io
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def notebooks():
    return sorted(HERE.glob("INV_01_03_*.ipynb"))


def run(nb):
    """Printed output of each code cell, executed in order in one namespace (cwd = repo root)."""
    os.chdir(HERE.parents[1])
    ns, outs = {}, []
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec("".join(c["source"]), ns)
            outs.append(buf.getvalue())
    return outs


if __name__ == "__main__":
    for p in notebooks():
        nb = json.loads(p.read_text(encoding="utf-8"))
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        for c, out in zip(code, run(nb)):
            c["outputs"] = [{"output_type": "stream", "name": "stdout", "text": out.splitlines(keepends=True)}] if out else []
            c["execution_count"] = None
        p.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("ok", p.name)
