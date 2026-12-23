"""The 1,000 controls of controls.py on Modal: one case at a time per container, one dedicated core, one thread.

  modal run research/INV-02/modal_controls.py --smoke    # 4 development cases (indices >= 1000), nothing written
  modal run research/INV-02/modal_controls.py            # the 1,000 cases -> results/<name>.json

Same cases, verifier, 60 s and criterion as controls.py. A case stopped at TIMEOUT_S counts as undetermined.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
TIMEOUT_S, CONTAINERS = 110, 100    # 1,000 cases x 110 s = 31 core-hours at the very most

image = modal.Image.debian_slim(python_version="3.14").pip_install("numpy==2.5.5").env({"OPENBLAS_NUM_THREADS": "1"})
if modal.is_local():
    for f in ("INV-02/verifier.py", "INV-02/controls.py", "INV-01.07/nets.py"):
        image = image.add_local_file(HERE.parent / f, f"/ndl/research/{f}")
app = modal.App("inv-02-controls", image=image)


def digest(folder):
    return [hashlib.sha256((Path(folder) / f).read_bytes()).hexdigest() for f in ("INV-02/verifier.py", "INV-02/controls.py", "INV-01.07/nets.py")]


@app.function(cpu=(1.0, 1.0), memory=(1024, 4096), timeout=TIMEOUT_S, max_containers=CONTAINERS, scaledown_window=20)
def solve(family, i, expected):
    assert digest("/ndl/research") == expected
    sys.path.insert(0, "/ndl/research/INV-02")
    import controls
    t0 = time.process_time()
    row = controls.solve((family, i))
    return json.dumps(dict(row, cpu_s=time.process_time() - t0))


@app.local_entrypoint()
def main(smoke: bool = False, name: str = "verifier_controls_modal"):
    sys.path.insert(0, str(HERE))
    import controls
    out = HERE / "results" / f"{name}.json"
    if out.exists() and not smoke:
        sys.exit(f"{out} already exists")
    jobs = [(f, 1001) for f in controls.SIZES] if smoke else [(f, i) for f, n in controls.SIZES.items() for i in range(n)]
    t0, rows, h = time.time(), [], digest(HERE.parent)
    for res, job in zip(solve.starmap([(*j, h) for j in jobs], return_exceptions=True), jobs):     # starmap first: zip then exhausts it
        if isinstance(res, modal.exception.FunctionTimeoutError):
            _, _, _, truth, eps = controls.case(*job)
            rows.append(dict(family=job[0], case=job[1], truth=float(truth), eps=float(eps), right="certified" if eps > truth else "counterexample",
                             sound=True, status="undetermined", bound=None, boxes=0, seconds=TIMEOUT_S, cpu_s=TIMEOUT_S, timeout=True))
        elif isinstance(res, BaseException):
            rows.append(dict(family=job[0], case=job[1], failed=f"{type(res).__name__}: {res}"))
        else:
            rows.append(json.loads(res))
    if not smoke:
        out.write_text(json.dumps(rows, indent=0), encoding="utf8", newline="\n")
    failed = [r for r in rows if "failed" in r]
    print("sha256", *h, sep="\n")
    print("crashed", len(failed), failed[:3])
    ok = not failed
    for f in controls.SIZES:
        q = [r for r in rows if r["family"] == f and "failed" not in r]
        wrong = sum(r["status"] not in (r["right"], "undetermined") or not r["sound"] for r in q)
        und = sum(r["status"] == "undetermined" for r in q)
        ok &= wrong == 0 and und <= .05 * len(q)
        t = sorted(r["seconds"] for r in q)
        print(f, len(q), "wrong", wrong, "undetermined", und, "seconds median %.2f max %.1f" % (t[len(t) // 2], t[-1]) if t else "")
    print("PASS" if ok else "FAIL", "%.2f core-h, %.1f min" % (sum(r.get("seconds", 0) for r in rows) / 3600, (time.time() - t0) / 60))
