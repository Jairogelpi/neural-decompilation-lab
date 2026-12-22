"""Phase A on Modal, one process and one thread per container.

  modal run research/INV-01.05/modal_phase_a.py               # pilot: seeds 0-9 → results/pilot_a.jsonl
  modal run research/INV-01.05/modal_phase_a.py --approved    # evaluation seeds → results/phase_a.jsonl (clean commit only)

Re-running skips finished tasks. Records of another code version are refused.
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
FIT_TIMEOUT_S, CONTAINERS, CPU_LIMIT_H, RSS_LIMIT_MB = 1200, 100, 40.0, 8192

image = modal.Image.debian_slim(python_version="3.14")
if modal.is_local():
    image = (image.add_local_file(ROOT / "requirements.txt", "/ndl/requirements.txt", copy=True)
             .add_local_file(HERE / "requirements.txt", "/ndl/research/INV-01.05/requirements.txt", copy=True)
             .run_commands("pip install -q -r /ndl/requirements.txt -r /ndl/research/INV-01.05/requirements.txt")
             .add_local_dir(HERE, "/ndl/research/INV-01.05", ignore=["results", "**/__pycache__"])
             .add_local_dir(HERE.parent / "INV-01.04", "/ndl/research/INV-01.04", ignore=["results", "**/__pycache__", "*.ipynb"])
             .add_local_dir(ROOT / "src", "/ndl/src", ignore=["**/__pycache__"]))
app = modal.App("inv-01-05-a", image=image)


@app.function(cpu=1.0, memory=(2048, RSS_LIMIT_MB), timeout=FIT_TIMEOUT_S, max_containers=CONTAINERS, scaledown_window=20)
def run_task(task, expected):
    sys.path.insert(0, "/ndl/research/INV-01.05")
    import run_phase_a as r
    assert r.version() == expected, (r.version(), expected)
    t0 = time.time()
    recs = r.run(tuple(task))
    return json.dumps([dict(x, wall_s=time.time() - t0) for x in recs])


def admitted(spent_s, left):
    """Tasks that can start now: even if all of them reach the timeout, the total stays within the limit."""
    return max(0, min(left, math.floor((CPU_LIMIT_H * 3600 - spent_s) / FIT_TIMEOUT_S + 1e-9)))


@app.local_entrypoint()
def main(approved: bool = False):
    sys.path.insert(0, str(HERE))
    import run_phase_a as r
    git = lambda *a: subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True).stdout.strip()
    commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--", ".", ":(exclude)results"))
    if approved and dirty:
        sys.exit("evaluation needs a clean commit of research/INV-01.05")
    out = r.RESULTS / ("phase_a.jsonl" if approved else "pilot_a.jsonl")
    out.parent.mkdir(exist_ok=True)
    version, old = r.version(), r.load(out)
    if any(x["version"] != version for x in old):
        sys.exit(f"{out} holds records of another version (current {version}); move it away first")
    done = {(x["cell"], x["seed"], x["method"], 0 if x["method"] == "spex" else x["M"]) for x in old}
    todo = [t for t in r.tasks(r.EVAL_SEEDS if approved else r.PILOT_SEEDS) if t not in done]
    todo.sort(key=lambda t: -(r.CELLS[t[0]]["n"] ** 2 * max(t[3], 2000) * (4 if t[2] == "lasso3" else 1)))   # long tasks first
    print(f"version {version}, {len(done)} tasks done, {len(todo)} to run", flush=True)
    start, k = time.time(), 0
    spent = sum((x["wall_s"] or FIT_TIMEOUT_S) / (5 if x["method"] == "spex" else 1) for x in old)      # core-seconds; one core per task
    while k < len(todo):
        wave = todo[k:k + admitted(spent, len(todo) - k)]
        if not wave:
            sys.exit(f"STOP: {spent / 3600:.1f} core-h used; one more task could exceed {CPU_LIMIT_H} h. {len(todo) - k} tasks not run")
        for res, task in zip(run_task.map(wave, kwargs=dict(expected=version), return_exceptions=True), wave):     # map first: zip then exhausts it
            if isinstance(res, modal.exception.FunctionTimeoutError):
                recs = [dict(x, wall_s=None) for x in r.failed(task, "timeout")]
            elif isinstance(res, BaseException):
                sys.exit(f"ABORT at {task}: {type(res).__name__}: {res}")
            else:
                recs = json.loads(res)
            spent += recs[0]["wall_s"] or FIT_TIMEOUT_S
            with open(out, "a") as fh:
                fh.writelines(json.dumps(dict(x, commit=commit, dirty=dirty)) + "\n" for x in recs)
            if (recs[0]["peak_mb"] or 0) > RSS_LIMIT_MB:
                sys.exit(f"ABORT at {task}: {recs[0]['peak_mb']} MB")
        k += len(wave)
        print(f"{(time.time() - start) / 60:5.1f} min  {k}/{len(todo)} tasks  {spent / 3600:.2f} core-h", flush=True)
