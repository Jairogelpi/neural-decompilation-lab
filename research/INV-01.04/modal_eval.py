"""Runs INV-01.04 tasks on Modal with the frozen commit; only the scheduling differs from run_benchmark.py.

  modal run research/INV-01.04/modal_eval.py                    # check: budget tasks (seeds 95-99) vs results/budget
  modal run research/INV-01.04/modal_eval.py --approved         # evaluation seeds → results/eval (resumes)

Each container runs run_benchmark._run, one process and one BLAS thread, in a clean clone of COMMIT.
"""
import json
import math
import sys
import time
from pathlib import Path

import modal

COMMIT, VERSION = "000a9e88fe5b86e05ae76c4164a8e0eb80e8628b", "118ce6670629"
REPO = "https://github.com/Jairogelpi/neural-decompilation-lab.git"
CONTAINERS, UNIT_S = 100, 45                      # UNIT_S: laptop CPU seconds of tasks sent per call

image = (modal.Image.debian_slim(python_version="3.14").apt_install("git")
         .run_commands(f"git clone -q {REPO} /ndl && cd /ndl && git checkout -q {COMMIT}",
                       "pip install -q -r /ndl/requirements.txt"))
app = modal.App("inv-01-04", image=image)


@app.function(cpu=1.0, memory=2048, timeout=3600, max_containers=CONTAINERS, retries=3)
def run_unit(keys):
    sys.path.insert(0, "/ndl/research/INV-01.04")
    import run_benchmark as rb
    if rb.ENV is None:
        rb._init_worker()
    tuning = json.loads((rb.RESULTS / "tuning.json").read_text())
    version = rb.version_hash(tuning)
    assert version == VERSION and rb.ENV["commit"] == COMMIT and rb.ENV["dirty"] is False, (version, rb.ENV)
    blocks, out = rb.eval_blocks(), []
    for block, ci, seed in keys:
        fn, _, cfgs = blocks[block]
        rec = rb._run((block, ci, cfgs[ci], seed, tuning, fn.__name__, version))
        out.append(json.dumps(rec))
    return out


def differences(a, b, path=""):
    """(path, |a − b|) for every number that differs; inf when the structure or a discrete value differs."""
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return [d for k in a for d in differences(a[k], b[k], f"{path}/{k}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for x, y in zip(a, b) for d in differences(x, y, path)]
    if a == b:
        return []
    return [(path, abs(a - b) if isinstance(a, float) and isinstance(b, float) else math.inf)]


def deterministic(rec):
    drop = {"times", "lasso_times", "lasso_single_times", "task_time", "peak_rss_mb", "env", "version"}
    return {k: v for k, v in rec.items() if k not in drop}


def units(keys, cost):
    """Longest tasks first, short ones grouped up to UNIT_S."""
    unit, load = [], 0.0
    for k in sorted(keys, key=lambda k: -cost[k[:2]]):
        if unit and load + cost[k[:2]] > UNIT_S:
            yield unit
            unit, load = [], 0.0
        unit.append(k); load += cost[k[:2]]
    if unit:
        yield unit


@app.local_entrypoint()
def main(approved: bool = False):
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import run_benchmark as rb
    tuning = json.loads((rb.RESULTS / "tuning.json").read_text())
    assert rb.version_hash(tuning) == VERSION, "local code is not the frozen version"
    budget = {(r["block"], r["config"], r["seed"]): r for b in rb.eval_blocks() for r in rb.load(rb.RESULTS / "budget", b)}
    cost = {}
    for (b, c, _), r in budget.items():
        cost[(b, c)] = max(cost.get((b, c), 0), r["task_time"]["cpu_s"])
    out = rb.RESULTS / "eval" if approved else rb.RESULTS / "modal_check"
    out.mkdir(exist_ok=True)
    keys = [(t[0], t[1], t[3]) for t in rb.make_tasks(rb.eval_blocks(), rb.eval_seeds, tuning)] if approved else list(budget)
    done = {(r["block"], r["config"], r["seed"]) for b in rb.eval_blocks() for r in rb.load(out, b)}
    todo = [k for k in keys if k not in done]
    start, n, cpu, wall = time.time(), len(done), 0.0, 0.0
    print(f"{len(done)} done, {len(todo)} to run", flush=True)
    for recs in run_unit.map(units(todo, cost), order_outputs=False):
        for line in recs:
            r = json.loads(line)
            with open(out / f"{r['block']}.jsonl", "a") as fh:
                fh.write(line + "\n")
            if r["peak_rss_mb"] > rb.RSS_CAP_MB or r["blas_threads"] != 1:          # stop conditions of A4.8
                sys.exit(f"ABORT: {r['block']} {r['config']}: {r['peak_rss_mb']:.0f} MB, {r['blas_threads']} BLAS threads")
            n += 1; cpu += r["task_time"]["cpu_s"]; wall += r["task_time"]["wall_s"]
        print(f"{(time.time() - start) / 60:5.1f} min  {n}/{len(keys)} records  {cpu / 3600:.2f} CPU-h", flush=True)
    print(f"finished: {n}/{len(keys)}; task wall {wall / 3600:.2f} h, CPU {cpu / 3600:.2f} h")
    if not approved:
        report(rb, out, budget)


def report(rb, out, budget):
    worst, lap, here = {}, 0.0, 0.0
    recs = [r for b in rb.eval_blocks() for r in rb.load(out, b)]
    for r in recs:
        ref = budget[(r["block"], r["config"], r["seed"])]
        lap += ref["task_time"]["cpu_s"]; here += r["task_time"]["cpu_s"]
        for path, d in differences(deterministic(ref), deterministic(r)):
            key = r["block"] + path
            worst[key] = max(worst.get(key, 0), d)
    print(f"{len(recs)}/{len(budget)} budget tasks; CPU here / laptop = {here / lap:.2f}; env {recs[0]['env']}")
    print("largest differences (inf = discrete value or structure):")
    for k, d in sorted(worst.items(), key=lambda kv: -kv[1]):
        print(f"  {k}: {d:.3g}")
