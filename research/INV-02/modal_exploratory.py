"""Exploratory work and controls on Modal: one job per container, one dedicated core, one thread.

  modal run research/INV-02/modal_exploratory.py --what tests | dev | k5 | step3 | f4 | leak | rounding | z3 | learning | coverage | certify | shares | h1 | access_dev | window_dev | h4_dev | h4 | access | h4_limits | h4_stitched | h4_trained | h4_curved | h4_decoy | h4_when | h4_when_eval | h4_cost | h4_swap | h4_why | h4_regions | storage_dev | storage | extract_dev | extract | extract_why | extract2_dev | extract_hand | extract2 | extract2_why | limits | limits_trained | limits_why | same_parts_dev | same_parts_why | shared_errors_dev | middle_step_dev | one_step_hand | one_step_why | several_steps_dev | several_steps | several_steps_why | trained_dev | trained_dev_b | prove_dev | geometry | shadow_look | shadow_close | shadow_dev | difference_dev | difference_why | restart_dev | hidden_train | hidden_dev | forget_look | futures_dev | hidden_exact | hidden_eval_train | hidden_eval | hidden_eval_why | whole_train | whole_dev | whole_why | whole_check | whole_speed | whole_exact | whole_eval_train | whole_eval | extremes_train | extremes_rehearsal | extremes | sharp_look | sharp_pilot | sharp_dev | sharp_held | sharp_free | refute | box_why | shapes_look | shapes_why | shapes | carve | carve_again | reach | reach_all | domain | map_why | checker_bars | checker_run | kept | hybrid_train | hybrid
"""
import importlib
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
TIMEOUT_S, CONTAINERS = 3600, 60    # certify is the largest: 40 jobs, 20 core-hours at the very most

image = modal.Image.debian_slim(python_version="3.14").pip_install("numpy==2.5.5", "scipy", "pytest", "z3-solver").env({"OPENBLAS_NUM_THREADS": "1"})
if modal.is_local():
    for d in ("INV-00", "INV-01.07", "INV-02", "INV-03"):
        for f in (HERE.parent / d).glob("*.py"):
            image = image.add_local_file(f, f"/ndl/research/{d}/{f.name}")
    for f in ("test_inv02.py", "test_inv0107.py", "test_storage.py", "test_inv03.py"):
        image = image.add_local_file(HERE.parent.parent / "tests" / f, f"/ndl/tests/{f}")
app = modal.App("inv-02-exploratory", image=image)


@app.function(cpu=(1.0, 1.0), memory=(1024, 4096), timeout=TIMEOUT_S, max_containers=CONTAINERS)
def solve(module, function, job):
    sys.path[:0] = ["/ndl/research/INV-02", "/ndl/research/INV-01.07", "/ndl/research/INV-00", "/ndl/research/INV-03"]
    return json.dumps(getattr(importlib.import_module(module), function)(job))


@app.function(cpu=(16.0, 16.0), memory=(6144, 16384), timeout=TIMEOUT_S, max_containers=CONTAINERS)
def solve_big(module, function, job):
    return solve.local(module, function, job)


@app.function(cpu=(4.0, 4.0), memory=(2048, 8192), timeout=TIMEOUT_S, max_containers=CONTAINERS)
def solve_4(module, function, job):
    return solve.local(module, function, job)


@app.function(cpu=(1.0, 1.0), timeout=TIMEOUT_S)
def tests():
    import subprocess
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "/ndl/tests/test_inv02.py", "/ndl/tests/test_inv0107.py", "/ndl/tests/test_storage.py", "/ndl/tests/test_inv03.py"], capture_output=True, text=True, cwd="/ndl").stdout


def write(path, rows):
    path.write_text(json.dumps(rows, indent=1), encoding="utf8", newline="\n")
    print("written", path.name)


@app.local_entrypoint()
def main(what: str):
    old = HERE.parent / "INV-01.07"
    sys.path[:0] = [str(HERE), str(old)]
    run = lambda jobs: [json.loads(r) for r in solve.starmap(jobs)]      # any failure stops here and nothing is written
    big = lambda jobs: [json.loads(r) for r in solve_big.starmap(jobs)]
    if what == "tests":
        print(tests.remote())
    elif what == "dev":
        import why_k5_hides as K
        out = run([("dev_max_error", "run", s) for s in range(5)] + [("why_k5_hides", "collide", j) for j in K.COLLIDE] + [("why_k5_hides", "natural", j) for j in K.NATURAL])
        n = 5 + len(K.COLLIDE)
        write(HERE / "results" / "dev_max_error.json", out[:5])
        write(old / "results" / "why_k5_hides.json", dict(collide=[r for rows in out[5:n] for r in rows], natural=out[n:]))
    elif what == "k5":
        import k5_detector as K
        write(old / "results" / "k5_detector.json", K.summary(run([("k5_detector", "run", c) for c in K.CASES])))
    elif what == "step3":
        import step3
        out = run([("step3", "same_function", 0)] + [("step3", "run", j) for j in step3.JOBS])
        write(HERE / "results" / "step3.json", dict(largest_difference_between_K1_K6=out[0], runs=out[1:]))
    elif what == "f4":
        import f4
        write(HERE / "results" / "f4_pilot.json", run([("f4", "run", j) for j in f4.JOBS]))
    elif what == "leak":
        import f4
        write(HERE / "results" / "f4_leak.json", run([("f4", "leak", j) for j in f4.LEAK]))
    elif what == "rounding":
        write(HERE / "results" / "rounding.json", run([("rounding", "run", s) for s in range(20)]))
    elif what == "z3":
        write(HERE / "results" / "verifier_z3_r2.json", run([("check_z3", "solve", i) for i in range(40)]))
    elif what == "learning":
        import f4_learning
        write(HERE / "results" / "f4_learning.json", run([("f4_learning", "run", j) for j in f4_learning.JOBS]))
    elif what == "coverage":
        import f4_learning
        write(HERE / "results" / "f4_coverage.json", run([("f4_learning", "run", j) for j in f4_learning.JOBS2]))
    elif what == "certify":
        import f4_learning
        write(HERE / "results" / "f4_certify.json", run([("f4_learning", "certify", j) for j in f4_learning.JOBS3]))
    elif what == "shares":
        import shares
        write(old / "results" / "shares.json", run([("shares", "run", j) for j in shares.JOBS]))
    elif what == "h1":
        import shares_h1
        write(old / "results" / "shares_h1.json", run([("shares_h1", "run", j) for j in shares_h1.JOBS]))
    elif what == "access_dev":
        write(HERE / "results" / "access_dev.json", run([("access", "run", (k, s, 60.0)) for k in (2, 4, 6, 8) for s in (1000, 1001, 1002, 1003, 1020, 1021, 1022, 1023)]))
    elif what == "window_dev":
        write(HERE / "results" / "window_dev.json", run([("access", "run_window", (a, k, s, 60.0)) for a in ("built", "trained") for k in (2, 4, 6, 8) for s in (1000, 1001, 1002, 1003, 1020, 1021, 1022, 1023)]))
    elif what == "h4_limits":
        import order_limits
        write(old / "results" / "h4_limits.json", run([("order_limits", "run", j) for j in order_limits.JOBS]))
    elif what == "h4_stitched":
        import order_limits
        write(old / "results" / "h4_stitched.json", run([("order_limits", "run_stitched", j) for j in order_limits.STITCHED]))
    elif what == "h4_trained":
        import order_limits
        rows = run([("order_limits", "run_stitched", j) for j in order_limits.EVALUATION])
        write(old / "results" / "h4_trained.json", rows)
        print(order_limits.reading(rows))
    elif what == "h4_curved":
        import order_curved
        write(old / "results" / "h4_curved.json", run([("order_curved", "run", j) for j in order_curved.JOBS]))
    elif what == "h4_decoy":
        import order_curved
        write(old / "results" / "h4_decoy.json", run([("order_curved", "run_decoy", j) for j in order_curved.DECOYS]))
    elif what in ("h4_when", "h4_when_eval"):
        import order_when
        rows = run([("order_when", "run", j) for j in (order_when.JOBS if what == "h4_when" else order_when.EVALUATION)])
        write(old / "results" / f"{what}.json", rows)
        print(order_when.reading(rows))
    elif what in ("h4_cost", "h4_swap"):
        import order_cost
        rows = run([("order_cost", "run", j) for j in (order_cost.JOBS if what == "h4_cost" else order_cost.EVALUATION)])
        write(old / "results" / f"{what}.json", rows)
        print(order_cost.reading(rows))
    elif what == "h4_why":
        import order_why
        write(old / "results" / "h4_why.json", run([("order_why", "run", j) for j in order_why.jobs()]))
    elif what == "h4_regions":
        import order_regions
        write(old / "results" / "h4_regions.json", run([("order_regions", "run", j) for j in order_regions.jobs()]))
    elif what in ("storage_dev", "storage"):
        sys.path.append(str(HERE.parent / "INV-00"))
        import storage
        rows = run([("storage", "run", j) for j in (storage.JOBS if what == "storage" else storage.DEV)])
        write(HERE.parent / "INV-00" / "results" / f"{what}.json", rows)
        print(storage.reading(rows))
    elif what in ("extract_dev", "extract", "extract2_dev", "extract2"):
        import extract
        rows = run([("extract", "run", j) for j in dict(extract_dev=extract.jobs, extract2_dev=extract.jobs2, extract=lambda: extract.EVALUATION, extract2=lambda: extract.EVALUATION2)[what]()])
        write(old / "results" / f"{what}.json", rows)
        if what == "extract":
            print(extract.reading(rows))
        if what == "extract2":
            print(extract.reading2(rows))
    elif what == "extract2_why":
        import extract_why
        write(old / "results" / "extract2_why.json", run([("extract_why", "second", j) for j in extract_why.JOBS2]))
    elif what == "limits":
        import limits_of_use
        rows = run([("limits_of_use", "run", j) for j in limits_of_use.JOBS])
        write(old / "results" / "limits_of_use.json", rows)
        print(limits_of_use.reading(rows))
    elif what == "limits_trained":
        import limits_of_use
        rows = run([("limits_of_use", "trained", j) for j in limits_of_use.TRAINED])
        write(old / "results" / "limits_trained.json", rows)
        print(limits_of_use.verdict(rows))
        for r in rows:
            print(r["case"], r["seed"], round(r["own"], 5), r["why"], r["middle"], r["agrees"], r["error"])
    elif what == "limits_why":
        write(old / "results" / "limits_why.json", run([("limits_of_use", "why_unused", i) for i in range(8000, 8010)]))
    elif what == "same_parts_dev":
        import same_parts
        rows = run([("same_parts", "run", j) for j in same_parts.DEV])
        write(old / "results" / "same_parts_dev.json", rows)
        same_parts.table(rows)
    elif what == "same_parts_why":
        import same_parts
        import same_parts_why
        rows = run([("same_parts_why", "run", j) for j in same_parts.DEV])
        write(old / "results" / "same_parts_why.json", rows)
        same_parts_why.table(rows)
    elif what == "shared_errors_dev":
        import shared_errors
        rows = run([("shared_errors", "run", j) for j in shared_errors.DEV])
        write(old / "results" / "shared_errors_dev.json", rows)
        shared_errors.table(rows)
    elif what == "middle_step_dev":
        import middle_step
        rows = run([("middle_step", "run", j) for j in middle_step.DEV])
        write(HERE / "results" / "middle_step_dev.json", rows)
        middle_step.table(rows)
    elif what in ("one_step_hand", "one_step_why", "several_steps_dev", "several_steps", "several_steps_why"):
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        module = importlib.import_module("several_steps" if what.startswith("several") else what.removesuffix("_hand"))
        jobs = module.JOBS if what.startswith("one") else {"several_steps_dev": module.DEV, "several_steps": module.NEW, "several_steps_why": module.WHY}[what]
        rows = run([(module.__name__, "without_alone" if what == "several_steps_why" else "run", j) for j in jobs])
        (new / "results").mkdir(exist_ok=True)
        write(new / "results" / f"{what}.json", rows)
        module.table(rows)
    elif what in ("trained_dev", "trained_dev_b"):
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        import trained
        rows = run([("trained", "train", j) for j in (trained.DEV if what == "trained_dev" else trained.DEV_B)])
        write(new / "results" / f"{what}.json", rows)
        trained.table(rows)
    elif what == "hidden_exact":
        sys.path.insert(0, str(HERE.parent / "INV-03"))
        import hidden_eval
        rows = run([("hidden_eval", "exact", t) for t in [*hidden_eval.INSIDE, *hidden_eval.OUTSIDE]])
        write(HERE.parent / "INV-03" / "results" / "hidden_exact.json", rows)
        for r in rows:
            print(f"{r['task']:15s} right {r['right']} found {r['found']} | alone " + " ".join(f"{q['far']:.3f}" for q in r["tried"]) + f" | {r['tried'][-1]['words']}")
    elif what == "hidden_eval_why":
        new = HERE.parent / "INV-03" / "results"
        rows = run([("hidden_eval", "why", r) for r in json.loads((new / "hidden_eval_train.json").read_text(encoding="utf8"))])
        write(new / "hidden_eval_why.json", rows)
        for r in rows:
            print(f"{r['task']:15s} {r['seed']} largest distance to the true law in 10, 50, 1000 steps | inputs of the method " + " ".join(f"{q:.3f}" for q in r["method"]) + " | of training " + " ".join(f"{q:.3f}" for q in r["training"]))
    elif what == "whole_why":
        new = HERE.parent / "INV-03" / "results"
        rows = json.loads((new / "whole_train.json").read_text(encoding="utf8"))
        write(new / "whole_why.json", run([("whole", "why", (r, degree, k)) for r in rows for degree in (2, 3) for k in (1, 2, 3)]))
    elif what in ("whole_speed", "whole_exact", "whole_eval"):
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        import whole_eval
        if what == "whole_speed":                                     # a rehearsal of all the steps with the two networks of development, under the name of a new law
            nets = json.loads((new / "results" / "whole_train.json").read_text(encoding="utf8"))
            whole_eval.evaluate(run, big, lambda name, rows: write(new / "results" / f"rehearsal_{name}.json", rows), [r | dict(task="variance 0.6") for r in nets])
        elif what == "whole_exact":
            rows = run([("whole_eval", "exact", t) for t in [*whole_eval.INSIDE, *whole_eval.OUTSIDE]])
            write(new / "results" / "whole_exact.json", rows)
            for r in rows:
                print(f"{r['task']:15s} right {r['right']} found {r['found']} cells {r['cells']} | alone " + " ".join(f"{q['far']:.3f}" for q in r["tried"]) + f" | {r['tried'][-1]['words']}")
        else:
            whole_eval.evaluate(run, big, lambda name, rows: write(new / "results" / f"{name}.json", rows))
    elif what in ("extremes_rehearsal", "extremes"):
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        import extremes
        import whole_eval
        if what == "extremes":
            nets = [r for r in json.loads((new / "results" / "extremes_train.json").read_text(encoding="utf8")) if r["good"]]
            whole_eval.evaluate(run, big, lambda name, rows: write(new / "results" / f"{name.replace('whole_eval', 'extremes')}.json", rows), nets, ("random coefficient",), extremes.count, extremes.ATTEMPTS)
        else:                                                         # the two networks of development as if they were a pair; nothing is written
            nets = json.loads((new / "results" / "whole_train.json").read_text(encoding="utf8"))
            whole_eval.evaluate(run, big, lambda name, rows: json.dumps(rows), [r | dict(task="variance 0.6", seed=s) for r, s in zip(nets, (200, 1200))], ("random coefficient",), extremes.count, extremes.ATTEMPTS)
    elif what == "sharp_look":
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        import sharp
        write(new / "results" / "sharp_look.json", run([("sharp", "look", j) for j in sharp.starts(sharp.nets())]))
    elif what in ("sharp_dev", "sharp_held"):
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        import sharp
        rows = sharp.saved(what)
        for r in solve_4.starmap([("sharp", "on_4_cores", j) for j in sharp.jobs(what)], order_outputs=False):
            rows.append(json.loads(r))                                # saved one by one: run it again and it goes on from there
            write(new / "results" / f"{what}.json", rows)
        print("left:", len(sharp.jobs(what)))
    elif what in ("sharp_dev_audit", "sharp_held_audit"):
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        import sharp
        part = what.removesuffix("_audit")
        proved, rows = sharp.finished(part), sharp.saved(part)
        path = new / "results" / f"{what}.json"
        out = json.loads(path.read_text(encoding="utf8")) if path.exists() else dict(audits=[], direct=[])
        for name, where, f in (("audits", solve, "audit"), ("direct", solve_4, "direct")):
            done = {(r["task"], r["seed"]) for r in out[name]}
            for r in where.starmap([("sharp", f, j) for j in proved if (j[0]["task"], j[0]["seed"]) not in done], order_outputs=False):
                out[name].append(json.loads(r))                       # saved one by one, as above
                write(path, out)
        write(path, out | dict(summary=sharp.summary(rows, out["audits"], out["direct"], len(rows) + len(sharp.jobs(part)))))
    elif what in ("carve", "carve_again"):                                             # one network at a time, with all the cores: only on the machine of vm.sh
        sys.path.insert(0, str(HERE.parent / "INV-03"))
        import carve
        carve.main() if what == "carve" else carve.again()
    elif what in ("reach", "reach_all"):                                               # as carve
        sys.path.insert(0, str(HERE.parent / "INV-03"))
        import reach
        reach.main() if what == "reach" else reach.main(what, reach.undecided)
    elif what == "domain":
        sys.path.insert(0, str(HERE.parent / "INV-03"))
        import domain
        domain.main()
    elif what == "shapes_why":
        sys.path.insert(0, str(HERE.parent / "INV-03"))
        import shapes
        write(HERE.parent / "INV-03" / "results" / "shapes_why.json", run([("shapes", "why", (n, side, only)) for only in (False, True) for side in (1, 2, 4) for n in shapes.nets() if n[1]["seed"] != 200]))
    elif what in ("shapes_look", "shapes"):                       # first the shapes, in minutes; then the verifier, that goes on from what is saved
        sys.path.insert(0, str(HERE.parent / "INV-03"))
        import shapes
        path, all_ = HERE.parent / "INV-03" / "results" / "shapes.json", shapes.nets()
        out = json.loads(path.read_text(encoding="utf8")) if path.exists() else dict(shapes=[], proofs=[], audits=[])
        key = lambda r: (r["seed"], r["way"], r["wrong"])

        def add(name, where, f, jobs):
            for r in where.starmap([("shapes", f, j) for j in jobs], order_outputs=False):
                out[name].append(json.loads(r))
                write(path, out)
        if what == "shapes_look":
            add("shapes", solve, "propose", [(n, w, wrong) for wrong in (False, True) for w in shapes.WAYS for n in all_])
        else:
            of, done = {n[1]["seed"]: n[1] for n in all_}, {key(r) for r in out["proofs"]}
            add("proofs", solve_4, "prove", [(of[r["seed"]], r) for r in sorted(out["shapes"] + shapes.boxes(), key=lambda r: not r["wrong"]) if r["closed"] and key(r) not in done])
            done = {(r["seed"], r["way"]) for r in out.setdefault("direct", [])}
            add("direct", solve_4, "direct", [(of[r["seed"]], r) for r in out["proofs"] if r["proved"] and (r["seed"], r["way"]) not in done])
            done = {key(r) for r in out["audits"]}
            add("audits", solve, "audit", [(of[r["seed"]], r) for r in out["proofs"] if r["proved"] and key(r) not in done])
    elif what == "box_why":
        sys.path.insert(0, str(HERE.parent / "INV-03"))
        import box_why
        path, out = HERE.parent / "INV-03" / "results" / "box_why.json", dict(boxes=[], proofs=[], audits=[])

        def add(name, where, f, jobs):
            for r in where.starmap([("box_why", f, j) for j in jobs], order_outputs=False):
                out[name].append(json.loads(r))
                write(path, out)
        add("boxes", solve, "box", box_why.jobs())
        of = {j[1]["seed"]: j[1] for j in box_why.nets()}
        ready = sorted((r for r in out["boxes"] if r["why"] == "box found" and r["way"] != "only visited"), key=lambda r: (r["k"], r["at_points"]))
        add("proofs", solve_4, "verify", [(of[r["seed"]], r, wrong) for wrong in (True, False) for r in ready])
        done = {(r["seed"], r["way"]) for r in out["proofs"] if r["proved"] and not r["wrong"]}
        add("audits", solve, "audit", [(of[r["seed"]], r) for r in ready if (r["seed"], r["way"]) in done])
    elif what == "refute":
        sys.path.insert(0, str(HERE.parent / "INV-03"))
        import extreme_runs
        write(HERE.parent / "INV-03" / "results" / "refute.json", run([("extreme_runs", "look", j) for j in extreme_runs.all_jobs()]))
    elif what == "sharp_free":
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        import sharp
        out = dict(rows=[], audits=[], direct=[], bad_start=[])
        path, far = new / "results" / "sharp_free.json", sharp.far_starts()

        def add(name, where, f, jobs):
            for r in where.starmap([("sharp", f, j) for j in jobs], order_outputs=False):
                out[name].append(json.loads(r))
                write(path, out)
        add("rows", solve_4, "on_4_cores", [(*s, w) for w in ("free", "free wrong") for s in far])
        of = {(s[0]["task"], s[0]["seed"]): s[0] for s in far}
        proved = [(of[r["task"], r["seed"]], r) for r in out["rows"] if r["proved"] and r["way"] == "free"]
        add("audits", solve, "audit", proved)
        add("direct", solve_4, "direct", proved)
        add("bad_start", solve_4, "bad_start", proved)
    elif what == "map_why":
        sys.path.insert(0, str(HERE.parent / "INV-03"))
        import map_why
        write(HERE.parent / "INV-03" / "results" / "map_why.json", run([("map_why", "run", j) for j in map_why.jobs()]))
    elif what == "sharp_pilot":
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        import sharp
        nets = sharp.nets()[::8]
        rows = big([("sharp", "prove", (*s, "both")) for s in sharp.starts(nets)])
        write(new / "results" / f"{what}.json", rows)
        of = {(r["task"], r["seed"]): r for r in nets}
        audits = run([("sharp", "audit", (of[r["task"], r["seed"]], r)) for r in rows if r["proved"] and r["way"] == "both"])
        write(new / "results" / f"{what}_audit.json", dict(audits=audits, summary=sharp.summary(rows, audits)))
    elif what in ("checker_bars", "checker_run"):
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        import checker_runs
        if what == "checker_bars":
            rows = run([("checker_runs", "bars", j) for j in checker_runs.bar_jobs()])
            print("outside their bars:", sum(r["outside"] for r in rows), "of", sum(r["tried"] for r in rows))
        else:
            rows = []
            for r in solve_4.starmap([("checker_runs", "run", j) for j in checker_runs.jobs()], order_outputs=False):
                rows.append(json.loads(r))
                write(new / "results" / f"{what}.json", rows)         # each one as it ends: the spend limit already cost us a run
            checker_runs.table(rows)
        write(new / "results" / f"{what}.json", rows)
    elif what == "whole_check":
        new = HERE.parent / "INV-03" / "results"
        nets = {r["seed"]: r for r in json.loads((new / "whole_train.json").read_text(encoding="utf8"))}
        proved = [r for r in json.loads((new / "whole_dev.json").read_text(encoding="utf8")) if r["proved"]]
        rows = run([("whole", "audit", (nets[r["seed"]], r)) for r in proved] + [("whole", "direct", (r, w, k)) for r in nets.values() for w in ("wrong coefficient", "missing term") for k in (1, 2)])
        write(new / "whole_check.json", rows)
        print("wrong programs accepted:", sum(r["proved"] for r in rows if "proved" in r))
    elif what in ("hidden_train", "hidden_eval_train", "whole_train", "whole_eval_train", "extremes_train", "hybrid_train", "sturdy_train", "fresh_train"):
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        module = importlib.import_module(what.removesuffix("_train"))
        rows = run([(module.__name__, "train", j) for j in module.TRAIN])
        write(new / "results" / f"{what}.json", rows)
        for r in rows:
            print(f"{r['task']:9s} seed {r['seed']} | largest error {r['error']:.4f} good {r['good']} | " + " ".join(f"{e:.3f}" for e in r["curve"]) + f" | {r['seconds']:.0f} s")
    elif what == "prove_dev":
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        import prove
        rows = run([("prove", "run", j) for j in prove.dev()])
        write(new / "results" / "prove_dev.json", rows)
        prove.table(rows)
    elif what in ("geometry", "shadow_look", "shadow_close", "shadow_dev", "difference_dev", "difference_why", "restart_dev", "hidden_dev", "forget_look", "futures_dev", "hidden_eval", "whole_dev", "kept", "hybrid", "hybrid_why", "modes", "modes_attack", "sturdy", "fresh"):
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        module = importlib.import_module(what.removesuffix("_dev"))
        rows = run([(module.__name__, "run", j) for j in module.jobs()])
        write(new / "results" / f"{what}.json", rows)
        module.table(rows)
    elif what in ("fresh_small", "fresh_wrong", "fresh_a", "fresh_b", "fresh_table"):
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        import fresh
        if what == "fresh_table":
            return fresh.final()
        rows = []
        write(new / "results" / f"{what}.json", rows)
        for r in solve_4.starmap([("fresh", "prove", j) for j in fresh.proof_jobs(what)], order_outputs=False):
            rows.append(json.loads(r))
            write(new / "results" / f"{what}.json", rows)
        fresh.proof_table(rows)
    elif what in ("sturdy_proof", "sturdy_again"):
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        import sturdy
        rows = []
        for r in solve_4.starmap([("sturdy", "prove", j) for j in (sturdy.proof_jobs() if what == "sturdy_proof" else sturdy.again())], order_outputs=False):
            rows.append(json.loads(r))                                # saved one by one: a job that does not end must not lose the others
            write(new / "results" / f"{what}.json", rows)
        sturdy.proof_table(rows)
    elif what == "cells":
        new = HERE.parent / "INV-03"
        sys.path.insert(0, str(new))
        import cells
        rows = [json.loads(r) for r in solve_4.starmap([("cells", "run", j) for j in cells.jobs()])]
        write(new / "results" / "cells.json", rows)
        cells.table(rows)
    elif what == "extract_hand":
        write(old / "results" / "extract_hand.json", run([("extract_why", "by_hand", i) for i in range(1000, 1012)]))
    elif what == "extract_why":
        import extract_why
        write(old / "results" / "extract_why.json", run([("extract_why", "run", j) for j in extract_why.JOBS]))
    elif what == "access":
        write(HERE / "results" / "access.json", run([("access", "run_window", ("trained", k, s, 60.0)) for k in (6, 8) for s in range(2000, 2030)]))
    elif what in ("h4_dev", "h4"):
        import order
        write(old / "results" / f"{what}.json", run([("order", "run", j) for j in (order.JOBS if what == "h4" else [(a, 1000 + i) for a in order.ARMS for i in range(6)])]))
    else:
        sys.exit("--what tests, dev, k5, step3, f4, leak, rounding, z3, learning, coverage, certify, shares, h1, access_dev, window_dev, h4_dev, h4, access, h4_limits, h4_stitched, h4_trained, h4_curved, h4_decoy, h4_when, h4_when_eval, h4_cost, h4_swap, h4_why, h4_regions, storage_dev, storage, extract_dev, extract, extract_why, extract2_dev, extract_hand, extract2, extract2_why, limits, limits_trained, limits_why, same_parts_dev, same_parts_why, shared_errors_dev, middle_step_dev, one_step_hand, one_step_why, several_steps_dev, several_steps, several_steps_why, trained_dev, trained_dev_b, prove_dev, geometry, shadow_look, shadow_close, shadow_dev, difference_dev, difference_why, restart_dev, hidden_train, hidden_dev, forget_look, futures_dev, hidden_exact, hidden_eval_train, hidden_eval, hidden_eval_why, whole_train, whole_dev, whole_why, whole_check, whole_speed, whole_exact, whole_eval_train, whole_eval, extremes_train, extremes_rehearsal, extremes, sharp_look, sharp_pilot, sharp_dev, sharp_held, sharp_free, refute, box_why, shapes_look, shapes_why, shapes, carve, carve_again, reach, reach_all, domain, map_why, checker_bars, checker_run, kept, hybrid_train, hybrid, hybrid_why, modes, modes_attack, cells, sturdy_train, sturdy, sturdy_proof, sturdy_again, fresh_train, fresh, fresh_small, fresh_wrong, fresh_a, fresh_b or fresh_table")
