"""INV-03: why does the check of one_step.py fail with 16 units in the two tasks that fade? The network is opened here: this is a diagnosis and not a method.
Usage: modal run research/INV-02/modal_exploratory.py --what one_step_why"""
import numpy as np

import one_step as O

JOBS = [(t, n, seed) for t in O.TASKS[:2] for n in (4, 8, 16) for seed in range(3)]


def run(job):
    task, n, seed = job
    rng = np.random.default_rng([O.TASKS.index(task), n, 0, 803] if seed == 0 else [O.TASKS.index(task), n, seed, 804])                      # seed 0 is the network of step 0
    net, start, read, true = O.network(task, n, 0, rng, coordinates=True)
    p, m = O.programs(task)["true"], len(O.INPUTS[task][0][0])
    H, s = O.play(net, start, p, task, rng)
    w = np.linalg.lstsq(np.column_stack([H, np.ones(len(H))]), s, rcond=None)[0][:n]
    row = dict(task=task, units=n, seed=seed, reading_off=float(np.linalg.norm(w - read) / np.linalg.norm(read)), spread=[float(q) for q in np.linalg.svd(H - H.mean(0), compute_uv=False)[[0, -1]]])
    own, fit = O.frames, O.np.linalg.lstsq

    # what one step, and several, do to a box in the coordinates chosen without looking
    grow = {}
    for name, M in own(H, w, net, task, rng):
        Z = H @ M
        mid, r, inv = (Z.max(0) + Z.min(0)) / 2, np.maximum(np.ptp(Z, 0) / 2, 1e-3) * 1.25, np.linalg.inv(M)
        t = np.sign(rng.uniform(-1, 1, (4000, n)))
        h, far = (mid + t * r) @ inv, []
        for _ in range(16):
            h = O.out(net, np.hstack([h, O.draw(task, len(h), rng)]))
            far.append(float((abs(h @ M - mid) / r).max()))
        grow[name] = [far[k - 1] for k in (1, 2, 4, 8, 16)]
    row["box_after_1_2_4_8_16_steps"] = grow
    # the same check with the true reading, and with the true reading and coordinates
    result = O.check(net, start, p, task, np.random.default_rng(1))
    row["as_before"] = [result["relation_near_the_data"]["status"], result["box"], result["every_length"]]
    exact = lambda a, b, rcond=None: (np.concatenate([read, [0.]]),) if b is not None and np.ndim(b) == 1 else fit(a, b, rcond=rcond)
    O.np.linalg.lstsq = exact
    try:
        result = O.check(net, start, p, task, np.random.default_rng(1))
        row["true_reading"] = [result["relation_near_the_data"]["status"], result["box"], result["every_length"]]
        O.frames = lambda *a: iter([("true", true)])
        result = O.check(net, start, p, task, np.random.default_rng(1))
        row["true_reading_and_coordinates"] = [result["relation_near_the_data"]["status"], result["box"], result["every_length"]]
    finally:
        O.frames, O.np.linalg.lstsq = own, fit
    return row


def table(rows):
    for r in rows:
        print(f"{r['task']:8s} {r['units']:2d} seed {r['seed']} | reading off {r['reading_off']:.2e} | spread {r['spread'][0]:.1f} to {r['spread'][1]:.1e} | as before {r['as_before']} | true reading {r['true_reading']} | and coordinates {r['true_reading_and_coordinates']}")
        for k, v in r["box_after_1_2_4_8_16_steps"].items():
            print(f"      box in {k:5s} after 1, 2, 4, 8, 16 steps: {[round(q, 2) for q in v]}")
