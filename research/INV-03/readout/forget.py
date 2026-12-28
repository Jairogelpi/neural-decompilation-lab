"""Ordinary ReLU recurrent networks trained on random laws, with one general penalty: the memory has to forget (largest row of |V||W|)."""
import sys, json, time
import numpy as np
import os; sys.path.insert(0, os.environ.get("INV03", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import sealed
def train(job):
    import torch
    torch.set_num_threads(1); D = torch.float64
    rule, seed, n, m, force, steps = job["rule"], job["seed"], job["n"], job["m"], job["force"], job["steps"]
    torch.manual_seed(int(np.random.SeedSequence(seed).generate_state(1)[0])); rng = np.random.default_rng(seed); t0 = time.time()
    q = lambda *s, z: torch.nn.Parameter(torch.randn(*s, dtype=D) * z)
    p = dict(W=q(m, n, z=(n + 1) ** -.5), X=q(m, z=(n + 1) ** -.5 if n < 9 else .3), b=q(m, z=.3), V=q(n, m, z=.5 * m ** -.5), o=q(n, z=.01), c=q(n, z=n ** -.5), d=q(1, z=.01), u=q(n, z=.05))
    o = torch.optim.Adam(p.values(), job["lr"]); plan = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
    for i in range(steps):
        x = rng.uniform(-1, 1, (256, 12)); x[::4] = np.sign(x[::4]); y = torch.tensor(sealed.follow(rule, x)); x = torch.tensor(x)
        h = p["u"].expand(256, n); e = 0.
        for t in range(12):
            h = torch.relu(h @ p["W"].T + x[:, t, None] * p["X"] + p["b"]) @ p["V"].T + p["o"]; e = e + ((h @ p["c"] + p["d"] - y[:, t]) ** 2).mean()
        rows = (p["V"].abs() @ p["W"].abs()).sum(1)
        loss = e / 12 + force * (torch.relu(rows - job["target"]) ** 2).sum() + job["decay"] * sum((p[k] ** 2).sum() for k in "WXV")
        o.zero_grad(); loss.backward(); o.step(); plan.step()
    w = {k: v.detach().numpy() for k, v in p.items()}
    x = np.random.default_rng(9).uniform(-1, 1, (10000, 40)); x[::4] = np.sign(x[::4]); h = np.tile(w["u"], (len(x), 1)); ys = []
    for t in range(40):
        h = np.maximum(h @ w["W"].T + x[:, t, None] * w["X"] + w["b"], 0) @ w["V"].T + w["o"]; ys.append(h @ w["c"] + w["d"][0])
    err = float(abs(np.array(ys).T - sealed.follow(rule, x)).max())
    return dict(kind="relu", rule=rule, text=sealed.text(rule), seed=seed, n=n, m=m, error=err, rows=float((abs(w["V"]) @ abs(w["W"])).sum(1).max()), seconds=round(time.time() - t0),
                net=[w["W"].tolist(), w["X"].tolist(), w["b"].tolist(), w["V"].tolist(), w["o"].tolist(), w["c"].tolist(), float(w["d"][0]), w["u"].tolist(), 0])
if __name__ == "__main__":
    from multiprocessing import Pool
    a = json.loads(sys.argv[1]); jobs = []
    for i in range(a["laws"]):
        rule = sealed.law(np.random.default_rng([a["seed"], i]), False)
        for n, m in a["sizes"]:
            jobs.append(dict(rule=rule, seed=[a["seed"], i, n], n=n, m=m, force=a.get("force", 1e-2), target=a.get("target", .3), decay=a.get("decay", 1e-4), steps=a["steps"], lr=a.get("lr", 1e-2)))
    out = []
    with Pool(a.get("cores", 10)) as pool:
        for r in pool.imap_unordered(train, jobs):
            out.append(r); print(r["seed"], r["n"], f"err {r['error']:.3f} rows {r['rows']:.2f} {r['seconds']}s | {r['text']}", flush=True); json.dump(out, open(a["out"], "w"))
