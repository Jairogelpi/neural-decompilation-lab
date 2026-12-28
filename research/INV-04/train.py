"""python train.py '{"tasks": ["law:SEED:I", "series:NAME"], "kinds": ["glass", "gru", "relu"], "seeds": 3, "steps": 3000, "cores": 16, "out": "x.json"}'   (INV03: folder with sealed.py)"""
import json, os, sys, time; sys.path.insert(0, os.environ["INV03"])
import numpy as np, torch, glass, sealed
from multiprocessing import Pool
LONG = 32
def series(name):
    if name != "co2": return sealed.series(name)
    import statsmodels.api as sm; y = sm.datasets.co2.load_pandas().data["co2"].values; y = y[np.isfinite(y)]; return (y - y.min()) / (y.max() - y.min()) * 2 - 1
def one(job):
    task, kind, seed, steps, opt = job; torch.set_num_threads(1); torch.manual_seed(seed); g = np.random.default_rng([seed, 5]); t0 = time.time(); what = task.split(":")
    if what[0] == "law":
        rule = sealed.law(np.random.default_rng([int(what[1]), int(what[2])]), False)
        def sample(n, part): x = g.uniform(-1, 1, (n, LONG)); x[: n // 3] = np.sign(x[: n // 3]); y = sealed.follow(rule, x); return x, np.asarray(y)
    else:
        y = series(what[1]); n = len(y); cut = dict(train=(0, int(.65 * n)), valid=(int(.65 * n), int(.8 * n)), test=(int(.8 * n), n))
        def sample(k, part):
            lo, hi = cut["train"]; i = g.integers(lo, hi - LONG - 1, k)[:, None] + np.arange(LONG + 1); q = y[i]; return np.clip(q[:, :-1] + .05 * g.normal(size=(k, LONG)), -1, 1), q[:, 1:]
        def error(net, part): lo, hi = cut[part]; e = net(torch.tensor(y[None, :-1], dtype=torch.float32))[0].detach().numpy() - y[1:]; return float(np.sqrt((e[max(lo, 1) - 1:hi - 1] ** 2).mean()))
    net = {"glass": lambda: glass.Glass(opt.get("layers", 3), opt.get("width", 24)), "gru": lambda: glass.Gru(opt.get("gru", 24)), "relu": lambda: glass.Relu(16, 48)}[kind]()
    o = torch.optim.Adam(net.parameters(), lr=opt.get("lr", 5e-3)); best = (1e9, None); marks = {int(steps * f): k for f, k in ((.15, 8), (.2, 4), (.25, 2), (.3, 1))}; T = opt.get("terms", 40); U = opt.get("units", 8); few = {int(steps * f): int(U * k) for f, k in ((.35, 3), (.4, 2), (.45, 1.5), (.5, 1))}; cuts = {int(steps * f): int(T * k) for f, k in ((.55, 1.8), (.6, 1.4), (.65, 1.2), (.7, 1))}
    for i in range(steps):
        if kind == "glass" and i in marks: net.prune(marks[i])
        if kind == "glass" and i in cuts: net.trim(cuts[i])
        if kind == "glass" and i in few: net.drop(few[i])
        for q in o.param_groups: q["lr"] = opt.get("lr", 5e-3) * (.5 * (1 + np.cos(np.pi * i / steps)) + .01)
        x, w = (torch.tensor(v, dtype=torch.float32) for v in sample(128, "train")); l = ((net(x) - w)[:, 2:] ** 2).mean()
        if kind == "glass": l = l + opt.get("proof", 1e-4) * torch.log1p(net.price())
        o.zero_grad(); l.backward(); kind == "glass" and net.warm(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step()
        if what[0] != "law" and i % 100 == 99 and i >= .72 * steps:
            v = error(net, "valid")
            if v < best[0]: best = (v, {k: q.clone() for k, q in net.state_dict().items()})
    if best[1]: net.load_state_dict(best[1])
    if what[0] == "law": x, w = sample(4000, "test"); e = net(torch.tensor(x, dtype=torch.float32)).detach().numpy() - w; res = dict(valid=float(np.sqrt((e[:2000] ** 2).mean())), test=float(np.sqrt((e[2000:] ** 2).mean())), scale=float(w.std()), text=sealed.text(rule))
    else: lo, hi = cut["test"]; res = dict(valid=best[0], test=error(net, "test"), scale=float(y[lo:hi].std()), same=float(np.sqrt(((y[lo:hi] - y[lo - 1:hi - 1]) ** 2).mean())))
    if kind == "glass": res["net"] = glass.export(net)
    return dict(task=task, kind=kind, seed=seed, numbers=sum(p.numel() for p in net.parameters()), seconds=time.time() - t0, **res)
if __name__ == "__main__":
    a = json.loads(sys.argv[1]); rows = []
    with Pool(a["cores"]) as P:
        for r in P.imap_unordered(one, [(t, k, s, a["steps"], a) for t in a["tasks"] for k in a["kinds"] for s in range(a.get("first", 0), a.get("first", 0) + a["seeds"])], chunksize=1):
            rows.append(r); json.dump(rows, open(a["out"], "w")); print(r["task"], r["kind"], r["seed"], f"test {r['test']:.4f} of {r['scale']:.3f} valid {r['valid']:.4f}", f"same {r.get('same', 0):.4f}", r["numbers"], f"{r['seconds']:.0f}s", r.get("text", "")[:90], flush=True)
