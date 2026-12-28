"""Real series: what do networks trained in the same way have in common? A short program copied from the MEAN of the twins, only where the data are.
python common.py cores. READOUT.md, section 4. Samples, not proofs."""
import json, os, sys; sys.path.insert(0, os.environ["INV03"])
import numpy as np, sealed
from multiprocessing import Pool
from evaluate import networks
from mech import visited
raw = lambda net: [np.array(v, float) for v in net[:6]] + [float(net[6]), np.array(net[7], float)]
rms = lambda a: float(np.sqrt((a ** 2).mean()))
def table(x, deg):                                        # what the program can use: the last two values
    a, b = x[..., 1:], x[..., :-1]; T = [np.ones_like(a), a, b]
    return np.stack(T + [a * a, a * b, b * b] if deg == 2 else T, -1)
if __name__ == "__main__":
    old = {r["rule"]["series"]: r for r in networks("real")}; names = list(old); K = 5; got = {k: [] for k in names}; jobs = [("relu", dict(old[k]["rule"]), [778, i, s]) for i, k in enumerate(names) for s in range(K)]; out = []
    with Pool(int(sys.argv[1])) as p:
        for r in p.imap(sealed.train, jobs):
            k = r["rule"]["series"]; got[k].append(r["net"])
            if len(got[k]) < K: continue
            q = sealed.series(k); cut = int(.8 * len(q)); g = np.random.default_rng(9); L = 24; i = g.integers(0, cut - L, 4000); x = np.clip(q[i[:, None] + np.arange(L)] + .05 * g.normal(size=(4000, L)), -1, 1)      # as in the training: the first 80 %
            N = [raw(v) for v in got[k]]; ans = lambda x: np.stack([visited(n, x)[:, 1:] @ n[5] + n[6] for n in N]); Y = ans(x)[:, :, 8:]; real = ans(q[None, :-1])[:, 0]; true = q[1:]; base = ((q[cut:-1] - q[cut + 1:]) ** 2).mean(); err = lambda z: round(float(((z - true[cut:]) ** 2).mean() / base), 3)
            row = dict(series=k, unseen=len(true) - cut, twins=round(float(np.sqrt(np.mean([rms(real[a, cut:] - real[b, cut:]) ** 2 for a in range(K) for b in range(a)]))), 4), networks=[err(v[cut:]) for v in real], mean=err(real.mean(0)[cut:]))
            for deg in (1, 2):
                w = np.linalg.lstsq(table(x, deg)[:, 7:].reshape(-1, 3 * deg), Y.mean(0).reshape(-1), rcond=None)[0]; z = table(q[:-1], deg) @ w; z = z[cut - 1:]
                row[f"program{deg}"] = dict(w=w.round(3).tolist(), error=err(z), far=round(float(np.sqrt(np.mean([rms(v[cut:] - z) ** 2 for v in real]))), 4))
            out.append(row); print(json.dumps(row), flush=True); json.dump(out, open("common.json", "w"))
