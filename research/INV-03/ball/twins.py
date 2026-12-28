"""Written by another working session of this project. Exploratory. Real series: how far are two networks from each other that were trained in the same way, with only the seed changed?"""
import os, sys, json; sys.path.insert(0, os.environ["INV03"])
import numpy as np, sealed
from multiprocessing import Pool
from evaluate import networks
from mech import visited, streams
raw = lambda net: [np.array(v, float) for v in net[:6]] + [float(net[6]), np.array(net[7], float)]
if __name__ == "__main__":
    old = {r["rule"]["series"]: r for r in networks("real")}; jobs = [("relu", dict(r["rule"]), [777, i, s]) for i, (k, r) in enumerate(old.items()) for s in (0, 1)]; print([(k, round(r.get("seconds", 0))) for k, r in old.items()], flush=True); got = {k: [r["net"]] for k, r in old.items()}
    with Pool(int(sys.argv[1])) as p:
        for r in p.imap(sealed.train, jobs):
            k = r["rule"]["series"]; got[k].append(r["net"])
            if len(got[k]) < 3: continue
            q = sealed.series(k); cut = int(.8 * len(q)); x = streams(np.random.default_rng(9), 2000, 60); N = [raw(v) for v in got[k]]; Y = [visited(n, x)[:, 11:] @ n[5] + n[6] for n in N]; Z = [visited(n, q[None, :-1])[0, 1:] @ n[5] + n[6] for n in N]; base = ((q[cut:-1] - q[cut + 1:]) ** 2).mean()
            A = np.stack([q[1:cut - 1], q[:cut - 2], np.ones(cut - 2)], 1); w = np.linalg.lstsq(A, q[2:cut], rcond=None)[0]; ar = np.stack([q[cut:-1], q[cut - 1:-2], np.ones(len(q) - 1 - cut)], 1) @ w; pairs = [(0, 1), (0, 2), (1, 2)]
            print(k, "any stream: apart worst", [round(float(abs(Y[a] - Y[b]).max()), 2) for a, b in pairs], "typical", [round(float(np.sqrt(((Y[a] - Y[b]) ** 2).mean())), 2) for a, b in pairs], "flat", round(float((Y[0].max() - Y[0].min()) / 2), 2), "| on the series, last 20 %: apart worst", [round(float(abs(Z[a] - Z[b])[cut:].max()), 2) for a, b in pairs], "| error networks", [round(float(((z[cut:] - q[cut + 1:]) ** 2).mean() / base), 2) for z in Z], "two past values", round(float(((ar - q[cut + 1:]) ** 2).mean() / base), 2), flush=True)
