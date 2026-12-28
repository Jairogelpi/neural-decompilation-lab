"""Real series: is what the program does not copy of any use? Error in the last 20 %, that nobody saw, over the error of saying the last value again. The programs see only the network, never the series."""
import numpy as np, sas, sealed
from evaluate import networks
from mech import visited
raw = lambda net: [np.array(v, float) for v in net[:6]] + [float(net[6]), np.array(net[7], float)]
for r in networks("real"):
    q = sealed.series(r["rule"]["series"]); n = raw(r["net"]); cut = int(.8 * len(q)); y = visited(n, q[None, :-1])[0, 1:] @ n[5] + n[6]; base = ((q[cut:-1] - q[cut + 1:]) ** 2).mean(); err = lambda p: ((p[cut:] - q[cut + 1:]) ** 2).mean() / base
    out = [f"network {err(y):.2f}"]
    for deg in (1, 2):
        S = sas.reduce(sas.fit(n, deg, 3))[1]
        for k in (1, 2, 3): p = sas.alone(S[k], q[None, :-1])[0]; out.append(f"deg{deg} k{k} {err(p):.2f} (from the network {np.sqrt(((p - y)[cut:] ** 2).mean() / ((y[cut:] - q[cut + 1:]) ** 2).mean()):.2f})")
    for p in (1, 2, 3):                                                # the simplest thing there is, fitted to the first 80 % of the series
        A = np.stack([q[2 - i:cut - i] for i in range(p)] + [np.ones(cut - 2)], 1); w = np.linalg.lstsq(A, q[3:cut + 1], rcond=None)[0]; P = np.stack([q[cut - i:len(q) - 1 - i] for i in range(p)] + [np.ones(len(q) - 1 - cut)], 1) @ w; out.append(f"AR{p} {((P - q[cut + 1:]) ** 2).mean() / base:.2f}")
    print(r["id"], r["rule"]["series"], "held out", len(q) - 1 - cut, "|", " | ".join(out), flush=True)
