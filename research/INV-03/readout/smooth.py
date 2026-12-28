"""Real series. The domain is not every stream, but every stream whose steps are not larger than those of the series (times 1.2)."""
import sys, numpy as np, sas, sealed
from evaluate import networks
from mech import visited, streams as every
raw = lambda net: [np.array(v, float) for v in net[:6]] + [float(net[6]), np.array(net[7], float)]
def walks(d):
    def f(rng, runs, long):
        x = np.empty((runs, long)); x[:, 0] = rng.uniform(-1, 1, runs); e = rng.uniform(-1, 1, (runs, long)); k = rng.integers(0, 4, runs); e[k == 1] = np.sign(e[k == 1]); e[k == 2] = np.repeat(e[k == 2], 5, 1)[:, :long]; e[k == 3] = np.sign(np.repeat(e[k == 3], 7, 1)[:, :long])
        for t in range(1, long): x[:, t] = np.clip(x[:, t - 1] + d * e[:, t], -1, 1)
        return x
    return f
if __name__ == "__main__":
    for r in networks("real"):
        s = r["rule"]["series"]; q = sealed.series(s); step = abs(np.diff(q)).max(); n = raw(r["net"]); print(r["id"], s, "points", len(q), f"largest step {step:.2f}, 99% {np.quantile(abs(np.diff(q)), .99):.2f}, error against last value {r['error']:.2f}", flush=True)
        for name, d in (("every", None), ("1.2 step", 1.2 * step), ("99%", np.quantile(abs(np.diff(q)), .99))):
            g = every if d is None else walks(d); sas.streams = g; x = g(np.random.default_rng(99), 2000, 100); y = visited(n, x)[:, 1:] @ n[5] + n[6]; last = abs(y - x).max(); flat = (y.max() - y.min()) / 2; yd = visited(n, q[None])[:, 1:] @ n[5] + n[6]
            for deg in (1, 2, 3):
                w, S = sas.reduce(sas.fit(n, deg, 3)); e = {k: float(abs(sas.alone(v, x) - y).max()) for k, v in S.items()}; ed = {k: float(abs(sas.alone(v, q[None]) - yd).max()) for k, v in S.items()}
                print("   ", name, "deg", deg, f"flat {flat:.2f} last {last:.2f} |", " ".join(f"{k}:{v:.3f}" for k, v in e.items()), "| on the series", " ".join(f"{k}:{v:.3f}" for k, v in ed.items() if k in (1, 2, 3, 5)), flush=True)
