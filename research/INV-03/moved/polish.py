"""A network is moved until its own certificate is narrow. The program, the address and the box are read from the network, take part in the
training, and are thrown away at the end: extract.py begins again from the weights alone.
teacher "own": only the answers of the network itself are used (for an ordinary network, already trained). "law": the data of the task."""
import sys, json, time
import numpy as np, torch
import os; sys.path.insert(0, os.environ.get("INV03", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from cert import round_net, fit
torch.set_num_threads(1); F = torch.float64

def law(rule, x):
    import sealed                                                      # of the branch inv-03-wide-night
    return sealed.follow(rule, x)

def AFmul(a, b):
    A, B = a[1].abs().sum(-1), b[1].abs().sum(-1)
    return a[0] * b[0], a[0][..., None] * b[1] + b[0][..., None] * a[1], A * B + a[2] * (b[0].abs() + B) + b[2] * (a[0].abs() + A) + a[2] * b[2]
def mat(M, a): return a[0] @ M.T, torch.einsum("ij,pjs->pis", M, a[1]), a[2] @ M.abs().T
def quad(C, ix, v):
    P = [AFmul(v[i], v[j]) for i, j in ix]; return mat(C, tuple(torch.stack([p[q] for p in P], 1) for q in range(3)))
def relu(a):
    w = a[1].abs().sum(-1) + a[2]; lo, hi = a[0] - w, a[0] + w; mid = (lo < 0) & (hi > 0)
    p = torch.where(lo >= 0, 1., torch.where(hi <= 0, 0., hi / (hi - lo).clamp_min(1e-12))); M = torch.where(mid, -p * lo, 0.)
    return p * a[0] + M / 2, p[..., None] * a[1], p * a[2] + M / 2
def most(a): return a[0].abs() + a[1].abs().sum(-1) + a[2]

def one(w, Cz, Ca, Ce, ix, rho, T, G, Zr, z0, x0, dz, dx):
    q, k, m = len(z0), z0.shape[1], len(T); S = 1 + k + m
    def sym(c, i, a): g = torch.zeros(q, S, dtype=F); g[:, i] = a; return c, g, torch.zeros(q, dtype=F)
    one_, zero = sym(torch.ones(q, dtype=F), 0, 0.), sym(torch.zeros(q, dtype=F), 0, 0.); z = [sym(z0[:, i], i, dz[i]) for i in range(k)]; x = sym(x0, k, dx)
    e = quad(Ce, ix, [one_, zero] + z); g = e[1] + torch.cat([torch.zeros(m, k + 1, dtype=F), G * rho], 1)
    u = mat(w["W"], (e[0], g, e[2])); u = (u[0] + x0[:, None] * w["X"] + w["b"], u[1] + x[1][:, None] * w["X"][:, None], u[2])
    h = mat(w["V"], relu(u)); h = (h[0] + w["o"], h[1], h[2]); v = [one_, x] + z; z1 = quad(Cz, ix, v); a = quad(Ca[None], ix, v)
    b = quad(Ce, ix, [one_, zero] + [(z1[0][:, i], z1[1][:, i], z1[2][:, i]) for i in range(k)])
    t = mat(T, (h[0] - b[0], h[1] - b[1], h[2] + b[2])); y = mat(w["c"][None], h)
    return most(t), most((y[0] + w["d"] - a[0], y[1] - a[1], y[2] + a[2]))[:, 0], most(z1)

def own(net, x):
    W, X, b, V, o, c, off, h0 = net; h = np.tile(h0, (len(x), 1)); out = []
    for t in range(x.shape[1]): h = np.maximum(h @ W.T + np.multiply.outer(x[:, t], X) + b, 0) @ V.T + o; out.append(h @ c + off)
    return np.stack(out, 1)

def polish(r, k, steps=3000, lr=2e-3, lam=.01, teacher="law", pieces=48, seed=0, decay=1e-5, first=0):
    """first: steps with only the forgetting penalty, before there is any program (needed for an ordinary network)."""
    t0 = time.time(); rng = np.random.default_rng(seed); n = [np.array(v, float) if not np.isscalar(v) else float(v) for v in r["net"][:8]]; base = [np.array(v) for v in n]
    p = {q: torch.nn.Parameter(torch.tensor(np.array(v, float), dtype=F)) for q, v in zip("WXbVocdu", n)}
    ans = (lambda x: own(base, x)) if teacher == "own" else (lambda x: law(r["rule"], x))
    def data():
        x = rng.uniform(-1, 1, (128, 12)); x[::4] = np.sign(x[::4]); return x, torch.tensor(ans(x))
    def loss_task():
        x, y = data(); x = torch.tensor(x); h = p["u"].expand(len(x), len(p["u"])); e = 0.
        for t in range(12): h = torch.relu(h @ p["W"].T + x[:, t, None] * p["X"] + p["b"]) @ p["V"].T + p["o"]; e = e + ((h @ p["c"] + p["d"] - y[:, t]) ** 2).mean()
        return e / 12 + decay * sum((p[q] ** 2).sum() for q in "WXV")
    o = torch.optim.Adam(p.values(), lr)
    for i in range(first):
        for g in o.param_groups: g["lr"] = 5e-3 * min(1, 2 * (1 - i / first) + .1)
        l = loss_task() + 1e-2 * (torch.relu((p["V"].abs() @ p["W"].abs()).sum(1) - .3) ** 2).sum(); o.zero_grad(); l.backward(); o.step()
    N, M = (24, 24) if k == 1 else (16, 16); last = None
    for part in range(3):                                              # the program is read again from the network three times
        now = [p[q].detach().numpy() for q in "WXbVocdu"]; f = fit(round_net(now), k, runs=1000, seed=part)
        Cz, Ca, Ce, ix = f["prog"]; T = torch.tensor(f["T"]); G = torch.linalg.inv(T); piv = f["piv"]; m = len(T); rest = [i for i in range(m) if i not in piv]
        q = [torch.nn.Parameter(torch.tensor(c)) for c in (Cz, Ca, Ce)]; Zr = torch.tensor(f["Z"] * 1.05); rho = torch.tensor(f["rest"] * 1.1 + 1e-3); rows = T[piv]
        want = rows @ q[2].detach()                                    # what is read of the address of z is z, always
        use = torch.zeros(len(ix), dtype=F); use[[i for i, (a, b) in enumerate(ix) if 1 not in (a, b)]] = 1
        o = torch.optim.Adam([dict(params=list(p.values()), lr=lr), dict(params=q, lr=lr)]); n_s = steps // 3
        for i in range(n_s):
            for g in o.param_groups: g["lr"] = lr * (1 - i / n_s * .9)
            C = q[2] * use; E = torch.zeros_like(C); E[rest] = C[rest]; E[piv] = torch.linalg.solve(rows[:, piv], want - rows[:, rest] @ C[rest])
            z0 = (torch.tensor(rng.integers(0, N, (pieces, k))) * 2 + 1 - N) / N * Zr; x0 = (torch.tensor(rng.integers(0, M, pieces)) * 2. + 1 - M) / M
            far = rho; s = 0.
            for _ in range(2):
                need, eps, zz = one(p, q[0], q[1], E, ix, far, T, G, Zr, z0, x0, Zr / N, 1 / M); far = need.max(0).values.clamp(max=20.)
            out = eps.topk(6).values.mean()
            l = loss_task() + lam * (torch.minimum(out ** 2, 2 * out) + .1 * (torch.relu(zz - Zr) ** 2).sum())
            o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(list(p.values()) + q, 1.); o.step()
            rho = torch.maximum(far.detach(), .97 * rho)               # it follows the largest seen, and forgets slowly
        last = float(out.detach())
    w = [p[q].detach().numpy() for q in "WXbVocdu"]; x = np.random.default_rng(9).uniform(-1, 1, (10000, 40)); x[::4] = np.sign(x[::4]); y = own(w, x)
    return dict(r, net=[v.tolist() for v in w] + [0], error=float(abs(y - (law(r["rule"], x) if "d" in r["rule"] else own(base, x))).max()), moved=float(abs(y - own(base, x)).max()), k=k, last=last, seconds=round(time.time() - t0))

def job(a):
    r, kw = a
    try: return polish(r, **kw)
    except Exception as e: return dict(r, failed=f"{type(e).__name__} {e}", k=kw["k"])

if __name__ == "__main__":
    from multiprocessing import Pool
    a = json.loads(sys.argv[1]); R = json.load(open(a["from"])); J = [(r, dict(k=k, **a.get("how", {}))) for r in R for k in (1, 2)]; out = []
    with Pool(a.get("cores", 12)) as pool:
        for q in pool.imap(job, J):
            print(q["seed"], "k", q["k"], q.get("failed") or f"err {q['error']:.3f} moved {q['moved']:.3f} last {q['last']:.3f} {q['seconds']}s", flush=True)
            if "failed" not in q: out.append(q); json.dump(out, open(a["out"], "w"))
