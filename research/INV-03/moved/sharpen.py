"""Extraction with the network FROZEN: the program and the address are moved until the certificate is narrow. No law, no data of the task,
no change of the weights. Whatever it finds is only believed after the check."""
import json, sys, time
import numpy as np, torch
from cert import D, round_net, fit
from mech import streams, feats
from polish import one, F
import extract as X

def alone(C, start, x):
    z = np.zeros((len(x), x.shape[1] + 1, len(C))); z[:, 0] = start
    for t in range(x.shape[1]): z[:, t + 1] = np.clip(feats(z[:, t], x[:, t])[0] @ C.T, -3, 3)
    return z

def sharpen(n, k, steps=900, lr=4e-3, seed=0, pieces=64, f=None):
    f = f or fit(n, k); rng = np.random.default_rng(seed); Cz, Ca, Ce, ix = f["prog"]; T = torch.tensor(f["T"]); G = torch.linalg.inv(T); piv = f["piv"]; m = len(T)
    others = [i for i in range(m) if i not in piv]; w = {q: torch.tensor(np.array(v, float), dtype=F) for q, v in zip("WXbVocdu", n)}
    q = [torch.nn.Parameter(torch.tensor(np.array(c, float))) for c in (Cz, Ca, Ce)]; Zr = torch.tensor(f["Z"] * 1.05); rho = torch.tensor(f["rest"] * 1.1 + 1e-3); rows = T[piv]
    want = torch.tensor(np.round((rows @ q[2].detach()).numpy() * 1e4) / 1e4)
    use = torch.zeros(len(ix), dtype=F); use[[i for i, (a, b) in enumerate(ix) if 1 not in (a, b)]] = 1; N = M = 32 if k == 1 else 16
    def address():
        C = q[2] * use; E = torch.zeros_like(C); E[others] = C[others]; E[piv] = torch.linalg.solve(rows[:, piv], want * use - rows[:, others] @ C[others]); return E
    o = torch.optim.Adam([dict(params=q[:2], lr=lr), dict(params=q[2:], lr=lr)])
    for i in range(steps):
        for g in o.param_groups: g["lr"] = lr * (.02 + .98 * (1 - i / steps))
        z0 = (torch.tensor(rng.integers(0, N, (pieces, k))) * 2 + 1 - N) / N * Zr; x0 = (torch.tensor(rng.integers(0, M, pieces)) * 2. + 1 - M) / M; far = rho; E = address()
        for _ in range(2):
            need, eps, zz = one(w, q[0], q[1], E, ix, far, T, G, Zr, z0, x0, Zr / N, 1 / M); far = need.max(0).values.clamp(max=20.)
        out = eps.topk(6).values.mean(); l = out + (torch.relu(zz - Zr) ** 2).sum(); o.zero_grad(); l.backward(); o.step(); rho = torch.maximum(far.detach(), .97 * rho)
    r4 = lambda v: np.round(v.detach().numpy() * 1e4) / 1e4; Cz, Ca = r4(q[0]), r4(q[1]); Ce = np.round(address().detach().numpy() * D) / D
    z = alone(Cz, f["start"], streams(np.random.default_rng(1), 2000, 40)); T = f["T"]; first = feats(f["start"][None], np.zeros(1))[0][0]
    return dict(f, prog=(Cz, Ca, Ce, ix), Z=abs(z).max((0, 1)), rest=abs(T @ (n[7] - Ce @ first)))       # the box grows from the start only

def job(r, grids=((1, [64], 64), (2, [16, 16], 16))):
    t0 = time.time(); n = round_net(r["net"]); out = dict(seed=r["seed"], n=r["n"], m=r["m"], law=r["text"], error=r["error"], tries=[]); torch.set_num_threads(1)
    for k, N, M in grids:
        try:
            f = fit(n, k); out.update(flat=f["flat"], eig=f["eig"][:3].round(3).tolist())
            for name, g in (("fit", f), ("sharp", sharpen(n, k, f=f))):
                ok, eps, rho, Zr = X.close(n, g, N, M); out["tries"].append(dict(k=k, how=name, closed=bool(ok), eps=float(eps)))
                if ok and eps < out.get("eps", 1e9): out.update(eps=float(eps), k=k, data=X.export(n, g, N, M, rho, Zr, eps)); out["program"] = X.say(out["data"])
        except Exception as e: out["tries"].append(dict(k=k, error=f"{type(e).__name__} {e}"))
    out["seconds"] = round(time.time() - t0); return out

def line(q):
    return f"{q['seed']} err {q['error']:.3f} flat {q.get('flat', 0):.2f} eps {q.get('eps', float('nan')):.3f} k {q.get('k')} {q['seconds']}s | " + " ".join(f"{t['k']}{t.get('how', '')} {'%.3f' % t['eps'] if t.get('closed') else 'OPEN' + t.get('error', '')}" for t in q["tries"]) + f" | {q['law']} || {q.get('program')}"

if __name__ == "__main__":
    from multiprocessing import Pool
    J = [r for f in sys.argv[2:] for r in json.load(open(f))]; res = []
    with Pool(14) as p:
        for q in p.imap(job, J): res.append(q); print(line(q), flush=True); json.dump(res, open(sys.argv[1], "w"))
