"""python rules.py : exploratory, on the text to validate. A rule "after these n letters, the network says x" for EVERY past: the memory before them can be any number in [-1, 1]. How many letters are needed until the next letter is decided?
Intervals with floats, not a proof in Lean. In layer 1 the gates only see two letters, so what stays of the past is their product, exactly. In layer 2 the gates and the drives can move as far as layer 1 can."""
import json
import numpy as np, torch
from short import HERE, TEACHER, text
sig = lambda q: 1 / (1 + np.exp(-q))
def memory(N, x):
    """For texts x (places, letters): each unit of layer 1 is in h ± e and each one of layer 2 is in c ± r, after them and whatever came before. The first letter is only "the letter before"."""
    (W1, b1), (W2, b2), _ = N; m = len(b1) // 2; K = W1.shape[1] // 2; A, B = abs(W2[:, :m]).T, abs(W2[:, m:]).T; h = np.zeros((len(x), m)); e = np.ones_like(h); lo, hi = -e, e.copy()
    for t in range(1, x.shape[1]):
        q = W1[:, x[:, t]].T + W1[:, K + x[:, t - 1]].T + b1; z, f = np.tanh(q[:, :m]), sig(q[:, m:]); h0, e0 = h, e; h, e = f * h + (1 - f) * z, f * e
        q = h @ W2[:, :m].T + h0 @ W2[:, m:].T + b2; d = e @ A + e0 @ B; zl, zh, fl, fh = np.tanh((q - d)[:, :m]), np.tanh((q + d)[:, :m]), sig((q - d)[:, m:]), sig((q + d)[:, m:])
        lo, hi = np.minimum(fl * lo + (1 - fl) * zl, fh * lo + (1 - fh) * zl), np.maximum(fl * hi + (1 - fl) * zh, fh * hi + (1 - fh) * zh)
    return h, e, (lo + hi) / 2, (hi - lo) / 2
def says(N, x):
    """The next letter at the middle, if it is the same for every past, and how far each logit can be at most."""
    W, b = N[2]; m = W.shape[1] // 2; U, V = W[:, :m], W[:, m:]; h, e, c, r = memory(N, x); y = h @ U.T + c @ V.T + b; top = y.argmax(1)
    ok = np.array([np.delete(y[i, k] - y[i] - abs(U[k] - U) @ e[i] - abs(V[k] - V) @ r[i], k).min() > 0 for i, k in enumerate(top)]); return top, ok, y, e @ abs(U).T + r @ abs(V).T
def main(places=300, most=1024):
    N = [(W.double().numpy(), b.double().numpy()) for W, b in torch.load(TEACHER)]; va = text.data()[1]; at = np.random.default_rng(51).integers(most + 1, len(va), places); a = {}
    for n in (4, 8, 16, 32, 64, 128, 256, 512, 1024):
        _, ok, _, far = says(N, va[at[:, None] - n + np.arange(n)].astype(int)); a[n] = dict(decided=float(ok.mean()), within_tenth=float((far.max(1) <= .1).mean()), middle_error=float(np.median(far.max(1)))); print(n, *(f"{k} {v:.3g}" for k, v in a[n].items()), flush=True)
    (HERE / "results/rules.json").write_text(json.dumps(a, indent=1))
if __name__ == "__main__": main()
