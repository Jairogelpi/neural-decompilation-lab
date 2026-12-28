"""python open.py letters net.pt qrnncheck : how many digits a copy of a letter model needs with the bound of `Qrnn.sound_open` (theory/Theory/Gates.lean), that does not ask how open the gates are.
python open.py gru '{"kind": "gru", ...}' : trains the GRU of text.py, as it is, and says if its loop closes (`Gates.gru`).
Python is not trusted for the letters: Lean checks each yes. The numbers of the GRU are floats, and prove nothing."""
import runpy, sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "INV-04"))
import qcert, text  # noqa: E402
def bounds(N, P, m, K):
    """E and eps as `checkOpen` checks them, in fractions; None if some gate can move by more than 1."""
    (W1, b1), (W2, b2), (WO, bO) = [(W.tolist(), b.tolist()) for W, b in N]; (V1, c1), (V2, c2), (VO, cO) = [(W.tolist(), b.tolist()) for W, b in P]
    off = lambda w, v: abs(F(w) - F(v))
    largest = lambda w, v: max(map(off, w, v), default=F(0))
    row = lambda w, v, e: sum(abs(F(q)) * x + off(p, q) for p, q, x in zip(w, v, e))
    close = lambda d: None if max(d[m:]) > 1 else [qcert.roof(d[k] + 2 * (d[m + k] + d[m + k] ** 2)) for k in range(m)]
    one = close([largest(W1[r][:K], V1[r][:K]) + largest(W1[r][K:], V1[r][K:]) + off(b1[r], c1[r]) for r in range(2 * m)])
    two = one and close([row(W2[r], V2[r], one + one) + off(b2[r], c2[r]) for r in range(2 * m)])
    return two and (one + two, qcert.roof(max(row(WO[c], VO[c], one + two) + off(bO[c], cO[c]) for c in range(K))))
def loop(W, b):
    """PyTorch keeps reset, update, new. How much an error of the memory comes back larger after one step, in the worst case: under 1, all copies with enough digits are proved. And without the gates."""
    r, z, n = np.split(abs(W), 3); C = n.sum(1) + abs(np.split(b, 3)[2]); size = lambda G: float(abs(np.linalg.eigvals(G)).max())
    return size(n + C[:, None] / 4 * r + 2 * z), size(n)
def letters(path, check):
    import torch
    T = torch.load(path); N = [(W.numpy(), b.numpy()) for W, b in T]; m = N[1][0].shape[1] // 2; K = N[2][0].shape[0]; g = np.random.default_rng(5); x = g.integers(0, K, 300)
    for digits in range(5, 13):
        P = [(W.round(digits), b.round(digits)) for W, b in N]; new = bounds(N, P, m, K); old = text.bound(T, [(torch.tensor(W), torch.tensor(b)) for W, b in P])
        print(f"digits {digits} | old bound {old:.3g} | new bound {float(new[1]) if new else 'none'} | seen {abs(qcert.logits(N, x, m, K) - qcert.logits(P, x, m, K)).max():.2g}", flush=True)
        if new and new[1] <= F(1, 10): break
    else: return
    yes, eps, seconds, out = qcert.ask(check, N, P, m, K, *new); print(f"Lean: {out} | {seconds:.1f}s", flush=True); wrong = []
    while len(wrong) < 8:
        Q = [(W.copy(), b.copy()) for W, b in P]; W = Q[int(g.integers(3))][0]; W[g.integers(W.shape[0]), g.integers(W.shape[1])] += float(g.choice([-1, 1]) * g.uniform(1, 3))
        if abs(qcert.logits(N, x, m, K) - qcert.logits(Q, x, m, K)).max() > eps: wrong.append(qcert.ask(check, N, Q, m, K, *new)[0])
    print("wrong copies accepted:", sum(wrong), "of 8", flush=True)
if __name__ == "__main__":
    if sys.argv[1] == "letters": letters(*sys.argv[2:])
    else:
        sys.argv = ["text.py", sys.argv[2]]; g = runpy.run_path(text.__file__, run_name="__main__")["net"].g
        print("loop of the GRU: %.3g, without its gates %.3g" % loop(g.weight_hh_l0.detach().numpy(), g.bias_hh_l0.detach().numpy()), flush=True)
