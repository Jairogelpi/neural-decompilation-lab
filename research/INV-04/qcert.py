"""python qcert.py net.pt digits qrnncheck : the file for `qrnncheck` (theory/QrnnMain.lean), and its answer, for the letter model of text.py and its copy with
`digits` after the point. E is made here exactly as the checker will check it (fractions, e < 2.7182818286); Python is not trusted, Lean checks it.
Then 8 wrong copies (one number moved, seen to change a logit by more than eps) must be rejected."""
import math, subprocess, sys, tempfile, time
from fractions import Fraction as F
import numpy as np, torch
E9 = F(27182818286, 10 ** 10); S = 2 ** 50
def up(M): return F(1) if M <= 0 else E9 ** math.ceil(M)
def roof(q): return F(math.ceil(q * S), S)                                  # a little more, with a short denominator
def bounds(N, P, m, K):
    (W1, b1), (W2, b2), (WO, bO) = [(W.tolist(), b.tolist()) for W, b in N]; (V1, c1), (V2, c2), (VO, cO) = [(W.tolist(), b.tolist()) for W, b in P]
    f = lambda v: F(v); E = [None] * (2 * m)
    d1 = lambda r: max([F(0)] + [abs(f(W1[r][c]) - f(V1[r][c])) for c in range(K)]) + max([F(0)] + [abs(f(W1[r][K + c]) - f(V1[r][K + c])) for c in range(K)]) + abs(f(b1[r]) - f(c1[r]))
    M1 = lambda r: max([F(0)] + [f(W1[r][c]) for c in range(K)]) + max([F(0)] + [f(W1[r][K + c]) for c in range(K)]) + f(b1[r])
    for k in range(m): E[k] = roof(d1(k) + d1(m + k) / 2 * (1 + up(M1(m + k))))
    def d2(r): return sum(abs(f(V2[r][j])) * E[j] + abs(f(V2[r][m + j])) * E[j] + abs(f(W2[r][j]) - f(V2[r][j])) + abs(f(W2[r][m + j]) - f(V2[r][m + j])) for j in range(m)) + abs(f(b2[r]) - f(c2[r]))
    def M2(r): return sum(abs(f(W2[r][j])) + abs(f(W2[r][m + j])) for j in range(m)) + f(b2[r])
    for k in range(m): E[m + k] = roof(d2(k) + d2(m + k) / 2 * (1 + up(M2(m + k))))
    eps = max(sum(abs(f(VO[c][j])) * E[j] + abs(f(WO[c][j]) - f(VO[c][j])) for j in range(2 * m)) + abs(f(bO[c]) - f(cO[c])) for c in range(K))
    return E, roof(eps)
def write(path, N, P, E, eps, m, K):
    with open(path, "w") as o:
        o.write(f"{K} {m}\n")
        for M in (N, P):
            for W, b in M: o.write(" ".join(f"{q.numerator} {q.denominator}" for q in map(F, [*W.flatten().tolist(), *b.tolist()])) + "\n")
        o.write(" ".join(f"{q.numerator} {q.denominator}" for q in [*E, eps]) + "\n")
def ask(check, N, P, m, K, E=None, eps=None):
    if E is None: E, eps = bounds(N, P, m, K)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f: path = f.name
    write(path, N, P, E, eps, m, K); t = time.time(); r = subprocess.run([check, path], capture_output=True, text=True); return r.returncode == 0 and "yes" in r.stdout, float(eps), time.time() - t, r.stdout.strip()
def logits(M, x, m, K):
    """The network with other code: numpy, double."""
    (W1, b1), (W2, b2), (WO, bO) = M; y = np.eye(K)[x]; prev = np.vstack([np.zeros(K), y[:-1]]); hs = []; h1 = np.zeros(m); h2 = np.zeros(m); out = []
    for t in range(len(x)):
        u = W1 @ np.r_[y[t], prev[t]] + b1; z, g = np.tanh(u[:m]), 1 / (1 + np.exp(-u[m:])); old1 = h1; h1 = g * h1 + (1 - g) * z
        u = W2 @ np.r_[h1, old1] + b2; z, g = np.tanh(u[:m]), 1 / (1 + np.exp(-u[m:])); h2 = g * h2 + (1 - g) * z; out.append(WO @ np.r_[h1, h2] + bO)
    return np.array(out)
if __name__ == "__main__":
    N = [(W.numpy(), b.numpy()) for W, b in torch.load(sys.argv[1])]; m = N[1][0].shape[1] // 2; K = N[2][0].shape[0]; d = int(sys.argv[2])
    P = [(W.round(d), b.round(d)) for W, b in N]; ok, eps, s, out = ask(sys.argv[3], N, P, m, K); print("copy with", d, "digits:", out, f"| {s:.1f}s", flush=True)
    if not ok or eps > 1: sys.exit(0)                                  # no wrong copy can be seen beyond eps
    g = np.random.default_rng(5); x = g.integers(0, K, 300); E, e = bounds(N, P, m, K); wrong = []
    print("seen on 300 random letters:", float(abs(logits(N, x, m, K) - logits(P, x, m, K)).max()), flush=True)
    while len(wrong) < 8:
        Q = [(W.copy(), b.copy()) for W, b in P]; L = int(g.integers(3)); W = Q[L][0]; i, j = g.integers(W.shape[0]), g.integers(W.shape[1]); W[i, j] += float(g.choice([-1, 1]) * g.uniform(1, 3))
        if abs(logits(N, x, m, K) - logits(Q, x, m, K)).max() > eps: wrong.append(ask(sys.argv[3], N, Q, m, K, E, e)[0])
    print("wrong copies accepted:", sum(wrong), "of 8", flush=True)
