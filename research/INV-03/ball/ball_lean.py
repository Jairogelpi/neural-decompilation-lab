"""The data of BallCheck.lean from what ball.py found. python ball_lean.py b.pkl out_prefix : out.head, out.nodes, and out.wrong0..7 with a wrong program, out.bent0..1 with another network."""
import math, pickle, sys
from fractions import Fraction as Fr
import numpy as np
b = pickle.load(open(sys.argv[1], "rb")); out = sys.argv[2]; G = b["G"]; q = b["q"]; N_ = len(b["net"][4]); Q20 = 2 ** 20; r20 = lambda v, q=Q20: np.round(np.asarray(v, float) * q) / q; M = G["M"]; Z = 2 ** 28
f = lambda v: [f(a) for a in v] if isinstance(v, (list, tuple, np.ndarray)) else Fr(float(v)); net = f(b["net"][:8]); F = r20(b["F"]); fm = r20(b["fm"]); t = [-sum((Fr(float(x)) * Fr(float(y)) for x, y in zip(row, fm)), Fr(0)) for row in F]
D = Q20 * M
def walk(v):
    global D
    if isinstance(v, list): [walk(a) for a in v]
    else: D = math.lcm(D, v.denominator)
walk(net); walk(t); I = lambda v: int(v * D) if isinstance(v, Fr) else int(Fr(float(v)) * D); L = lambda l: [len(l)] + [x for a in l for x in (a if isinstance(a, list) else [a])]; row = lambda v: L([I(a) for a in v]); rows = lambda v: L([row(a) for a in v])
N, C = (r20(a) for a in q["powers"]); rd = r20(q["read"][1:]); R = np.zeros((len(rd), 6, 6))
for w, mo in zip(rd.T, b["mon"]): i = [0] * (2 - len(mo)) + [2 + e for e in mo]; R[:, i[0], i[1]] += w
terms = lambda A, at: L([[I(A[i, j]), i, at(j)] for i in range(A.shape[0]) for j in range(A.shape[1]) if A[i, j]]); prog = lambda j: j + 3 if j else 0
H0 = np.array([float(a) for a in net[7]]); u = F @ (H0 - fm); v = np.r_[1, 0, u]; z0 = r20([v @ a @ v for a in R]); rho = r20(b["rho"] * 1.002 + 2e-5); eps = float(r20(b["eps"] * 1.003 + 1e-4))
def head(net, N, C): return [D, *rows(net[0]), *row(net[1]), *row(net[2]), *rows(net[3]), *row(net[4]), *row(net[5]), I(net[6]), N_, N_, M, D // M, *rows(F), *row(t), *L([terms(a, lambda j: j) for a in R]), *L([terms(a, prog) for a in N]), *terms(C, prog), *row(rho), 2 ** 16, I(eps), Z, *L([L([int(x) for x in np.round(a * Q20)]) for a in G["T"]]), *row(net[7]), *row(z0)]
put = lambda name, v: open(name, "w").write(" ".join(map(str, v)) + "\n"); put(out + ".head", head(net, N, C)); rng = np.random.default_rng(5); bent = []
for t_ in range(8):                                                            # wrong programs: one coefficient moved by 3 times what is allowed
    N1, C1 = N.copy(), C.copy(); A = N1 if t_ % 2 else C1; at = tuple(rng.choice(np.argwhere(A != 0))); A[at] += rng.choice([-1, 1]) * float(r20(3 * max(eps, rho[at[0]] if t_ % 2 else 0))); put(f"{out}.wrong{t_}", head(net, N1, C1))
for t_ in range(2):                                                            # another network: one weight that is not that of the training
    W1 = [list(r) for r in net[0]]; i, j = rng.integers(len(W1)), rng.integers(N_); W1[i][j] += Fr(1 if t_ else -1); put(f"{out}.bent{t_}", head([W1] + net[1:], N, C))
ints = lambda v: np.round(np.asarray(v) * Q20).astype(np.int64); Cn, gn, Ln, Fi, An = ints(G["C"]), ints(G["g"]), ints(G["L"]), ints(b["Li"]), G["A"]; r0 = Q20 // 2 ** 14
with open(out + ".nodes", "w") as o:
    o.write(f"{len(Cn)}\n")
    for v in range(len(Cn)):
        if v == 0: a = [N_] + [x for i in range(N_) for x in (I(net[7][i]), 0, D // 2 ** 14)]
        else: a = [N_] + [x for i in range(N_) for x in (Cn[v, i], N_ + G["q"], *Ln[v, i], *gn[v, :, i], r0)]
        a += [M, *G["to"][v], G["q"] - 1]
        for s, (k, c) in enumerate(An[v]): a += [round(c * Z), N_ + s + 1, *[0] * (N_ + s), round(k * Z), 0]
        a += [N_] + [x for i in range(N_) for x in (N_, *Fi[v, i])]; o.write(" ".join(map(str, a)) + "\n")
print("classes", len(Cn), "D bits", D.bit_length(), "eps", eps, "rho", rho.tolist(), "program: z' =", N.tolist(), "answer", C.tolist())
