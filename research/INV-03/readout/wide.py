"""From a trained network with any size of memory to the theorem of Wide.lean. python wide.py nets.json index p "(old pieces)" now margin out_folder jobs
Writes the data (exact weights), the check cut by the first inputs, and wrong programs. The search is not trusted."""
import json, math, os, pickle, sys
from fractions import Fraction as Fr
import numpy as np
from window import raw, run
from readout import writer
def certificate(net, p, P, M, margin):
    r = run(net, p, P, M, plain=True, full=True)
    if not r["closed"]: return r
    return dict(r, net=net, eps_=r["eps"] * margin, rho_=r["rho_"] * margin + 1e-6, beta=r["beta"] * 1.002 + 2e-6)
r20 = lambda v, q=2 ** 20: np.round(np.asarray(v, float) * q) / q
def data(r):
    f = lambda v: [f(a) for a in v] if isinstance(v, (list, tuple, np.ndarray)) else Fr(float(v)); W, X, b, V, o, c, off, h0 = f(r["net"][:8]); F, fm, mid, beta = (f(r20(r[q])) for q in ("F", "fm", "mid", "beta")); t = [-sum((a * b for a, b in zip(row, fm)), Fr(0)) for row in F]
    N, C = (r20(a) for a in r["q"]["powers"]); rd = r20(r["q"]["read"][1:]); R = np.zeros((len(rd), 6, 6))
    for w, mo in zip(rd.T, r["mon"]): i = [0] * (2 - len(mo)) + [2 + e for e in mo]; R[:, i[0], i[1]] += w
    D = 2 ** 20 * math.lcm(*r["P"], r["M"])
    def walk(v):
        nonlocal D
        if isinstance(v, list): [walk(a) for a in v]
        else: D = math.lcm(D, v.denominator)
    walk([W, X, b, V, o, c, [off], h0, t]); I, row, rows, terms, machine = writer(D); H0 = np.array([float(a) for a in h0]); u = r20(r["F"]) @ (H0 - r20(r["fm"])); v = np.r_[1, 0, u]; z0 = r20([v @ a @ v for a in R])
    pieces = lambda P: "[" + ", ".join(f"({m}, {D // m})" for m in P) + "]"; nx, out = machine(N, C)
    text = (f"def net : Net := ⟨{D}, {rows(W)}, {row(X)}, {row(b)}, {rows(V)}, {row(o)}, {row(c)}, {I(off)}⟩\n"
        f"def prog : Wide := ⟨{row(mid)}, {row(beta)}, {pieces(r['P'])}, ({r['M']}, {D // r['M']}), {rows(F)}, {row(t)}, [{', '.join(terms(a, lambda j: j) for a in R)}],\n  {nx},\n  {out}, {row(r20(r['rho_']) + 2 ** -20)}, 64, {I(float(r20(r['eps_']) + 2 ** -20))}⟩\n"
        f"def h0 : List ℤ := {row(h0)}\ndef z0 : List ℤ := {row(z0)}\n"); return text, D, machine, (N, C)
if __name__ == "__main__":
    nets, i, p, P, M, margin, out, jobs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), eval(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), sys.argv[7], int(sys.argv[8]); q = json.load(open(nets))[i]; r = certificate(q["net"], p, P, M, margin)
    print(q["seed"], "memory", len(q["net"][4]), "units", len(q["net"][2]), {k: r.get(k) for k in ("closed", "eps", "eps_", "seen", "flat", "box", "seconds")}, q["text"])
    if r["closed"]:
        text, D, machine, (N, C) = data(r); print("D has", D.bit_length(), "bits"); name = "w" + "_".join(map(str, q["seed"])); pickle.dump(r, open(f"{out}/{name}.pkl", "wb"))
        head = "import Theory.Wide\nnamespace Decompile\nset_option maxRecDepth 100000\n" + text; total = int(np.prod(P)); d = next(j for j in range(1, len(P) + 1) if np.prod(P[:j]) >= jobs or j == len(P)); cut = int(np.prod(P[:d]))
        walk = "/-- The sets of memories after the first inputs of a list of cells. -/\ndef walk (ps : List (ℕ × ℤ)) (H : List AF) : List (List AF) := ps.foldl (fun Hs p => Hs.flatMap fun H => (middles p.1 p.2).map fun cx => stepA net prog H (sym cx (longest H) p.2)) [H]\n"
        for j, s in enumerate(np.array_split(np.arange(cut), jobs)): open(f"{out}/{name}_{j}.lean", "w").write(head + walk + f"#eval (((walk (prog.old.take {d}) (whole prog)).drop {s[0]}).take {len(s)}).all (look net prog (prog.old.drop {d}))\nend Decompile\n")
        rng = np.random.default_rng(5); bad = []
        for t in range(8): N1, C1 = N.copy(), C.copy(); T = N1 if t % 2 else C1; at = tuple(rng.choice(np.argwhere(T != 0))); T[at] += rng.choice([-1, 1]) * float(r20(3 * (max(r["rho_"][at[0]], r["eps_"]) if t % 2 else r["eps_"]))); bad.append(machine(N1, C1))
        open(f"{out}/{name}_rest.lean", "w").write(head + f"def wrong : List Wide := [{', '.join(f'{{ prog with next := {a}, out := {c} }}' for a, c in bad)}]\n#eval (plain net prog, starting net prog h0 z0, early net prog h0)\n#eval wrong.map fun k => plain net k && look net k k.old (whole k)\nend Decompile\n")
