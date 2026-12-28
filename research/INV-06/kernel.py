"""python kernel.py results/tiny.json digits Trained.lean : writes a trained GRU, its copy and the bounds as a Lean file (theory/Theory/Trained.lean), so that the kernel alone checks it: no compiler and no program that reads a file.
The numbers of the network are exact: each one is a whole number over 2^60. Those of the copy are over 10^digits. The chip may err 1 part in 10^9."""
import json, math, sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np, nets, torch
GRID, CHIP = 10 ** 10, 1e-9
def whole(x):
    q = F(float(x)) * 2 ** 60; assert q.denominator == 1; return q.numerator
def ops(N, name, f):
    row = lambda w: name + " [" + ", ".join(map(str, w)) + "]"; out = []
    for i, op in enumerate(N.ops):
        t = op[0]; w = f(i, op)
        if t == nets.LOOK: out.append(f".look {op[1]} ({row(w[0])})")
        elif t == nets.LIN: out.append(f".lin ([{', '.join(map(str, op[1]))}].zip ({row(w[0])})) (({row(w[1])}).getD 0 0)")
        else: out.append({nets.MUL: ".mul", nets.TANH: ".tanh", nets.SIG: ".sig", nets.MIX: ".mix"}[t] + " " + " ".join(map(str, op[1:])))
    return "#[" + ",\n    ".join(out) + "]"
def main(path, k, out):
    a = json.loads(Path(path).read_text()); k = int(k); net = nets.torch_net("gru", a["n"]).double(); net.load_state_dict(torch.load(path + ".pt")); N = nets.write_as_net("gru", net, None); P = nets.Copy(N, k)
    up = lambda x: math.ceil(x * GRID * (1 + 1e-9)) / GRID; e, b = np.zeros(N.m), np.ones(N.m)
    for _ in range(5000):
        r = nets.pass_(N, P, e, b, CHIP * 1.01, up); x, y = r[0][N.next], r[1][N.next]
        if (x <= e).all() and (y <= b).all(): break
        e, b = np.maximum(e, x * 1.001), np.maximum(b, y)
    else: raise SystemExit("does not close")
    ints = lambda v: "[" + ", ".join(str(math.ceil(F(float(x)) * GRID - F(1, 100))) for x in v) + "]"; eps = math.ceil(r[0][N.out].max() * 1000) / 1000; numbers = sum(p.numel() for p in net.parameters())
    exact = ops(N, "bin", lambda i, op: [[whole(x) for x in w] for w in nets.numbers(op)]); copy = ops(N, "dec", lambda i, op: P.whole[i]); j = next(i for i, o in enumerate(N.ops) if o[0] == nets.LIN); bad = list(P.whole); bad[j] = [[bad[j][0][0] + 10 ** k, *bad[j][0][1:]], bad[j][1]]
    tail = f"next := #[{', '.join(map(str, N.next))}]\n  out := [{', '.join(map(str, N.out))}]"
    Path(out).write_text(f"""import Theory.Any

/-!
# A trained network, checked by the kernel alone

Made by research/INV-06/kernel.py. A GRU of {a['n']} units and {numbers} numbers, trained on text (test loss {a['test']:.2f} nats a letter: it is small, and a poor model). `network` has its exact numbers, whole numbers over 2^60, and `copy`
has {k} digits after the point. `right` says that each logit is within {eps} for every text of every length, with a chip that errs 1 part in 10^9 in each operation. Nothing is compiled and no file is read: it is the kernel that
does the sums. In `wrong` one number of the copy is moved by 1.
-/

namespace Trained

open Any

def bin (l : List ℤ) : List ℚ := l.map fun i => (i : ℚ) / 2 ^ 60
def dec (l : List ℤ) : List ℚ := l.map fun i => (i : ℚ) / 10 ^ {k}

noncomputable def network : Net where
  m := {N.m}
  ops := {exact}
  {tail}

noncomputable def copy : Net where
  m := {N.m}
  ops := {copy}
  {tail}

/-- In units of 10^-10: how far each node can be, and how large. Made by Python, that is not trusted. -/
def farI : List ℤ := {ints(r[0])}
def largeI : List ℤ := {ints(r[1])}
def far (i : ℕ) : ℚ := (farI.getD i 0 : ℚ) / 10 ^ 10
def large (i : ℕ) : ℚ := (largeI.getD i 0 : ℚ) / 10 ^ 10
def chip (i : ℕ) : ℚ := large i / (11 * 10 ^ 8)

set_option maxRecDepth 100000 in
theorem right : check far large chip network copy ({F(eps).limit_denominator(1000)}) = true := by decide +kernel

/-- What a wrong number does: node {N.m + j} of the copy with its first number moved by 1. -/
noncomputable def moved : Net := {{ copy with ops := copy.ops.set! {j} (.lin ([{', '.join(map(str, N.ops[j][1]))}].zip (dec [{', '.join(map(str, bad[j][0]))}])) ((dec [{bad[j][1][0]}]).getD 0 0)) }}

set_option maxRecDepth 100000 in
theorem wrong : check far large chip network moved ({F(eps).limit_denominator(1000)}) = false := by decide +kernel

/-- **What `right` means.** Every text, of every length. -/
theorem for_ever {{x : ℕ → ℕ → ℕ}} {{y s v s' v' : ℕ → ℕ → ℝ}} (hy : ∀ t k, |y t k| ≤ 1) (goes : ∀ t, Step network (fun _ => 0) (x t) (y t) (s t) (v t))
    (goes' : ∀ t, Step copy (fun k => chip k) (x t) (y t) (s' t) (v' t)) (start : ∀ j < network.m, Nr far large (s 0) (s' 0) j)
    (keep : ∀ t, ∀ j < network.m, s (t + 1) j = v t (network.next.getD j 0) ∧ s' (t + 1) j = v' t (copy.next.getD j 0)) :
    ∀ t, ∀ o ∈ network.out, |v t o - v' t o| ≤ (({F(eps).limit_denominator(1000)} : ℚ) : ℝ) :=
  sound right hy goes goes' start fun t j hj => Or.inl (keep t j hj)

end Trained

#print axioms Trained.for_ever
""", encoding="utf8"); print("nodes", N.m + len(N.ops), "numbers", numbers, "eps", eps, "chip", max(r[2]))
if __name__ == "__main__": main(*sys.argv[1:])
