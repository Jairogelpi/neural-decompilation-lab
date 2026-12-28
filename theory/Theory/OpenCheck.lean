import Theory.QrnnCheck

/-! The part of `Gates.lean` that runs: the check of a quasi-recurrent network that does not ask how open its gates are. -/

namespace Qrnn

variable (N P : Net) (E : Array ℚ) (eps : ℚ)

/-- Over `exp d - 1` when `d ≤ 1`: the error of a gate, for each part that it lets in. -/
def kap (d : ℚ) : ℚ := d + d * d

def checkOpen : Bool :=
  N.K == P.K && N.m == P.m && (List.range (2 * N.m)).all (fun i => decide (0 ≤ Ev E i)) &&
  (List.range N.m).all (fun k => decide (d1 N P (N.m + k) ≤ 1 ∧ d1 N P k + 2 * kap (d1 N P (N.m + k)) ≤ Ev E k)) &&
  (List.range N.m).all (fun k => decide (d2 N P E (N.m + k) ≤ 1 ∧ d2 N P E k + 2 * kap (d2 N P E (N.m + k)) ≤ Ev E (N.m + k))) &&
  (List.range N.K).all (fun c => decide (dO N P E c ≤ eps))

end Qrnn
