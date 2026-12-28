import Theory.GlassCheck

/-! The check of `Glass.lean` as a program. `glasscheck file`: whole numbers over 2 ^ 40. Reads: ρ, n, the units of the network, its answer, the units of the
program, its answer, `E`, `eps`. Says yes or no. `Glass.sound` proves what a yes means. Trusted here: the compiler of Lean, and this reader. -/

open Glass

abbrev Get := StateM Nat

def numbers (b : ByteArray) : Array Int := Id.run do
  let mut out : Array Int := #[]
  let mut n : Int := 0
  let mut neg := false
  let mut on := false
  for i in [0:b.size] do
    let c := b.get! i
    if c == 45 then neg := true
    else if 48 ≤ c && c ≤ 57 then n := n * 10 + (c.toNat - 48 : Nat); on := true
    else
      if on then out := out.push (if neg then -n else n)
      n := 0; neg := false; on := false
  if on then out := out.push (if neg then -n else n)
  return out

variable (d : Array Int)
def int : Get Int := do let i ← get; set (i + 1); return d[i]!
def rat : Get ℚ := do return mkRat (← int d) (2 ^ 40)
def quad : Get Quad := do return ⟨← rat d, ← rat d, ← rat d, ← rat d, ← rat d, ← rat d⟩
def piece : Get Piece := do return ⟨(← int d).toNat, (← int d).toNat, ← rat d, ← rat d, ← quad d, ← quad d⟩
def many {α : Type} (n : Nat) (f : Get α) : Get (Array α) := do
  let mut l : Array α := #[]
  for _ in [0:n] do l := l.push (← f)
  return l
def net (ρ : ℚ) (n : Nat) : Get Net := do return ⟨ρ, ← many n (piece d), ← many n (rat d), ← rat d⟩

def main (a : List String) : IO UInt32 := do
  let d := numbers (← IO.FS.readBinFile a[0]!)
  let ((N, P, E, eps), _) := (do
    let ρ ← rat d; let n := (← int d).toNat
    return (← net d ρ n, ← net d ρ n, ← many n (rat d), ← rat d) : Get (Net × Net × Array ℚ × ℚ)).run 0
  let yes := check N P E eps && E.all (fun e => decide (0 ≤ e))
  IO.println s!"units {N.units.size} eps {(eps * 1000000).floor} / 1000000 : {if yes then "yes" else "no"}"
  return if yes then 0 else 1
