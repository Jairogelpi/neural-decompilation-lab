import Theory.AnyCheck

/-! How `anycheck` and `livecheck` read a network from a file of whole numbers. A fraction is two numbers. It is trusted: no theorem speaks of it. -/

namespace Reader
open Any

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
def nat : Get Nat := do let i ← get; set (i + 1); return d[i]!.toNat
def rat : Get ℚ := do let i ← get; set (i + 2); return mkRat d[i]! d[i + 1]!.toNat
def many {α} (n : Nat) (g : Get α) : Get (Array α) := do
  let mut l : Array α := Array.mkEmpty n
  for _ in [0:n] do l := l.push (← g)
  return l
def list {α} (g : Get α) : Get (List α) := do return (← many (← nat d) g).toList
def op : Get Op := do
  let n := nat d; let q := rat d
  match ← n with
  | 0 => return .real (← n)
  | 1 => return .look (← n) (← list d q)
  | 2 => return .lin (← list d (do return (← n, ← q))) (← q)
  | 3 => return .mul (← n) (← n)
  | 4 => return .relu (← n)
  | 5 => return .tanh (← n)
  | 6 => return .sig (← n)
  | 7 => return .mix (← n) (← n) (← n)
  | 8 => return .cell (← n) (← n) (← n) (← n)
  | 9 => return .mean (← list d (do return (← n, ← n)))
  | _ => return .norm (← list d n) (← n) (← q) (← q) (← q)

end Reader
