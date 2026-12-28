import Theory.OpenCheck

/-! The check of `Qrnn.lean` as a program. `qrnncheck file`: each number is two whole numbers, a fraction. Reads: `K`, `m`, the network (`w1 b1 w2 b2 wo bo`),
the program in the same way, `E` (`2 m`), `eps`. Says yes or no. A yes of any of the two checks is enough: `Qrnn.sound` and `Qrnn.sound_open` prove what it means. Trusted here: the compiler of Lean, and this reader. -/

open Qrnn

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
def rat : Get ℚ := do let a ← int d; let b ← int d; return mkRat a b.toNat
def many (n : Nat) : Get (Array ℚ) := do
  let mut l : Array ℚ := Array.mkEmpty n
  for _ in [0:n] do l := l.push (← rat d)
  return l
def net (K m : Nat) : Get Net := do
  return ⟨K, m, ← many d (2 * m * (2 * K)), ← many d (2 * m), ← many d (2 * m * (2 * m)), ← many d (2 * m), ← many d (K * (2 * m)), ← many d K⟩

def main (a : List String) : IO UInt32 := do
  let d := numbers (← IO.FS.readBinFile a[0]!)
  let ((N, P, E, eps), _) := (do
    let K := (← int d).toNat; let m := (← int d).toNat
    return (← net d K m, ← net d K m, ← many d (2 * m), ← rat d) : Get (Net × Net × Array ℚ × ℚ)).run 0
  let yes := check N P E eps || checkOpen N P E eps
  IO.println s!"letters {N.K} units {2 * N.m} eps {(eps * 1000000).floor} / 1000000 : {if yes then "yes" else "no"}"
  return if yes then 0 else 1
