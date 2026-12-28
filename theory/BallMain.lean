import Theory.BallCheck

/-! The check of `BallCheck.lean` as a program. `ballcheck head nodes from to`: reads whole numbers, looks at the classes `from .. to`.
`ballcheck head nodes need v w ...`: the smallest bounds that those classes accept.
`Ball.lean` proves what follows if every class of `nodes` passes. What is trusted here: the compiler of Lean, and this reader. -/

open Decompile.B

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

section
variable (d : Array Int)
def int : Get Int := do let i ← get; set (i + 1); return d[i]!
def nat : Get Nat := do return (← int d).toNat
def many {α : Type} (f : Get α) : Get (List α) := do
  let k ← nat d
  let mut l : List α := []
  for _ in [0:k] do l := (← f) :: l
  return l.reverse
def ints : Get (List Int) := many d (int d)
def term : Get Term := do let a ← int d; let i ← nat d; let j ← nat d; return (a, i, j)
def netG : Get Net := do return ⟨← nat d, ← many d (ints d), ← ints d, ← ints d, ← many d (ints d), ← ints d, ← ints d, ← int d⟩
def ballG : Get Ball := do
  return ⟨← nat d, ← nat d, (← nat d, ← int d), ← many d (ints d), ← ints d, ← many d (many d (term d)), ← many d (many d (term d)), ← many d (term d), ← ints d, ← nat d, ← int d, ← nat d, ← many d (ints d)⟩
/-- `s`: the numbers of the sets are written over 2 ^ 20, and used over `D`. -/
def nodeG (s : Int) (first : Bool) : Get Node := do
  let af (s : Int) : Get AF := do let c ← int d; let g ← ints d; let r ← int d; return ⟨c * s, g.map (· * s), r * s⟩
  return ⟨← many d (af (if first then 1 else s)), ← many d (nat d), ← many d (af 1), ← many d (ints d)⟩
end

/-- Only a help for the search: the smallest bounds that this class accepts, in 1 / 2 ^ 20: one for each number of the program, and `eps`. The
proof is the check with those bounds. -/
def need (n : Net) (k : Ball) (a : Node) : List Int :=
  let R := readA n k a.H
  let N := max k.m (max (longest a.H) (longest R))
  let i := N + k.read.length
  let u (f : AF) : Int := f.most k.m * 2 ^ 20 / (n.D : Int) ^ 11 + 1
  (List.range k.now.1).foldl (fun (b : List Int) (p : Nat) =>
    let X := sym (k.now.2 * (2 * (p : Int) + 1 - k.now.1)) i k.now.2
    let z := (List.range k.read.length).map fun j => (at' R j).add (sym 0 (N + j) (k.ρ.getD j 0 * (n.D : Int) ^ 4))
    let x2 := X.mul k.m X
    let t := .const ((n.D : Int) ^ 5) :: X.scale ((n.D : Int) ^ 4) :: x2.scale ((n.D : Int) ^ 3) :: (x2.mul k.m X).scale ((n.D : Int) ^ 2) :: z
    let H' := stepA n k a.H X
    let R' := readA n k H'
    let s := (List.range k.read.length).map fun j => u (((at' R' j).scale ((n.D : Int) ^ 6)).add ((sumA k.m (k.next.getD j []) t).scale (-1)))
    let e := u ((((dotA n.c H').add (.const (n.off * n.D))).scale ((n.D : Int) ^ 9)).add ((sumA k.m k.out t).scale (-1)))
    (s ++ [e]).zipWith max b) (List.replicate (k.read.length + 1) 0)

def main (a : List String) : IO UInt32 := do
  let h := numbers (← IO.FS.readBinFile a[0]!)
  let ((n, k, h0, z0), _) := (do return (← netG h, ← ballG h, ← ints h, ← ints h) : Get (Net × Ball × List Int × List Int)).run 0
  let d := numbers (← IO.FS.readBinFile a[1]!)
  let total := (d[0]!).toNat
  let mut all : Array Node := #[]
  let mut at_ := 1
  for v in [0:total] do
    let (x, j) := (nodeG d ((n.D : Int) / 2 ^ 20) (v == 0)).run at_
    all := all.push x; at_ := j
  if a[2]! == "need" then
    let r := (a.drop 3).foldl (fun (b : List Int) v => match all[v.toNat!]? with | some x => (need n k x).zipWith max b | none => b) (List.replicate (k.read.length + 1) 0)
    IO.println (" ".intercalate (r.map toString))
    return 0
  let lo := a[2]!.toNat!
  let hi := min a[3]!.toNat! total
  let mut bad := 0
  let mut done := 0
  let mut stop := false
  for v in [lo:hi] do
    if !stop then
      done := done + 1
      if !(node n k all v) then
        bad := bad + 1
        if a.length > 4 then stop := true
  IO.println s!"classes {total} plain {plain n k} starting {starting n k all h0 z0} from {lo} to {hi} looked {done} wrong {bad} left {d.size - at_}"
  return 0
