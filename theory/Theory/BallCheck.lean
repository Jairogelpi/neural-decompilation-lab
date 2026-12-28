/-!
# The check of `Ball.lean`, with no library, so that it can be compiled

For networks with a large memory that were not trained to forget. A finite graph: each node is a class of recent inputs, and has a set of memories,
`centre + lines + ellipse`. The sums of symbols are those of `Decompile.lean`, but the first `m` symbols are together in a ball: `s₀² + ... ≤ 1`.
Whole numbers. What is only a guess is marked: nothing depends on it.
-/

namespace Decompile.B

structure AF where
  c : Int
  g : List Int
  r : Int

structure Net where
  D : Nat
  W : List (List Int)
  X : List Int
  b : List Int
  V : List (List Int)
  o : List Int
  c : List Int
  off : Int

abbrev Term := Int × Nat × Nat

def size (a : Int) : Int := a.natAbs
def gadd : List Int → List Int → List Int
  | [], b => b
  | a, [] => a
  | a :: as, b :: bs => (a + b) :: gadd as bs
def norm1 : List Int → Int
  | [] => 0
  | a :: as => size a + norm1 as
def sq : List Int → Int
  | [] => 0
  | a :: as => a * a + sq as

/-- A guess of the root, from above. -/
def root (n : Nat) : Nat := (List.range 9).foldl (fun x _ => (x + n / x) / 2) (2 ^ (n.log2 / 2 + 1)) + 1
/-- Not under the root of `a`. -/
def up (a : Int) : Int := let r := (root a.toNat : Int); if a ≤ 0 then 0 else if a ≤ r * r then r else a
/-- The largest size of a sum whose first `m` symbols are in a ball. -/
def normB (m : Nat) (g : List Int) : Int := up (sq (g.take m)) + norm1 (g.drop m)

def AF.const (a : Int) : AF := ⟨a, [], 0⟩
def AF.add (f h : AF) : AF := ⟨f.c + h.c, gadd f.g h.g, f.r + h.r⟩
def AF.scale (k : Int) (f : AF) : AF := ⟨k * f.c, f.g.map (k * ·), size k * f.r⟩
def AF.mul (m : Nat) (f h : AF) : AF :=
  let F := normB m f.g
  let H := normB m h.g
  ⟨f.c * h.c, gadd (h.g.map (f.c * ·)) (f.g.map (h.c * ·)), F * H + f.r * (size h.c + H) + h.r * (size f.c + F) + f.r * h.r⟩
def AF.most (m : Nat) (f : AF) : Int := size f.c + normB m f.g + f.r
def AF.relu (m Q : Nat) (f : AF) : AF :=
  let w := normB m f.g + f.r
  let lo := f.c - w
  let hi := f.c + w
  if 0 ≤ lo then f.scale Q
  else if hi ≤ 0 then .const 0
  else
    let p := max 0 (min (Q : Int) (Q * hi / (hi - lo)))
    let M := max (-(p * lo)) ((Q - p) * hi)
    ⟨p * f.c + M / 2, f.g.map (p * ·), p * f.r + (M - M / 2)⟩
def AF.div (K : Nat) (f : AF) : AF := ⟨f.c / K, f.g.map (· / (K : Int)), f.r / K + 2 + f.g.length⟩

def dotA : List Int → List AF → AF
  | w :: ws, f :: fs => (f.scale w).add (dotA ws fs)
  | _, _ => .const 0
def at' (l : List AF) (i : Nat) : AF := l.getD i (.const 0)
def sumA (m : Nat) : List Term → List AF → AF
  | [], _ => .const 0
  | (a, i, j) :: l, v => (((at' v i).mul m (at' v j)).scale a).add (sumA m l v)
def sym (c : Int) (i : Nat) (a : Int) : AF := ⟨c, List.replicate i 0 ++ [a], 0⟩
def middles (N : Nat) (a : Int) : List Int := (List.range N).map fun i : Nat => a * (2 * (i : Int) + 1 - N)
def longest : List AF → Nat
  | [] => 0
  | f :: fs => max f.g.length (longest fs)
def free : Nat → List AF → List AF
  | _, [] => []
  | N, f :: fs => if f.r = 0 then f :: free N fs else ⟨f.c, gadd f.g (List.replicate N 0 ++ [f.r]), 0⟩ :: free (N + 1) fs

/-- `m`: symbols in the ball. `dim`: numbers of memory. `now`: pieces of the input and half their width. `M`: axes for the guess of the weights.
The program is as in `Wide.lean`. -/
structure Ball where
  m : Nat
  dim : Nat
  now : Nat × Int
  T : List (List Int)
  t : List Int
  read : List (List Term)
  next : List (List Term)
  out : List Term
  ρ : List Int
  Q : Nat
  eps : Int
  Z : Nat
  M : List (List Int)

/-- A class. `H`: its set, D h. `to`: the class where each piece of the input goes. `A`: where the older inputs are in the next class.
`F`: a guess of the inverse of its ellipse. -/
structure Node where
  H : List AF
  to : List Nat
  A : List AF
  F : List (List Int)

section

variable (n : Net) (k : Ball)

/-- One step of the network. `H`: D h. `X`: D x. The answer: D h'. -/
def stepA (H : List AF) (X : AF) : List AF :=
  let F := (List.range n.W.length).map fun j => (((dotA (n.W.getD j []) H).add (X.scale (n.X.getD j 0))).add (.const (n.b.getD j 0 * n.D))).relu k.m k.Q
  let U := free (max (longest F) (max (longest H) (max X.g.length k.m))) F
  (List.range n.V.length).map fun i => ((dotA (n.V.getD i []) U).add (.const (n.o.getD i 0 * (k.Q * (n.D : Int) ^ 2)))).div (k.Q * n.D ^ 2)

/-- D⁵ Φ -/
def readA (H : List AF) : List AF :=
  let u := (List.range k.T.length).map fun i => (dotA (k.T.getD i []) H).add (.const (k.t.getD i 0 * n.D))
  (List.range k.read.length).map fun j => sumA k.m (k.read.getD j []) (.const ((n.D : Int) ^ 2) :: .const 0 :: u)

/-- From these memories, one input of one piece: the program stays near what it reads, and near in the answer. `H'`: after the step. -/
def passes (R : List AF) (N : Nat) (cx hx : Int) (H' : List AF) : Bool :=
  let X := sym cx (N + k.read.length) hx
  let z := (List.range k.read.length).map fun j => (at' R j).add (sym 0 (N + j) (k.ρ.getD j 0 * (n.D : Int) ^ 4))
  let x2 := X.mul k.m X
  let t := .const ((n.D : Int) ^ 5) :: X.scale ((n.D : Int) ^ 4) :: x2.scale ((n.D : Int) ^ 3) :: (x2.mul k.m X).scale ((n.D : Int) ^ 2) :: z
  let R' := readA n k H'
  (List.range k.read.length).all (fun j => decide ((((at' R' j).scale ((n.D : Int) ^ 6)).add ((sumA k.m (k.next.getD j []) t).scale (-1))).most k.m ≤ k.ρ.getD j 0 * (n.D : Int) ^ 10))
    && decide (((((dotA n.c H').add (.const (n.off * n.D))).scale ((n.D : Int) ^ 9)).add ((sumA k.m k.out t).scale (-1))).most k.m ≤ k.eps * (n.D : Int) ^ 10)

/-! ### Inside a ball -/

/-- `Σ wₖ aₖ bₖ` -/
def dot3 : List Int → List Int → List Int → Int
  | w :: ws, a :: as, b :: bs => w * a * b + dot3 ws as bs
  | _, _, _ => 0

/-- A guess: `S Sᵀ` near `M`. -/
def chol (m : Nat) (M : Array (Array Int)) : Array (Array Int) := Id.run do
  let mut S : Array (Array Int) := Array.replicate m (Array.replicate m 0)
  for i in [0:m] do
    for j in [0:i+1] do
      let mut v := (M.getD i #[]).getD j 0
      for l in [0:j] do v := v - (S.getD i #[]).getD l 0 * (S.getD j #[]).getD l 0
      let d := (S.getD j #[]).getD j 0
      let y : Int := if i = j then (root v.toNat : Int) - 1 else if d = 0 then 0 else v / d
      S := S.modify i fun r => r.set! j y
  return S

/-- A guess: the best weight of each column is one over its size. The first is the constant, then the ball, then the others. -/
def weights (m : Nat) (rows : List (List Int)) (W : Nat) : List Int :=
  let c := rows.foldl (fun a r => gadd a (r.map fun x => x * x)) []
  let f (a : Int) : Int := W / (root a.toNat : Int) + 1
  f (c.getD 0 0) :: (List.replicate m (f ((c.drop 1).take m).sum) ++ (c.drop (1 + m)).map f)

def cdiv (a b : Int) : Int := a / b + 1

/-- With weights `w`, columns `S`: the sums `rows` are in the ball of radius `Z`, if the constant is 1, the next `m` symbols are in a ball and the others at most 1. -/
def inball (m : Nat) (Z K : Nat) (rows S : List (List Int)) (w0 wb : Int) (w : List Int) (γ e : Int) : Bool :=
  let ws := w0 :: (List.replicate m wb ++ w)
  let one := List.replicate m (1 : Int)
  decide (0 < w0) && decide (0 < wb) && w.all (fun a => decide (0 < a)) && decide (0 < K) && decide (0 ≤ γ + e) && rows.all (fun r => decide (r.length ≤ ws.length)) && S.all (fun r => decide (r.length ≤ m))
    && (List.range m).all (fun i => decide (((List.range m).map fun j => size ((if i = j then γ else 0) - dot3 ws (rows.getD i []) (rows.getD j []) - dot3 one (S.getD i []) (S.getD j []))).sum ≤ e))
    && decide ((cdiv K w0 + cdiv K wb + (w.map (cdiv K)).sum) * (γ + e) ≤ (Z : Int) ^ 2 * K)

/-- The guesses for `inball`. `R`: the same symbols in the axes where their sizes are compared. -/
def fits (m Z : Nat) (U R : List AF) : Bool :=
  let rows := U.map fun f => f.c :: f.g
  let W := 2 ^ 44
  let K : Nat := 2 ^ 54
  let ws := weights m (R.map fun f => f.c :: f.g) W
  let w0 := ws.getD 0 1
  let wb := ws.getD 1 1
  let w := ws.drop (1 + m)
  let γ' := (Z : Int) ^ 2 * K / (cdiv K w0 + cdiv K wb + (w.map (cdiv K)).sum)
  let e := γ' / 2 ^ 24
  let γ := γ' - e
  let G := (rows.map fun a => (rows.map fun b => dot3 ws a b).toArray).toArray
  let M := ((List.range m).map fun i => ((List.range m).map fun j => (if i = j then γ else 0) - (G.getD i #[]).getD j 0).toArray).toArray
  inball m Z K rows ((chol m M).toList.map (·.toList)) w0 wb w γ e

/-- These memories are in the set `T`: `U` and `A` say, `Z` times, which symbols of `T` give each one. -/
def into (H' T U A R : List AF) : Bool :=
  U.length == k.m && fits k.m k.Z U R && (U ++ A).all (fun f => f.r == 0) && A.all (fun f => decide (f.most k.m ≤ k.Z)) && T.length == k.dim
    && T.all (fun f => decide (f.g.length ≤ k.m + A.length))
    && (List.range k.dim).all fun i => decide (((((at' H' i).scale k.Z).add (.const (-(k.Z * (at' T i).c)))).add ((dotA (at' T i).g (U ++ A)).scale (-1))).most k.m ≤ k.Z * (at' T i).r)

/-- A guess: the symbols of the ball of `T`, and what is outside of its lines in the axes `M`. -/
def guess (H' : List AF) (T : Node) (A : List AF) : List AF × List AF :=
  let d := (List.range k.dim).map fun i => (((at' H' i).scale k.Z).add (.const (-(k.Z * (at' T.H i).c)))).add ((dotA ((at' T.H i).g.drop k.m) A).scale (-1))
  let out (F : List (List Int)) : List AF := F.map fun r => let f := dotA r d; let q := (n.D : Int) * 2 ^ 20; ⟨f.c / q, f.g.map (· / q), 0⟩
  (out T.F, out k.M)

/-- From the class `v`: every input leads to the set of the next class, and the program is right. -/
def node (all : Array Node) (v : Nat) : Bool :=
  match all[v]? with
  | none => false
  | some a =>
    let R := readA n k a.H
    let N := max k.m (max (longest a.H) (longest R))
    let i := N + k.read.length
    a.H.length == k.dim && (List.range k.now.1).all fun p =>
      let cx := k.now.2 * (2 * (p : Int) + 1 - k.now.1)
      let H' := stepA n k a.H (sym cx i k.now.2)
      let A := sym 0 i k.Z :: a.A
      passes n k R N cx k.now.2 H' && match all[a.to.getD p 0]? with
        | none => false
        | some T => let U := guess n k H' T A; into k H' T.H U.1 A U.2

def plain : Bool :=
  let v := k.read.length + 4
  decide (0 < n.D) && decide (0 < k.Q) && decide (0 < k.Z) && n.V.length == k.dim && n.W.all (fun w => decide (w.length ≤ k.dim)) && n.V.all (fun w => decide (w.length ≤ n.W.length)) && decide (n.c.length ≤ k.dim)
    && k.T.all (fun w => decide (w.length ≤ k.dim)) && k.read.all (·.all fun t => decide (t.2.1 < k.T.length + 2) && decide (t.2.2 < k.T.length + 2)) && k.next.all (·.all fun t => decide (t.2.1 < v) && decide (t.2.2 < v))
    && k.out.all (fun t => decide (t.2.1 < v) && decide (t.2.2 < v)) && k.ρ.all (fun a => decide (0 ≤ a)) && (k.now.1 : Int) * k.now.2 == n.D && decide (0 < k.now.1)

/-- The first class is the real start, and the program begins near what it reads there. -/
def starting (all : Array Node) (h0 z0 : List Int) : Bool :=
  h0.length == k.dim && (match all[0]? with
    | none => false
    | some a => a.H.length == k.dim && (List.range k.dim).all fun i => (at' a.H i).c == h0.getD i 0 && (at' a.H i).g.isEmpty && decide (0 ≤ (at' a.H i).r)) &&
  (List.range k.read.length).all fun j =>
    decide ((AF.add (.const (z0.getD j 0 * (n.D : Int) ^ 4)) ((at' (readA n k (h0.map .const)) j).scale (-1))).most k.m ≤ k.ρ.getD j 0 * (n.D : Int) ^ 4)

end

end Decompile.B
