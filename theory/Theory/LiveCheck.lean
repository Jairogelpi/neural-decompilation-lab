import Theory.AnyCheck
import Mathlib.Data.Nat.Factorial.Basic
import Mathlib.Data.Nat.Sqrt
import Mathlib.Algebra.BigOperators.Fin

/-! The part of `Live.lean` that runs: a copy that, while it reads, says how far it can be from the network. It does not use the network.

Every number is whole, in units of `1 / D`; the numbers of the copy in units of `1 / T`. -/

namespace Live
open Finset

/-- What is known of a number of the network, in units of `1 / D`: it is `c + g · z` up to `r`, with unknown `z` in [-1, 1] that are the same for all the nodes. And it is `c` up to `m`. -/
structure Form where
  c : ℤ
  g : List ℤ
  r : ℤ
  m : ℤ
deriving Inhabited

def abs1 : List ℤ → ℤ
  | [] => 0
  | a :: l => |a| + abs1 l

/-- `w a + b` -/
def axpy (w : ℤ) : List ℤ → List ℤ → List ℤ
  | [], b => b
  | a, [] => a.map (w * ·)
  | x :: a, y :: b => (w * x + y) :: axpy w a b

/-- The sum of the lists of `C`, each one times its number. -/
def combine : List ℤ → List (List ℤ) → List ℤ
  | a :: l, c :: C => axpy a c (combine l C)
  | _, _ => []

def most : List ℤ → ℤ
  | [] => 0
  | a :: l => max a (most l)

def form (c : ℤ) (g : List ℤ) (r : ℤ) : Form := ⟨c, g, r, abs1 g + r⟩

/-- A form in units that are `T` times smaller, back to the usual ones. -/
def shrink (T c : ℤ) (g : List ℤ) (r : ℤ) : Form := form (c / T) (g.map (· / T)) (r / T + 2 + g.length)

/-- The operations of the copy, over `T`. `s` is 0 if its numbers are those of the network, and 1 if they are the nearest ones. -/
inductive Op
  | real
  | look (t : ℕ) (w : List ℤ) (s : ℤ)
  | lin (a : List (ℕ × ℤ)) (b s : ℤ)
  | mul (i j : ℕ)
  | relu (i : ℕ)
  | tanh (i : ℕ)
  | sig (i : ℕ)
  | mix (g o d : ℕ)
  | cell (f i c g : ℕ)
  | mean (a : List (ℕ × ℕ))
  | norm (a : List ℕ) (k : ℕ) (c : ℚ)
deriving Inhabited

variable (D T : ℤ)

/-! ## The copy -/

def near (w : ℚ) : ℤ := ⌊w * T + 1 / 2⌋
def loss (l : List ℚ) : ℤ := if l.all (fun w => decide (w * T = near T w)) then 0 else 1

def Op.copy : Any.Op → Op
  | .real _ => .real
  | .look t w => .look t (w.map (near T)) (loss T w)
  | .lin a b => .lin (a.map fun p => (p.1, near T p.2)) (near T b) (loss T (b :: a.map Prod.snd))
  | .mul i j => .mul i j
  | .relu i => .relu i
  | .tanh i => .tanh i
  | .sig i => .sig i
  | .mix g o d => .mix g o d
  | .cell f i c g => .cell f i c g
  | .mean a => .mean a
  | .norm a k c _ _ => .norm a k c

/-! ## One rule for each operation -/

variable (F : ℕ → Form)

def linC : List (ℕ × ℤ) → ℤ
  | [] => 0
  | p :: l => p.2 * (F p.1).c + linC l
def linG : List (ℕ × ℤ) → List ℤ
  | [] => []
  | p :: l => axpy p.2 (F p.1).g (linG l)
/-- Twice what a sum loses. -/
def linR (s : ℤ) : List (ℕ × ℤ) → ℤ
  | [] => 0
  | p :: l => 2 * |p.2| * (F p.1).r + s * (|(F p.1).c| + (F p.1).m) + linR s l

def addF (w : ℤ) (a b : Form) : Form := form (w * a.c + b.c) (axpy w a.g b.g) (|w| * a.r + b.r)

def mulF (a b : Form) : Form := shrink D (a.c * b.c) (axpy a.c b.g (a.g.map (b.c * ·))) (|a.c| * b.r + |b.c| * a.r + a.m * b.m)

/-- The exponential of a number in [-1, 1], up to `1 / 2^58`. -/
def expQ (y : ℚ) : ℚ := (⌊(∑ i ∈ range 20, y ^ i / (i.factorial : ℚ)) * 2 ^ 60⌋ : ℚ) / 2 ^ 60

/-- `D exp (c / D)` is between the first number and the sum of the two. -/
def expI (c : ℤ) : ℤ × ℤ :=
  let x : ℚ := c / D
  let M : ℕ := 2 ^ (Nat.log2 ⌈|x|⌉₊ + 1)
  let z := expQ (x / M)
  let t := ⌊D * (z - 1 / 2 ^ 58) ^ M⌋
  (t, ⌈D * (z + 1 / 2 ^ 58) ^ M⌉ - t)

/-- The same for `D σ(c / D)`. -/
def sigI (c : ℤ) : ℤ × ℤ :=
  let e := expI D (-c)
  let t := D * D / (D + e.1 + e.2)
  (t, D * D / (D + e.1) + 1 - t)

def sigF (a : Form) : Form :=
  let e := sigI D a.c
  let q := 20 * e.1 * (D - e.1)
  shrink (20 * D * D) (20 * D * D * e.1) (a.g.map (q * ·)) (q * a.r + 20 * D * e.2 * a.m + D * a.m * a.m + 20 * D * D * e.2)

/-- `tanh x = 2 σ(2 x) - 1` -/
def tanhF (a : Form) : Form := addF 2 (sigF D (addF 1 a a)) ⟨-D, [], 0, 0⟩

def reluF (a : Form) : Form := if a.m ≤ a.c then a else if a.c ≤ -a.m then form 0 [] 0 else form (max a.c 0) [] a.m

/-- Attention. `e i`: what the exponential of score `i` is, and up to how much. -/
def meanF {n : ℕ} (s u : Fin n → Form) (t e : Fin n → ℤ) : Form :=
  let S := ∑ i, t i
  let m := (∑ i, t i * (u i).c) / S
  let d := fun i => (u i).c - m
  let δ : ℚ := most (List.ofFn fun i => (s i).m) / D
  let ε := most (List.ofFn fun i => (u i).m)
  let κ := ∑ i, t i * d i
  let b := fun i => (t i : ℚ) * δ ^ 2 + 3 * e i
  let B := ∑ i, b i
  let Y := S - S * δ - B
  if δ ≤ 1 ∧ 0 < S ∧ 0 < Y then
    shrink (D * S) (D * S * m + D * κ) (axpy D (combine (List.ofFn t) (List.ofFn fun i => (u i).g)) (combine (List.ofFn fun i => t i * d i) (List.ofFn fun i => (s i).g)))
      (D * ∑ i, t i * (u i).r + ∑ i, t i * |d i| * (s i).r +
        ⌈D * S * ((S * δ * ε + ∑ i, b i * (|d i| + ε) + (|κ| + S * ε + δ * ∑ i, t i * |d i|) / S * (S * δ + B)) / Y)⌉)
  else form m [] (most (List.ofFn fun i => |d i|) + ε)

/-- A norm: `k` over the size of `a`. `z` is the size of the copy, nearly. -/
def normF {n : ℕ} (a : Fin n → Form) (k : Form) (C : ℚ) : Form :=
  let q : ℚ := C * D ^ 2 + (∑ j, (a j).c ^ 2) / n
  let z : ℤ := Nat.sqrt ⌊q⌋₊
  let κ := q - z ^ 2
  let M := most (List.ofFn fun j => (a j).m)
  let G : ℚ := M + κ / (2 * z)
  if 0 < z ∧ 0 ≤ κ ∧ G < z then
    shrink (n * z ^ 3) (D * k.c * n * z ^ 2) (axpy (D * n * z ^ 2) k.g ((combine (List.ofFn fun j => (a j).c) (List.ofFn fun j => (a j).g)).map (-(D * k.c) * ·)))
      (D * n * z ^ 2 * k.r + D * |k.c| * ∑ j, |(a j).c| * (a j).r +
        ⌈D * n * z ^ 3 * (|k.c| * G ^ 2 / (z ^ 2 * (z - G)) + k.m * G / (z * (z - G)) + |k.c| * (κ + M ^ 2 + G ^ 2) / (2 * z ^ 3))⌉)
  else form 0 [] (D * n)

def opF (x : ℕ → ℕ) : Op → Form
  | .real => form 0 [] D
  | .look t w s => shrink (2 * T) (2 * w.getD (x t) 0 * D) [] (s * D)
  | .lin a b s => shrink T (linC F a + b * D) (linG F a) ((linR F s a + s * D) / 2 + 1)
  | .mul i j => mulF D (F i) (F j)
  | .relu i => reluF (F i)
  | .tanh i => tanhF D (F i)
  | .sig i => sigF D (F i)
  | .mix g o d => addF 1 (mulF D (sigF D (F g)) (addF (-1) (F d) (F o))) (F d)
  | .cell f i c g => addF 1 (mulF D (sigF D (F f)) (F c)) (mulF D (sigF D (F i)) (F g))
  | .mean a =>
    let top := (F (a.headD (0, 0)).1).c + most (a.map fun p => (F p.1).c - (F (a.headD (0, 0)).1).c)
    let e := Array.ofFn fun i : Fin a.length => expI D ((F a[i].1).c - top)
    meanF D (fun i => F a[i].1) (fun i => F a[i].2) (fun i => (e.getD i (0, 0)).1) (fun i => (e.getD i (0, 0)).2)
  | .norm a k c => normF D (fun j : Fin a.length => F a[j]) (F k) c

/-! ## The program -/

/-- The forms, and how many unknowns there are. -/
structure Mem where
  u : ℕ
  a : Array Form

/-- What a number lost becomes one more unknown. -/
def fresh (u : ℕ) (f : Form) : Form := ⟨f.c, f.g ++ (List.replicate (u - f.g.length) 0 ++ [f.r]), 0, f.m⟩

def Mem.push (M : Mem) (new : Bool) (f : Form) : Mem := if new then ⟨M.u + 1, M.a.push (fresh M.u f)⟩ else ⟨M.u, M.a.push f⟩

/-- `mint i`: the loss of operation `i` becomes an unknown. It changes how good the guarantee is, and never whether it is right. -/
structure Prog where
  m : ℕ
  ops : Array Op
  next : Array ℕ
  out : List ℕ
  mint : ℕ → Bool

def copy (N : Any.Net) (mint : ℕ → Bool) : Prog := ⟨N.m, N.ops.map (Op.copy T), N.next, N.out, mint⟩

/-- `e` is what the chip of the network may round in each operation. -/
def rough (e : ℤ) (f : Form) : Form := ⟨f.c, f.g, f.r + e, f.m + e⟩

variable (e : ℤ) (P : Prog)

def nodes (x : ℕ → ℕ) (M : Mem) : ℕ → Mem
  | 0 => M
  | i + 1 =>
    let A := nodes x M i
    let f := rough e (opF D T (A.a.getD · default) x (P.ops.getD i default))
    A.push (P.mint i) f

/-- The first `j` numbers of the new memory. -/
def takes (A : Mem) : ℕ → Mem
  | 0 => ⟨A.u, #[]⟩
  | j + 1 => (takes A j).push true (A.a.getD (P.next.getD j 0) default)

/-- The `o` oldest unknowns become fewer: `g = g' C / Z` and what is left. `C` and `g'` are given by anybody: bad ones make the guarantee larger, and never wrong. -/
structure Hint where
  o : ℕ
  Z : ℤ
  C : List (List ℤ)
  g : Array (List ℤ)

def Hint.good (h : Hint) : Bool := decide (0 < h.Z) && h.C.all fun c => decide (abs1 c ≤ h.Z)

def recast (h : Hint) (i : ℕ) (f : Form) : Form :=
  let g := (List.range h.C.length).map ((h.g.getD i []).getD · 0)
  form f.c (g ++ f.g.drop h.o) (f.r + abs1 (axpy h.Z (f.g.take h.o) ((combine g h.C).map (-1 * ·))) / h.Z + 1)

def Mem.recast (M : Mem) : Option Hint → Mem
  | none => M
  | some h => if h.good then ⟨h.C.length + (M.u - h.o), M.a.mapIdx fun i f => Live.recast h i f⟩ else M

def start : Mem := ⟨0, Array.replicate P.m (form 0 [] 0)⟩

/-- **The program.** It reads the letters, and for each step gives the answers, each with its guarantee. -/
def read : List ((ℕ → ℕ) × Option Hint) → Mem → List (List (ℤ × ℤ))
  | [], _ => []
  | (x, h) :: l, M =>
    let A := nodes D T e P x M P.ops.size
    P.out.map (fun o => let f := A.a.getD o default; (f.c, f.m)) :: read l ((takes P A P.m).recast h)

/-- What a list of operations must be to be a network. It is looked at once, when the copy is made. -/
def fits (N : Any.Net) : Bool :=
  (List.range N.ops.size).all (fun i => ((N.ops.getD i (.real 0)).refs.all fun j => decide (j < N.m + i)) &&
    match N.ops.getD i (.real 0) with | .mean a => !a.isEmpty | .norm a k c _ _ => a.contains k && decide (0 < c) | _ => true) &&
  (List.range N.m).all (fun j => decide (N.next.getD j 0 < N.m + N.ops.size)) && N.out.all fun o => decide (o < N.m + N.ops.size)

end Live
