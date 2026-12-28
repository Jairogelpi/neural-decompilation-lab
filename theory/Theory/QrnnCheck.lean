import Mathlib.Algebra.Order.Ring.Rat
import Mathlib.Algebra.Order.Group.Abs
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Data.Rat.Floor

/-! The part of `Qrnn.lean` that runs: the numbers of a quasi-recurrent network of letters with two layers, and the check. -/

namespace Qrnn

/-- `K` letters, `m` units in each layer. Rows of a layer: the `m` drives, then the `m` gates. Columns of the first layer: the letter now, then the one
before; of the second: the new numbers of the first layer, then the old ones. The answer reads the `2 m` units. -/
structure Net where
  K : ℕ
  m : ℕ
  w1 : Array ℚ
  b1 : Array ℚ
  w2 : Array ℚ
  b2 : Array ℚ
  wo : Array ℚ
  bo : Array ℚ

variable (N P : Net) (E : Array ℚ) (eps : ℚ)

def Net.W1 (r c : ℕ) : ℚ := N.w1.getD (r * (2 * N.K) + c) 0
def Net.B1 (r : ℕ) : ℚ := N.b1.getD r 0
def Net.W2 (r j : ℕ) : ℚ := N.w2.getD (r * (2 * N.m) + j) 0
def Net.B2 (r : ℕ) : ℚ := N.b2.getD r 0
def Net.WO (c j : ℕ) : ℚ := N.wo.getD (c * (2 * N.m) + j) 0
def Net.BO (c : ℕ) : ℚ := N.bo.getD c 0

def tot (f : ℕ → ℚ) : ℕ → ℚ
  | 0 => 0
  | k + 1 => tot f k + f k

def mx (f : ℕ → ℚ) : ℕ → ℚ
  | 0 => 0
  | k + 1 => max (mx f k) (f k)

/-- A number over `e`. -/
def e9 : ℚ := 27182818286 / 10 ^ 10
/-- A number over `exp M`. -/
def up (M : ℚ) : ℚ := if M ≤ 0 then 1 else e9 ^ ⌈M⌉₊

def Ev (i : ℕ) : ℚ := E.getD i 0

/-- How far a row of the first layer can go. -/
def d1 (r : ℕ) : ℚ := mx (fun c => |N.W1 r c - P.W1 r c|) N.K + mx (fun c => |N.W1 r (N.K + c) - P.W1 r (N.K + c)|) N.K + |N.B1 r - P.B1 r|
/-- The most a row of the first layer can be. -/
def M1 (r : ℕ) : ℚ := mx (fun c => N.W1 r c) N.K + mx (fun c => N.W1 r (N.K + c)) N.K + N.B1 r
def d2 (r : ℕ) : ℚ :=
  tot (fun j => |P.W2 r j| * Ev E j) N.m + tot (fun j => |P.W2 r (N.m + j)| * Ev E j) N.m
    + tot (fun j => |N.W2 r j - P.W2 r j|) N.m + tot (fun j => |N.W2 r (N.m + j) - P.W2 r (N.m + j)|) N.m + |N.B2 r - P.B2 r|
def M2 (r : ℕ) : ℚ := tot (fun j => |N.W2 r j|) N.m + tot (fun j => |N.W2 r (N.m + j)|) N.m + N.B2 r
def dO (c : ℕ) : ℚ := tot (fun j => |P.WO c j| * Ev E j) (2 * N.m) + tot (fun j => |N.WO c j - P.WO c j|) (2 * N.m) + |N.BO c - P.BO c|

def check : Bool :=
  N.K == P.K && N.m == P.m && (List.range (2 * N.m)).all (fun i => decide (0 ≤ Ev E i)) &&
  (List.range N.m).all (fun k => decide (d1 N P k + d1 N P (N.m + k) / 2 * (1 + up (M1 N (N.m + k))) ≤ Ev E k)) &&
  (List.range N.m).all (fun k => decide (d2 N P E k + d2 N P E (N.m + k) / 2 * (1 + up (M2 N (N.m + k))) ≤ Ev E (N.m + k))) &&
  (List.range N.K).all (fun c => decide (dO N P E c ≤ eps))

end Qrnn
