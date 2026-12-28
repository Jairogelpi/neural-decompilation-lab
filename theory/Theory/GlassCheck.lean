import Mathlib.Algebra.Order.Ring.Rat
import Mathlib.Algebra.Order.Group.Abs
import Mathlib.Algebra.Order.Ring.Abs

/-! The part of `Glass.lean` that runs: the numbers of a glass network, and the check. -/

namespace Glass

/-- `c₀ + c₁ p + c₂ q + c₃ p q + c₄ p² + c₅ q²` -/
structure Quad where
  (c0 c1 c2 c3 c4 c5 : ℚ)
  deriving Inhabited

def Quad.size (k : Quad) : ℚ := |k.c0| + |k.c1| + |k.c2| + |k.c3| + |k.c4| + |k.c5|
/-- How far two quadratics can be, if their points are within `ep`, `eq`. -/
def Quad.far (k l : Quad) (ep eq : ℚ) : ℚ :=
  |k.c0 - l.c0| + |k.c1 - l.c1| + |k.c2 - l.c2| + |k.c3 - l.c3| + |k.c4 - l.c4| + |k.c5 - l.c5|
    + (|l.c1| + |l.c3| + 2 * |l.c4|) * ep + (|l.c2| + |l.c3| + 2 * |l.c5|) * eq

/-- A unit: two wires (0 is the input, `2 k + 1` the new number of unit `k`, `2 k + 2` its old one), their weights, and its two quadratics. -/
structure Piece where
  (p q : ℕ)
  (wp wq : ℚ)
  (a b : Quad)
  deriving Inhabited

structure Net where
  ρ : ℚ
  units : Array Piece
  c : Array ℚ
  d : ℚ

variable (N P : Net)

def Net.piece (N : Net) (i : ℕ) : Piece := N.units.getD i default

/-! ## The check -/

def wire (E : Array ℚ) (i j : ℕ) : ℚ := if j = 0 then 0 else if (j - 1) / 2 < i then E.getD ((j - 1) / 2) 0 else 0
/-- How far two wires can be, with their weights. -/
def apart (E : Array ℚ) (i s s' : ℕ) (w w' : ℚ) : ℚ := if s = s' then |w - w'| + |w'| * wire E i s else |w| + |w'|

def okPiece (ρ : ℚ) (E : Array ℚ) (i : ℕ) (u v : Piece) : Bool :=
  let e := E.getD i 0
  let ep := apart E i u.p v.p u.wp v.wp
  let eq := apart E i u.q v.q u.wq v.wq
  let da := ρ * u.a.far v.a ep eq
  let db := u.b.far v.b ep eq
  decide (|u.wp| ≤ 1) && decide (|v.wp| ≤ 1) && decide (|u.wq| ≤ 1) && decide (|v.wq| ≤ 1)
    && (decide (2 ≤ e) || (decide (db ≤ e) && decide (2 * da ≤ (1 - ρ * min 1 u.a.size) * (e - db))))

def total (f : ℕ → ℚ) : ℕ → ℚ
  | 0 => 0
  | n + 1 => total f n + f n

def check (E : Array ℚ) (eps : ℚ) : Bool :=
  decide (0 ≤ N.ρ) && decide (N.ρ ≤ 1) && decide (N.ρ = P.ρ) && decide (N.units.size = P.units.size)
    && (List.range N.units.size).all (fun i => okPiece N.ρ E i (N.piece i) (P.piece i))
    && decide (total (fun i => |N.c.getD i 0 - P.c.getD i 0| + |P.c.getD i 0| * E.getD i 0) N.units.size + |N.d - P.d| ≤ eps)

end Glass
