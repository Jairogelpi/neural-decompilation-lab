import Theory.OpenCheck

/-! The part of `Any.lean` that runs: a network as a list of operations, with or without memory, and the check of a copy. -/

namespace Any

/-- One operation. The numbers `i j …` are nodes that come before. -/
inductive Op
  /-- number `t` of the input, in [-1, 1] -/
  | real (t : ℕ)
  /-- what the table says of letter `t` of the input -/
  | look (t : ℕ) (w : List ℚ)
  /-- a weighted sum, and a number more -/
  | lin (a : List (ℕ × ℚ)) (b : ℚ)
  | mul (i j : ℕ)
  | relu (i : ℕ)
  | tanh (i : ℕ)
  | sig (i : ℕ)
  /-- a gate: `σ(g) o + (1 - σ(g)) d` -/
  | mix (g o d : ℕ)
  /-- the cell of an LSTM: `σ(f) c + σ(i) g` -/
  | cell (f i c g : ℕ)
  /-- attention: the mean of the second ones, with the softmax of the first ones -/
  | mean (a : List (ℕ × ℕ))
  /-- `k` over the root of `c` and the mean of the squares of `a`. `s` is under the root of `c`, and `q` over the root of the length of `a` -/
  | norm (a : List ℕ) (k : ℕ) (c s q : ℚ)
deriving DecidableEq

def Op.refs : Op → List ℕ
  | .real _ => []
  | .look _ _ => []
  | .lin a _ => a.map Prod.fst
  | .mul i j => [i, j]
  | .relu i => [i]
  | .tanh i => [i]
  | .sig i => [i]
  | .mix g o d => [g, o, d]
  | .cell f i c g => [f, i, c, g]
  | .mean a => a.map Prod.fst ++ a.map Prod.snd
  | .norm a k _ _ _ => k :: a

/-- The first `m` nodes are the memory; node `m + i` is operation `i`. After a step, number `j` of the memory is node `next j`. -/
structure Net where
  m : ℕ
  ops : Array Op
  next : Array ℕ
  out : List ℕ

variable (E B η : ℕ → ℚ)

def linE : List (ℕ × ℚ) → List (ℕ × ℚ) → ℚ
  | p :: l, q :: l' => |q.2| * E p.1 + |p.2 - q.2| * B p.1 + linE l l'
  | _, _ => 0

def linB : List (ℕ × ℚ) → ℚ
  | [] => 0
  | p :: l => |p.2| * B p.1 + linB l

def top (f : ℕ → ℚ) : List ℕ → ℚ
  | [] => 0
  | i :: l => max (f i) (top f l)

/-- What a rounding costs in a gate that keeps it: only here it matters how open a gate is. -/
def keep (n g : ℕ) : ℚ := if η n = 0 then 0 else η n * (1 + Qrnn.up (B g))

/-- Node `n` of the network and of the copy: from bounds of the nodes before, `E n` for how far they are and `B n` for how large they are. `η n` is what the chip may err in it. -/
def ok (n : ℕ) : Op → Op → Bool
  | .real t, .real t' => t == t' && decide (η n ≤ E n) && decide (1 + η n ≤ B n)
  | .look t w, .look t' w' => t == t' && w.length == w'.length && decide (η n ≤ E n) && decide (η n ≤ B n) &&
      (w.zip w').all fun p => decide (|p.1 - p.2| + η n ≤ E n) && decide (|p.1| ≤ B n) && decide (|p.2| + η n ≤ B n)
  | .lin a b, .lin a' b' => a.map Prod.fst == a'.map Prod.fst && decide (linE E B a a' + |b - b'| + η n ≤ E n) &&
      decide (linB B a + |b| ≤ B n) && decide (linB B a' + |b'| + η n ≤ B n)
  | .mul i j, .mul i' j' => i == i' && j == j' && decide (E i * B j + B i * E j + η n ≤ E n) && decide (B i * B j + η n ≤ B n)
  | .relu i, .relu i' => i == i' && decide (E i + η n ≤ E n) && decide (B i + η n ≤ B n)
  | .tanh i, .tanh i' => i == i' && decide (E i + η n ≤ E n) && decide (1 + η n ≤ B n)
  | .sig i, .sig i' => i == i' && decide (E i / 4 + η n ≤ E n) && decide (1 + η n ≤ B n)
  | .mix g o d, .mix g' o' d' => g == g' && o == o' && d == d' && decide (E g ≤ 1) &&
      -- the first is for a loop, where the rounding must not pile up; the second for a window, where it can
      (decide (E o ≤ E n) && decide (B o ≤ B n) && decide (E d + Qrnn.kap (E g) * (B o + B d) + keep B η n g ≤ E n) && decide (B d + keep B η n g ≤ B n) ||
        decide (max (E o) (E d + Qrnn.kap (E g) * (B o + B d)) + η n ≤ E n) && decide (max (B o) (B d) + η n ≤ B n))
  | .cell f i c g, .cell f' i' c' g' => f == f' && i == i' && c == c' && g == g' && decide (E f ≤ 1) && decide (E i ≤ 1) && decide (E c ≤ E n) && decide (B c ≤ B n) &&
      decide (Qrnn.kap (E f) * B c + (1 + Qrnn.up (B f)) * (E g + Qrnn.kap (E i) * B g + η n) ≤ E n) && decide ((1 + Qrnn.up (B f)) * (B g + η n) ≤ B n)
  | .mean a, .mean a' => a == a' && !a.isEmpty && decide (2 * top E (a.map Prod.fst) ≤ 1) &&
      decide (top E (a.map Prod.snd) + Qrnn.kap (2 * top E (a.map Prod.fst)) * top B (a.map Prod.snd) + η n ≤ E n) && decide (top B (a.map Prod.snd) + η n ≤ B n)
  | .norm a k c s q, .norm a' k' c' s' q' => a == a' && k == k' && c == c' && s == s' && q == q' && a.contains k && decide (0 < s) && decide (s * s ≤ c) && decide (0 ≤ q) &&
      decide ((a.length : ℚ) ≤ q * q) && decide ((E k + q * top E a) / s + η n ≤ E n) && decide (q + η n ≤ B n)
  | _, _ => false

/-- One look at each node, then the memory must come back inside its own bounds. -/
def check (N P : Net) (eps : ℚ) : Bool :=
  N.m == P.m && N.ops.size == P.ops.size && N.next == P.next && N.out == P.out &&
  (List.range (N.m + N.ops.size)).all (fun i => decide (0 ≤ E i) && decide (0 ≤ B i) && decide (0 ≤ η i)) &&
  (List.range N.ops.size).all (fun i => ((N.ops.getD i (.real 0)).refs.all fun j => decide (j < N.m + i)) && ok E B η (N.m + i) (N.ops.getD i (.real 0)) (P.ops.getD i (.real 0))) &&
  (List.range N.m).all (fun j => decide (N.next.getD j 0 < N.m + N.ops.size) && decide (E (N.next.getD j 0) ≤ E j) && decide (B (N.next.getD j 0) ≤ B j)) &&
  N.out.all (fun o => decide (o < N.m + N.ops.size) && decide (E o ≤ eps))

end Any
