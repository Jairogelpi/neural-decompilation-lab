import Theory.Decompile
import Theory.Linear

/-!
# A checker for ordinary networks, that are not touched

The memories that a network can reach are covered with small cells, kept as the bits of one large whole number. For each cell and each piece of the
input: where the network can go is covered too, and the program that reads the memory (`Linear.lean`) stays as near as it says.
Nothing is asked of the memory that the program does not read. The search is not trusted.
-/

namespace Decompile

/-- What the search gives. `a`, `num`: half of a cell and number of cells on each axis. `marks`: the cells, as bits. `read`: what the program reads
of the memory. `turns`: the axes along which a box that does not pass is cut in two, in order. `next`, `out`: the program, with terms on `(1, x, x², x³, z₀, z₁, ...)`: linear in `z` if each term has one `z` at most. -/
structure Map where
  a : List ℤ
  num : List ℕ
  marks : ℕ
  read : List (List Term)
  next : List (List Term)
  out : List Term
  ρ : List ℤ
  pieces : ℕ
  half : ℤ
  turns : List ℕ
  Q : ℕ
  eps : ℤ

/-- What the terms of the program can use. -/
def tools (z : ℕ → ℝ) (x : ℝ) : ℕ → ℝ
  | 0 => 1
  | 1 => x
  | 2 => x ^ 2
  | 3 => x ^ 3
  | i + 4 => z i

noncomputable def Map.Φ (D : ℕ) (k : Map) (h : ℕ → ℝ) : ℕ → ℝ := fun j => sum (k.read.getD j []) (vars h 0) / D
noncomputable def Map.step (D : ℕ) (k : Map) (z : ℕ → ℝ) (x : ℝ) : ℕ → ℝ := fun j => sum (k.next.getD j []) (tools z x) / D
noncomputable def Map.answer (D : ℕ) (k : Map) (z : ℕ → ℝ) (x : ℝ) : ℝ := sum k.out (tools z x) / D

/-- The middle of the cell `i` of an axis. -/
def mid (a : ℤ) (n i : ℕ) : ℤ := a * (2 * (i : ℤ) + 1 - n)

def flat : List ℕ → List ℕ → ℕ
  | n :: ns, i :: is => i + n * flat ns is
  | _, _ => 0

def unflat : List ℕ → ℕ → List ℕ
  | [], _ => []
  | n :: ns, t => t % n :: unflat ns (t / n)

/-- The memories in some marked cell. -/
def Map.cells (D : ℕ) (k : Map) : Set (ℕ → ℝ) :=
  {h | ∃ is : List ℕ, is.length = k.num.length ∧ (∀ i < k.num.length, is.getD i 0 < k.num.getD i 0 ∧
    |D * h i - mid (k.a.getD i 0) (k.num.getD i 0) (is.getD i 0)| ≤ k.a.getD i 0) ∧ k.marks.testBit (flat k.num is) = true}

/-- The states of the program that count as near the memory `h`. -/
def Map.around (D : ℕ) (k : Map) (h : ℕ → ℝ) : Set (ℕ → ℝ) := {z | ∀ j < k.read.length, |D * (z j - k.Φ D h j)| ≤ k.ρ.getD j 0}

/-- All the cells of a block are marked. -/
def covered (marks : ℕ) : List ℕ → List (ℕ × ℕ) → ℕ → ℕ → Bool
  | n :: ns, (l, h) :: rs, mul, off => (List.range (h + 1 - l)).all fun j => covered marks ns rs (mul * n) (off + mul * (l + j))
  | _, _, _, off => marks.testBit off

section Box

variable (n : Net) (k : Map) (c a : List ℤ) (cx hx : ℤ)

def xF : AF := sym cx 0 hx                                                                             -- D x
def hF : List AF := (List.range k.num.length).map fun i => sym (c.getD i 0) (1 + i) (a.getD i 0)       -- D h
/-- The units: Q D² relu(...) -/
def uF : List AF := (List.range n.W.length).map fun j =>
  (((dotA (n.W.getD j []) (hF k c a)).add ((xF cx hx).scale (n.X.getD j 0))).add (.const (n.b.getD j 0 * n.D))).relu k.Q
/-- The next memory: Q D³ h' -/
def hF' : List AF := let u := uF n k c a cx hx; (List.range k.num.length).map fun i => (dotA (n.V.getD i []) u).add (.const (n.o.getD i 0 * (k.Q * (n.D : ℤ) ^ 2)))
/-- The state of the program: what it reads, and its error. D³ z -/
def zF : List AF := (List.range k.read.length).map fun j =>
  (sumA (k.read.getD j []) (.const n.D :: .const 0 :: hF k c a)).add (sym 0 (1 + k.num.length + j) (k.ρ.getD j 0 * (n.D : ℤ) ^ 2))
/-- D³ (1, x, x², x³, z) -/
def tF : List AF :=
  let x := xF cx hx; let x2 := x.mul x
  .const ((n.D : ℤ) ^ 3) :: x.scale ((n.D : ℤ) ^ 2) :: x2.scale n.D :: x2.mul x :: zF n k c a

/-- The cells of an axis where it can go, and if all are inside. -/
def side (S a : ℤ) (m : ℕ) (f : AF) : Bool × (ℕ × ℕ) :=
  let w := norm1 f.g + f.r
  let l := f.c - w + m * a * S
  let h := f.c + w + m * a * S
  (0 ≤ l && h < 2 * a * S * m, ((l / (2 * a * S)).toNat, (h / (2 * a * S)).toNat))

/-- One box of memories and one piece of the input. -/
def box' : Bool :=
  let h' := hF' n k c a cx hx
  let t := tF n k c a cx hx
  let sides := (List.range k.num.length).map fun i => side (k.Q * (n.D : ℤ) ^ 2) (k.a.getD i 0) (k.num.getD i 0) (at' h' i)
  let v := AF.const (k.Q * (n.D : ℤ) ^ 3) :: .const 0 :: h'
  sides.all (·.1) && covered k.marks k.num (sides.map (·.2)) 1 0
    && (List.range k.read.length).all (fun j =>
      ((sumA (k.read.getD j []) v).add ((sumA (k.next.getD j []) t).scale (-(k.Q : ℤ) ^ 2))).most ≤ k.ρ.getD j 0 * ((k.Q : ℤ) ^ 2 * (n.D : ℤ) ^ 6))
    && ((((dotA n.c h').add (.const (n.off * (k.Q * (n.D : ℤ) ^ 3)))).scale ((n.D : ℤ) ^ 3)).add ((sumA k.out t).scale (-(k.Q : ℤ)))).most
      ≤ k.eps * (k.Q * (n.D : ℤ) ^ 6)

end Box

/-- The box passes, or it is cut in two and both halves pass. -/
def deep (n : Net) (k : Map) : List ℕ → List ℤ → List ℤ → ℤ → ℤ → Bool
  | [], c, a, cx, hx => box' n k c a cx hx
  | t :: ts, c, a, cx, hx => box' n k c a cx hx ||
    if t < k.num.length then
      let r := a.getD t 0
      let q := (r + 1) / 2
      deep n k ts (c.set t (c.getD t 0 - (r - q))) (a.set t q) cx hx && deep n k ts (c.set t (c.getD t 0 + (r - q))) (a.set t q) cx hx
    else
      let q := (hx + 1) / 2
      deep n k ts c a (cx - (hx - q)) q && deep n k ts c a (cx + (hx - q)) q

/-- The middle of a cell. -/
def Map.center (k : Map) (is : List ℕ) : List ℤ := (List.range k.num.length).map fun i => mid (k.a.getD i 0) (k.num.getD i 0) (is.getD i 0)

def form (n : Net) (k : Map) : Bool :=
  let m := k.num.length
  let v := k.read.length + 4
  0 < n.D && 0 < k.Q && k.a.length == m && n.V.length == m && k.pieces * k.half == n.D
    && k.a.all (0 < ·) && k.num.all (0 < ·) && n.W.all (·.length ≤ m) && n.V.all (·.length ≤ n.W.length) && n.c.length ≤ m
    && k.read.all (·.all fun t => t.2.1 < m + 2 && t.2.2 < m + 2) && k.next.all (·.all fun t => t.2.1 < v && t.2.2 < v)
    && k.out.all (fun t => t.2.1 < v && t.2.2 < v) && k.ρ.all (0 ≤ ·)

/-- The marked cells from `i b` to `i b + b`. -/
def Map.share (n : Net) (k : Map) (b i : ℕ) : Bool :=
  (List.range b).all fun j => !k.marks.testBit (i * b + j) || (middles k.pieces k.half).all fun cx => deep n k k.turns (k.center (unflat k.num (i * b + j))) k.a cx k.half

/-- The first memory and the first state of the program. `is`: the cell where the network begins. -/
def Map.begins (n : Net) (k : Map) (h0 z0 : List ℤ) (is : List ℕ) : Bool :=
  is.length == k.num.length && k.marks.testBit (flat k.num is)
    && (List.range k.num.length).all (fun i => is.getD i 0 < k.num.getD i 0 && |h0.getD i 0 - mid (k.a.getD i 0) (k.num.getD i 0) (is.getD i 0)| ≤ k.a.getD i 0)
    && (List.range k.read.length).all fun j =>
      (AF.add (.const (z0.getD j 0 * (n.D : ℤ) ^ 2)) ((sumA (k.read.getD j []) (.const n.D :: .const 0 :: h0.map .const)).scale (-1))).most ≤ k.ρ.getD j 0 * (n.D : ℤ) ^ 2

/-! ### What it accepts is true -/

theorem unflat_flat {ns is : List ℕ} (l : is.length = ns.length) (h : ∀ i < ns.length, is.getD i 0 < ns.getD i 0) :
    unflat ns (flat ns is) = is ∧ flat ns is < ns.prod := by
  induction ns generalizing is with
  | nil => cases is with
    | nil => simp [unflat, flat]
    | cons => simp at l
  | cons n ns ih => cases is with
    | nil => simp at l
    | cons i is =>
      have h0 : i < n := by simpa using h 0 (by simp)
      obtain ⟨a, b⟩ := ih (is := is) (by simpa using l) fun j hj => by simpa using h (j + 1) (by simpa using hj)
      have n0 : 0 < n := by omega
      simp only [unflat, flat, List.prod_cons]
      refine ⟨?_, ?_⟩
      · rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt h0, Nat.add_mul_div_left _ _ n0, Nat.div_eq_of_lt h0, zero_add, a]
      · calc i + n * flat ns is < n + n * flat ns is := by omega
          _ = n * (flat ns is + 1) := by ring
          _ ≤ n * ns.prod := Nat.mul_le_mul_left _ b

theorem covered_true {marks : ℕ} {ns : List ℕ} {rs : List (ℕ × ℕ)} {mul off : ℕ} (ok : covered marks ns rs mul off = true) (lr : rs.length = ns.length)
    {is : List ℕ} (l : is.length = ns.length) (h : ∀ i < ns.length, (rs.getD i (0, 0)).1 ≤ is.getD i 0 ∧ is.getD i 0 ≤ (rs.getD i (0, 0)).2) :
    marks.testBit (off + mul * flat ns is) = true := by
  induction ns generalizing rs mul off is with
  | nil => simpa [covered, flat] using ok
  | cons n ns ih => cases rs with
    | nil => simp at lr
    | cons r rs => cases is with
      | nil => simp at l
      | cons i is =>
        obtain ⟨lo, hi⟩ := r
        have h0 := h 0 (by simp)
        simp only [List.getD_cons_zero] at h0
        simp only [covered, List.all_eq_true, List.mem_range] at ok
        have := ih (ok (i - lo) (by omega)) (by simpa using lr) (is := is) (by simpa using l) fun j hj => by simpa using h (j + 1) (by simpa using hj)
        rw [show lo + (i - lo) = i by omega] at this
        rw [flat]; convert this using 2; ring

/-- A number between two others is in one of the cells between theirs. -/
theorem side_true {s : ℕ → ℝ} (hs : ∀ i, |s i| ≤ 1) {S a : ℤ} (S0 : 0 < S) (a0 : 0 < a) {m : ℕ} {f : AF} {v : ℝ} (e : Enc s f (S * v))
    (ok : (side S a m f).1 = true) :
    ∃ i : ℕ, (side S a m f).2.1 ≤ i ∧ i ≤ (side S a m f).2.2 ∧ i < m ∧ |v - mid a m i| ≤ a := by
  have A := abs_le.1 (abs_dot f.g hs)
  simp only [Enc, val] at e
  have e' := abs_le.1 e
  simp only [side, Bool.and_eq_true, decide_eq_true_eq] at ok ⊢
  obtain ⟨o1, o2⟩ := ok
  set l := f.c - (norm1 f.g + f.r) + m * a * S with hl
  set h := f.c + (norm1 f.g + f.r) + m * a * S with hh
  set P := 2 * a * S with hP
  have P0 : 0 < P := by positivity
  have P1 : (0 : ℝ) < P := by exact_mod_cast P0
  have lv : (l : ℝ) ≤ S * v + m * a * S := by rw [hl]; push_cast; linarith [A.1, e'.1]
  have vh : (S * v + m * a * S : ℝ) ≤ h := by rw [hh]; push_cast; linarith [A.2, e'.2]
  set j : ℤ := ⌊(S * v + m * a * S : ℝ) / P⌋ with hj
  have j1 : (j : ℝ) * P ≤ S * v + m * a * S := (le_div_iff₀ P1).1 (Int.floor_le _)
  have j2 : (S * v + m * a * S : ℝ) < (j + 1) * P := (div_lt_iff₀ P1).1 (Int.lt_floor_add_one _)
  have a1 : l / P ≤ j := by
    refine Int.le_floor.2 ((le_div_iff₀ P1).2 (le_trans ?_ lv))
    exact_mod_cast Int.ediv_mul_le l P0.ne'
  have a2 : j ≤ h / P := by
    refine (Int.le_ediv_iff_mul_le P0).2 ?_
    exact_mod_cast j1.trans vh
  have j0 : 0 ≤ j := (Int.ediv_nonneg o1 P0.le).trans a1
  have jm : j < m := by
    refine a2.trans_lt ((Int.ediv_lt_iff_lt_mul P0).2 ?_)
    rw [mul_comm]; exact o2
  refine ⟨j.toNat, by omega, by omega, by omega, ?_⟩
  have S1 : (0 : ℝ) < S := by exact_mod_cast S0
  have c : ((j.toNat : ℤ) : ℝ) = j := by rw [Int.toNat_of_nonneg j0]
  have hP' : (P : ℝ) = 2 * a * S := by rw [hP]; push_cast; ring
  rw [hP'] at j1 j2
  have t1 : (2 * j * a : ℝ) ≤ v + m * a := le_of_mul_le_mul_right (by linarith : (2 * j * a : ℝ) * S ≤ (v + m * a) * S) S1
  have t2 : (v + m * a : ℝ) < 2 * (j + 1) * a := lt_of_mul_lt_mul_right (by linarith : (v + m * a : ℝ) * S < (2 * (j + 1) * a) * S) S1.le
  rw [mid, abs_le]; push_cast at c ⊢; rw [c]
  constructor <;> linarith

theorem terms_in {l : List (List Term)} {v : ℕ} (h : ∀ x ∈ l, ∀ t ∈ x, t.2.1 < v ∧ t.2.2 < v) (i : ℕ) : ∀ t ∈ l.getD i [], t.2.1 < v ∧ t.2.2 < v := by
  intro t ht
  rcases lt_or_ge i l.length with hi | hi
  · rw [List.getD_eq_getElem _ _ hi] at ht; exact h _ (List.getElem_mem hi) t ht
  · rw [List.getD_eq_default _ _ hi] at ht; simp at ht

theorem getD_pos {α : Type*} [Zero α] [LT α] {l : List α} (h : ∀ x ∈ l, 0 < x) {i : ℕ} (hi : i < l.length) : 0 < l.getD i 0 := by
  rw [List.getD_eq_getElem _ _ hi]; exact h _ (List.getElem_mem hi)

/-- The memory `1, 0, h` with the scale `K`. -/
theorem encV_vars {s : ℕ → ℝ} {K : ℤ} {fs : List AF} {h : ℕ → ℝ} (e : EncV s fs (fun i => K * h i)) :
    EncV s (.const K :: .const 0 :: fs) (fun i => K * vars h 0 i) := by
  intro i hi
  match i with
  | 0 => simpa [at', vars] using enc_const (s := s) K
  | 1 => simpa [at', vars] using enc_zero (s := s)
  | i + 2 => simpa [at', vars] using e i (by simpa using hi)

set_option maxHeartbeats 1000000 in
/-- What is true if one box passes. -/
theorem box_true {n : Net} {k : Map} (ok : form n k = true) {c a : List ℤ} {cx hx : ℤ} (good : box' n k c a cx hx = true) {h z : ℕ → ℝ} {x : ℝ}
    (his : ∀ i < k.num.length, |n.D * h i - c.getD i 0| ≤ a.getD i 0) (hz : z ∈ k.around n.D h) (near_x : |n.D * x - cx| ≤ hx) :
    n.step h x ∈ k.cells n.D ∧ k.step n.D z x ∈ k.around n.D (n.step h x) ∧
      |n.answer (n.step h x) - k.answer n.D z x| ≤ k.eps / n.D := by
  simp only [form, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨D0, Q0⟩, la⟩, lV⟩, lx⟩, a0⟩, num0⟩, hW⟩, hV⟩, hc⟩, hread⟩, hnext⟩, hout⟩, hρ⟩ := ok
  have D1 : (0 : ℝ) < n.D := by exact_mod_cast D0
  have Q1 : (0 : ℝ) < k.Q := by exact_mod_cast Q0
  set m := k.num.length with hm
  set q := k.read.length with hq
  let s : ℕ → ℝ := fun l =>
    if l = 0 then (n.D * x - cx) / hx
    else if l ≤ m then (n.D * h (l - 1) - (c.getD (l - 1) 0 : ℤ)) / (a.getD (l - 1) 0 : ℤ)
    else if l ≤ m + q then (n.D * (z (l - 1 - m) - k.Φ n.D h (l - 1 - m))) / (k.ρ.getD (l - 1 - m) 0 : ℤ)
    else 0
  have hs : ∀ l, |s l| ≤ 1 := by
    intro l
    simp only [s]
    split_ifs with h1 h2 h3
    · exact (part near_x).1
    · exact (part (his (l - 1) (by omega))).1
    · exact (part (hz (l - 1 - m) (by omega))).1
    · simp
  have ex : Enc s (xF cx hx) (n.D * x) := enc_sym (by simpa [s] using (part near_x).2)
  have eh : EncV s (hF k c a) (fun i => (n.D : ℤ) * h i) := by
    refine encV_range fun i hi => enc_sym ?_
    have e1 : ¬ (1 + i = 0) := by omega
    have e2 : 1 + i ≤ m := by omega
    have e3 : 1 + i - 1 = i := by omega
    simp only [s, e1, e2, e3, ite_true, ite_false]
    exact (part (his i hi)).2
  have lh : (hF k c a).length = m := by simp [hF, hm]
  have ez : EncV s (zF n k c a) (fun j => n.D ^ 3 * z j) := by
    refine encV_range fun j hj => ?_
    have a0' := enc_sum hs (encV_vars eh) (l := k.read.getD j []) (fun t ht => by simp only [List.length_cons, lh]; exact terms_in hread j t ht)
    rw [sum_smul] at a0'
    have c0' : Enc s (sym 0 (1 + m + j) (k.ρ.getD j 0 * (n.D : ℤ) ^ 2)) (n.D ^ 2 * (n.D * (z j - k.Φ n.D h j))) := by
      refine enc_sym ?_
      have e1 : ¬ (1 + m + j = 0) := by omega
      have e2 : ¬ (1 + m + j ≤ m) := by omega
      have e3 : 1 + m + j ≤ m + q := by omega
      have e4 : 1 + m + j - 1 - m = j := by omega
      simp only [s, e1, e2, e3, e4, ite_true, ite_false]
      have := (part (hz j hj)).2
      push_cast at this ⊢
      linear_combination (n.D : ℝ) ^ 2 * this
    convert a0'.add c0' using 1
    rw [Map.Φ]; push_cast; field_simp; ring
  have ex2 : Enc s ((xF cx hx).mul (xF cx hx)) (n.D * x * (n.D * x)) := ex.mul hs ex
  have et : EncV s (tF n k c a cx hx) (fun i => n.D ^ 3 * tools z x i) := by
    intro i hi
    match i with
    | 0 => have := enc_const (s := s) ((n.D : ℤ) ^ 3); push_cast at this; simpa [at', tF, tools] using this
    | 1 =>
      show Enc s _ ((n.D : ℝ) ^ 3 * x)
      rw [show (n.D : ℝ) ^ 3 * x = (((n.D : ℤ) ^ 2 : ℤ) : ℝ) * (n.D * x) by push_cast; ring]
      exact ex.scale _
    | 2 =>
      show Enc s _ ((n.D : ℝ) ^ 3 * x ^ 2)
      rw [show (n.D : ℝ) ^ 3 * x ^ 2 = ((n.D : ℤ) : ℝ) * (n.D * x * (n.D * x)) by push_cast; ring]
      exact ex2.scale _
    | 3 =>
      show Enc s _ ((n.D : ℝ) ^ 3 * x ^ 3)
      rw [show (n.D : ℝ) ^ 3 * x ^ 3 = n.D * x * (n.D * x) * (n.D * x) by ring]
      exact ex2.mul hs ex
    | i + 4 => simpa [at', tF, tools] using ez i (by simpa [tF] using hi)
  have lt' : (tF n k c a cx hx).length = q + 4 := by simp [tF, zF, hq]
  have eu : EncV s (uF n k c a cx hx) (fun j => k.Q * n.D ^ 2 * n.unit h x j) := by
    refine encV_range fun j hj => ?_
    have lw : (n.W.getD j []).length ≤ m := by rw [List.getD_eq_getElem _ _ hj]; exact hW _ (List.getElem_mem _)
    have a0' := (((enc_dot eh (w := n.W.getD j []) (by rw [lh]; exact lw)).add (ex.scale (n.X.getD j 0))).add (enc_const (n.b.getD j 0 * n.D))).relu k.Q hs
    rw [dot_smul] at a0'
    have e : (k.Q : ℝ) * n.D ^ 2 * n.unit h x j = k.Q * max 0 (n.D ^ 2 * ((dot (n.W.getD j []) h + n.X.getD j 0 * x + n.b.getD j 0) / n.D)) := by
      rw [max_mul (by positivity), Net.unit]; ring
    rw [e]
    convert a0' using 3
    push_cast; field_simp
  have eh' : EncV s (hF' n k c a cx hx) (fun i => ((k.Q * (n.D : ℤ) ^ 3 : ℤ) : ℝ) * n.step h x i) := by
    refine encV_range fun i hi => ?_
    have lv : (n.V.getD i []).length ≤ n.W.length := by
      rw [List.getD_eq_getElem _ _ (by omega : i < n.V.length)]; exact hV _ (List.getElem_mem _)
    have a0' := (enc_dot eu (w := n.V.getD i []) (by simpa [uF] using lv)).add (enc_const (n.o.getD i 0 * (k.Q * (n.D : ℤ) ^ 2)))
    rw [dot_smul] at a0'
    convert a0' using 1
    rw [Net.step]; push_cast; field_simp
  have lh' : (hF' n k c a cx hx).length = m := by simp [hF', hm]
  simp only [box', Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range, List.mem_map, forall_exists_index, and_imp,
    forall_apply_eq_imp_iff₂] at good
  obtain ⟨⟨⟨g1, g2⟩, g3⟩, g4⟩ := good
  generalize hF' n k c a cx hx = H at eh' lh' g1 g2 g3 g4
  generalize tF n k c a cx hx = T at et lt' g3 g4
  refine ⟨?_, fun j hj => ?_, ?_⟩
  · -- the next cell is marked
    have S0 : 0 < (k.Q : ℤ) * (n.D : ℤ) ^ 2 := by positivity
    have pick : ∀ i, ∃ y : ℕ, i < m → (side (k.Q * (n.D : ℤ) ^ 2) (k.a.getD i 0) (k.num.getD i 0) (at' H i)).2.1 ≤ y ∧
        y ≤ (side (k.Q * (n.D : ℤ) ^ 2) (k.a.getD i 0) (k.num.getD i 0) (at' H i)).2.2 ∧ y < k.num.getD i 0 ∧
        |n.D * n.step h x i - mid (k.a.getD i 0) (k.num.getD i 0) y| ≤ k.a.getD i 0 := by
      intro i
      by_cases hi : i < m
      · have e := eh' i (by omega)
        have e' : ((k.Q * (n.D : ℤ) ^ 3 : ℤ) : ℝ) * n.step h x i = ((k.Q * (n.D : ℤ) ^ 2 : ℤ) : ℝ) * (n.D * n.step h x i) := by push_cast; ring
        simp only [e'] at e
        obtain ⟨y, c1, c2, c3, c4⟩ := side_true hs S0 (getD_pos a0 (by omega)) e (g1 i hi)
        exact ⟨y, fun _ => ⟨c1, c2, c3, c4⟩⟩
      · exact ⟨0, fun h => absurd h hi⟩
    choose y hcc using pick
    have gc : ∀ i < m, ((List.range m).map y).getD i 0 = y i := fun i hi => by simp [List.getD, hi]
    refine ⟨(List.range m).map y, by simp [hm], fun i hi => ?_, ?_⟩
    · rw [gc i hi]; exact (hcc i hi).2.2
    · have := covered_true g2 (by simp [hm]) (is := (List.range m).map y) (by simp [hm]) fun i hi => by
        have e : ((List.map (fun i => side (k.Q * (n.D : ℤ) ^ 2) (k.a.getD i 0) (k.num.getD i 0) (at' H i)) (List.range m)).map (·.2)).getD i (0, 0) =
            (side (k.Q * (n.D : ℤ) ^ 2) (k.a.getD i 0) (k.num.getD i 0) (at' H i)).2 := by
          rw [List.getD_eq_getElem _ _ (by simpa using hi)]; simp
        rw [gc i hi, e]
        exact ⟨(hcc i hi).1, (hcc i hi).2.1⟩
      simpa using this
  · -- the program is still near what it would read
    have a0' := enc_sum hs (encV_vars eh') (l := k.read.getD j []) (fun t ht => by simp only [List.length_cons, lh']; exact terms_in hread j t ht)
    have b' := (enc_sum hs et (l := k.next.getD j []) (fun t ht => by rw [lt']; exact terms_in hnext j t ht)).scale (-(k.Q : ℤ) ^ 2)
    rw [sum_smul] at a0' b'
    have c' := ((a0'.add b').most hs).trans (Int.cast_le.2 (g3 j hj))
    push_cast at c'
    have e : ((k.Q : ℝ) * n.D ^ 3) ^ 2 * sum (k.read.getD j []) (vars (n.step h x) 0) + -(k.Q : ℝ) ^ 2 * ((n.D ^ 3) ^ 2 * sum (k.next.getD j []) (tools z x)) =
        -((k.Q ^ 2 * n.D ^ 6) * (n.D * (k.step n.D z x j - k.Φ n.D (n.step h x) j))) := by
      rw [Map.step, Map.Φ]; field_simp; ring
    rw [e, abs_neg, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < k.Q ^ 2 * n.D ^ 6), mul_comm] at c'
    exact le_of_mul_le_mul_right c' (by positivity)
  · have a0' := (((enc_dot eh' (w := n.c) (by omega)).add (enc_const (n.off * (k.Q * (n.D : ℤ) ^ 3)))).scale ((n.D : ℤ) ^ 3))
    have b' := (enc_sum hs et (l := k.out) (fun t ht => by rw [lt']; exact hout t ht)).scale (-(k.Q : ℤ))
    rw [dot_smul] at a0'
    rw [sum_smul] at b'
    have c' := ((a0'.add b').most hs).trans (Int.cast_le.2 g4)
    push_cast at c'
    have e : (n.D : ℝ) ^ 3 * (k.Q * n.D ^ 3 * dot n.c (n.step h x) + n.off * (k.Q * n.D ^ 3)) + -(k.Q : ℝ) * ((n.D ^ 3) ^ 2 * sum k.out (tools z x)) =
        (k.Q * n.D ^ 6) * (n.D * (n.answer (n.step h x) - k.answer n.D z x)) := by
      rw [Net.answer, Map.answer]; field_simp; ring
    rw [e, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < k.Q * n.D ^ 6), mul_comm] at c'
    have c' := le_of_mul_le_mul_right c' (by positivity)
    rw [abs_mul, abs_of_pos D1, mul_comm] at c'
    exact (le_div_iff₀ D1).2 c'

theorem set_getD (l : List ℤ) (t i : ℕ) (v : ℤ) (ht : t < l.length) : (l.set t v).getD i 0 = if i = t then v else l.getD i 0 := by
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_set]
  by_cases e : t = i
  · subst e; rw [if_pos rfl, if_pos rfl, if_pos ht]; rfl
  · rw [if_neg e, if_neg (Ne.symm e)]

/-- One of the two halves. -/
theorem halves {v : ℝ} {c r : ℤ} (h : |v - c| ≤ r) :
    |v - (c - (r - (r + 1) / 2) : ℤ)| ≤ ((r + 1) / 2 : ℤ) ∨ |v - (c + (r - (r + 1) / 2) : ℤ)| ≤ ((r + 1) / 2 : ℤ) := by
  have e : ((r : ℤ) : ℝ) ≤ 2 * ((r + 1) / 2 : ℤ) := by exact_mod_cast (by omega : r ≤ 2 * ((r + 1) / 2))
  obtain ⟨h1, h2⟩ := abs_le.1 h
  rcases le_total v c with s | s
  · left; rw [abs_le]; push_cast at *; constructor <;> linarith
  · right; rw [abs_le]; push_cast at *; constructor <;> linarith

theorem deep_true {n : Net} {k : Map} (ok : form n k = true) {h z : ℕ → ℝ} {x : ℝ} (hz : z ∈ k.around n.D h) {ts : List ℕ} {c a : List ℤ} {cx hx : ℤ}
    (good : deep n k ts c a cx hx = true) (lc : c.length = k.num.length) (la : a.length = k.num.length)
    (his : ∀ i < k.num.length, |n.D * h i - c.getD i 0| ≤ a.getD i 0) (near_x : |n.D * x - cx| ≤ hx) :
    n.step h x ∈ k.cells n.D ∧ k.step n.D z x ∈ k.around n.D (n.step h x) ∧
      |n.answer (n.step h x) - k.answer n.D z x| ≤ k.eps / n.D := by
  induction ts generalizing c a cx hx with
  | nil => exact box_true ok good his hz near_x
  | cons t ts ih =>
    simp only [deep, Bool.or_eq_true] at good
    rcases good with g | g
    · exact box_true ok g his hz near_x
    · split_ifs at g with ht
      · rw [Bool.and_eq_true] at g
        rcases halves (his t ht) with s | s
        · refine ih g.1 (by simpa using lc) (by simpa using la) (fun i hi => ?_) near_x
          rw [set_getD _ _ _ _ (by omega), set_getD _ _ _ _ (by omega)]
          split_ifs with e
          · subst e; exact s
          · exact his i hi
        · refine ih g.2 (by simpa using lc) (by simpa using la) (fun i hi => ?_) near_x
          rw [set_getD _ _ _ _ (by omega), set_getD _ _ _ _ (by omega)]
          split_ifs with e
          · subst e; exact s
          · exact his i hi
      · rw [Bool.and_eq_true] at g
        rcases halves near_x with s | s
        · exact ih g.1 lc la his s
        · exact ih g.2 lc la his s

/-- **What the checker accepts is true of the network**, for every stream and every change between memories that it can reach. -/
theorem reach_sound {n : Net} {k : Map} (ok : form n k = true) (N b : ℕ) (all : k.num.prod ≤ N * b) (sh : ∀ i < N, k.share n b i = true) :
    Reading n.step n.answer (k.step n.D) (k.answer n.D) (k.Φ n.D) {x : ℝ | |x| ≤ 1} (k.cells n.D) (k.around n.D) (k.eps / n.D) := by
  have key : ∀ h ∈ k.cells n.D, ∀ z ∈ k.around n.D h, ∀ x ∈ {x : ℝ | |x| ≤ 1}, n.step h x ∈ k.cells n.D ∧ k.step n.D z x ∈ k.around n.D (n.step h x) ∧
      |n.answer (n.step h x) - k.answer n.D z x| ≤ k.eps / n.D := by
    have ok' := ok
    simp only [form, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true] at ok'
    obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨D0, _⟩, la⟩, _⟩, lx⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩ := ok'
    have D1 : (0 : ℝ) < n.D := by exact_mod_cast D0
    rintro h ⟨is, lis, his, bit⟩ z hz x hx
    have lx' : (k.pieces : ℝ) * k.half = n.D := by exact_mod_cast lx
    have P0 : 0 < k.pieces := by
      rcases Nat.eq_zero_or_pos k.pieces with e | e
      · rw [e] at lx'; simp at lx'; exact absurd lx'.symm D1.ne'
      · exact e
    obtain ⟨cx, hcx, near_x⟩ := middle (N := k.pieces) (a := k.half) P0 (t := n.D * x) (by
      rw [lx', abs_mul, abs_of_pos D1]; exact mul_le_of_le_one_right D1.le hx)
    -- this cell was looked at
    have good : deep n k k.turns (k.center is) k.a cx k.half = true := by
      obtain ⟨u1, u2⟩ := unflat_flat lis fun i hi => (his i hi).1
      have b0 : 0 < b := Nat.pos_of_ne_zero fun e => by subst e; omega
      have hi : flat k.num is / b < N := (Nat.div_lt_iff_lt_mul b0).2 (u2.trans_le all)
      have := sh _ hi
      simp only [Map.share, List.all_eq_true, List.mem_range, Bool.or_eq_true, Bool.not_eq_true'] at this
      have r := this (flat k.num is % b) (Nat.mod_lt _ b0)
      rw [Nat.div_add_mod', u1] at r
      rcases r with r | r
      · rw [bit] at r; exact absurd r (by simp)
      · exact r cx hcx
    refine deep_true ok hz good (by simp [Map.center]) la (fun i hi => ?_) near_x
    have e : (k.center is).getD i 0 = mid (k.a.getD i 0) (k.num.getD i 0) (is.getD i 0) := by
      rw [Map.center, List.getD_eq_getElem _ _ (by simpa using hi)]; simp
    rw [e]; exact (his i hi).2
  have hρ : ∀ r ∈ k.ρ, 0 ≤ r := by
    simp only [form, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at ok
    exact ok.2
  refine ⟨fun h hh x hx => ?_, fun h _ j hj => ?_, fun h hh z hz x hx => (key h hh z hz x hx).2.1, fun h hh z hz x hx => (key h hh z hz x hx).2.2⟩
  · refine (key h hh (k.Φ n.D h) (fun j hj => ?_) x hx).1
    rw [sub_self, mul_zero, abs_zero, List.getD_eq_getElem?_getD]
    rcases e : k.ρ[j]? with _ | r
    · simp
    · simpa [e] using hρ r (List.mem_of_getElem? e)
  · rw [sub_self, mul_zero, abs_zero, List.getD_eq_getElem?_getD]
    rcases e : k.ρ[j]? with _ | r
    · simp
    · simpa [e] using hρ r (List.mem_of_getElem? e)

theorem begins_true {n : Net} {k : Map} {h0 z0 : List ℤ} {is : List ℕ} (ok : form n k = true) (lh : h0.length = k.num.length) (st : k.begins n h0 z0 is = true) :
    point n.D h0 ∈ k.cells n.D ∧ point n.D z0 ∈ k.around n.D (point n.D h0) := by
  simp only [form, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨D0, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, hread⟩, _⟩, _⟩, _⟩ := ok
  have D1 : (0 : ℝ) < n.D := by exact_mod_cast D0
  simp only [Map.begins, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true, List.mem_range] at st
  obtain ⟨⟨⟨l, bit⟩, cells⟩, near⟩ := st
  have up : ∀ (a : List ℤ) (i : ℕ), (n.D : ℝ) * point n.D a i = (a.getD i 0 : ℤ) := fun a i => by simp only [point]; field_simp
  refine ⟨⟨is, l, fun i hi => ⟨(cells i hi).1, ?_⟩, bit⟩, fun j hj => ?_⟩
  · rw [up]; exact_mod_cast (cells i hi).2
  · let s : ℕ → ℝ := fun _ => 0
    have hs : ∀ i, |s i| ≤ 1 := fun i => by simp [s]
    have eh : EncV s (h0.map .const) (fun i => (n.D : ℤ) * point n.D h0 i) := by
      intro i hi
      have hi' : i < h0.length := by simpa using hi
      have := enc_const (s := s) (h0.getD i 0)
      show Enc s _ (((n.D : ℤ) : ℝ) * point n.D h0 i)
      rw [show (((n.D : ℤ) : ℝ) * point n.D h0 i) = (h0.getD i 0 : ℤ) by simpa using up h0 i]
      simpa [at', List.getD, hi'] using this
    have a := (enc_sum hs (encV_vars eh) (l := k.read.getD j []) (fun t ht => by simp only [List.length_cons, List.length_map, lh]; exact terms_in hread j t ht)).scale (-1)
    rw [sum_smul] at a
    have c := (((enc_const (s := s) (z0.getD j 0 * (n.D : ℤ) ^ 2)).add a).most hs).trans (Int.cast_le.2 (near j hj))
    push_cast at c
    have e : (z0.getD j 0 : ℝ) * n.D ^ 2 + -1 * (n.D ^ 2 * sum (k.read.getD j []) (vars (point n.D h0) 0)) =
        n.D ^ 2 * (n.D * (point n.D z0 j - k.Φ n.D (point n.D h0) j)) := by
      rw [Map.Φ, point]; field_simp; ring
    rw [e, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < n.D ^ 2), mul_comm] at c
    exact le_of_mul_le_mul_right c (by positivity)

/-- All together, for one ordinary network, as it was trained: every stream, and any number of changes between memories that it can reach. -/
theorem read_as_program {n : Net} {k : Map} {h0 z0 : List ℤ} {is : List ℕ} (ok : form n k = true) (N b : ℕ) (all : k.num.prod ≤ N * b)
    (sh : ∀ i < N, k.share n b i = true) (lh : h0.length = k.num.length) (st : k.begins n h0 z0 is = true) (l : List (Move ℝ (ℕ → ℝ)))
    (fair : Fair n.step (k.step n.D) (k.Φ n.D) {x : ℝ | |x| ≤ 1} (k.cells n.D) (k.around n.D) (point n.D h0, point n.D z0) l) (x : ℝ) (hx : |x| ≤ 1) :
    let now := l.foldl (move n.step (k.step n.D) (k.Φ n.D)) (point n.D h0, point n.D z0)
    |n.answer (n.step now.1 x) - k.answer n.D now.2 x| ≤ k.eps / n.D :=
  (reach_sound ok N b all sh).every_move (s := (point n.D h0, point n.D z0)) l (begins_true ok lh st).1 (begins_true ok lh st).2 fair hx

end Decompile

#print axioms Decompile.reach_sound
#print axioms Decompile.read_as_program
