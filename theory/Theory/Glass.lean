import Theory.GlassCheck
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Glass networks: a proof that costs one look at each unit

A glass network is a cascade of units. Each keeps one number in [-1, 1] and reads two wires (the input, or the new or the old
number of a unit before it):

  `z' = a z + (1 - |a|) b`,  `a = ρ clip (quadratic p q)`,  `b = clip (quadratic p q)`,  `ρ < 1`.

`sound`: two such networks (the trained one and a shorter one, its program) get the same stream, and the same changes in the memory of any units at any
moments. If one inequality with fractions holds in each unit (`check`), then **for every stream of every length and every list of changes**, unit `i` of
one is within `E i` of unit `i` of the other, and the answers are within `eps`. The work is (units) × (a constant): neither the size of the memory nor
the length of the stream is in an exponent.
-/

namespace Glass

noncomputable def clip (v : ℝ) : ℝ := max (-1) (min 1 v)

theorem clip_abs (v : ℝ) : |clip v| ≤ 1 := abs_le.2 ⟨le_max_left _ _, max_le (by norm_num) (min_le_left _ _)⟩
theorem clip_near (v w : ℝ) : |clip v - clip w| ≤ |v - w| := by
  refine (abs_max_sub_max_le_max _ _ _ _).trans (max_le (by simp) ((abs_min_sub_min_le_max _ _ _ _).trans (max_le (by simp) le_rfl)))
theorem clip_le (v : ℝ) : |clip v| ≤ |v| := by simpa [clip] using clip_near v 0

noncomputable def Quad.at (k : Quad) (p q : ℝ) : ℝ := k.c0 + k.c1 * p + k.c2 * q + k.c3 * (p * q) + k.c4 * (p * p) + k.c5 * (q * q)
theorem term_le {c x : ℝ} (h : |x| ≤ 1) : |c * x| ≤ |c| := by rw [abs_mul]; exact mul_le_of_le_one_right (abs_nonneg _) h
theorem one_mul_le {x y : ℝ} (hx : |x| ≤ 1) (hy : |y| ≤ 1) : |x * y| ≤ 1 := by rw [abs_mul]; exact (mul_le_of_le_one_right (abs_nonneg _) hy).trans hx

theorem Quad.at_le (k : Quad) {p q : ℝ} (hp : |p| ≤ 1) (hq : |q| ≤ 1) : |k.at p q| ≤ k.size := by
  have h1 := term_le (c := (k.c1 : ℝ)) hp
  have h2 := term_le (c := (k.c2 : ℝ)) hq
  have h3 := term_le (c := (k.c3 : ℝ)) (one_mul_le hp hq)
  have h4 := term_le (c := (k.c4 : ℝ)) (one_mul_le hp hp)
  have h5 := term_le (c := (k.c5 : ℝ)) (one_mul_le hq hq)
  simp only [Quad.at, Quad.size]; push_cast
  refine (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add le_rfl h1)) h2)) h3)) h4)) h5)

/-- `c x - d y`, with `x` and `y` near. -/
theorem move {c d x y e : ℝ} (hx : |x| ≤ 1) (h : |x - y| ≤ e) : |c * x - d * y| ≤ |c - d| + |d| * e := by
  have : c * x - d * y = (c - d) * x + d * (x - y) := by ring
  rw [this]
  refine (abs_add_le _ _).trans (add_le_add (term_le hx) ?_)
  rw [abs_mul]; exact mul_le_mul_of_nonneg_left h (abs_nonneg _)

theorem mul_near {p q r s e f : ℝ} (hp : |p| ≤ 1) (hs : |s| ≤ 1) (h1 : |p - r| ≤ e) (h2 : |q - s| ≤ f) : |p * q - r * s| ≤ e + f := by
  have : p * q - r * s = (p - r) * s + p * (q - s) := by ring
  rw [this]
  refine (abs_add_le _ _).trans (add_le_add ((term_le hs).trans h1) ?_)
  rw [mul_comm]; exact (term_le hp).trans h2

theorem Quad.near (k l : Quad) {p q r s : ℝ} {ep eq : ℚ} (hp : |p| ≤ 1) (hq : |q| ≤ 1) (hr : |r| ≤ 1) (hs : |s| ≤ 1)
    (h1 : |p - r| ≤ ep) (h2 : |q - s| ≤ eq) : |k.at p q - l.at r s| ≤ k.far l ep eq := by
  have t1 := move (c := (k.c1 : ℝ)) (d := l.c1) hp h1
  have t2 := move (c := (k.c2 : ℝ)) (d := l.c2) hq h2
  have t3 := move (c := (k.c3 : ℝ)) (d := l.c3) (one_mul_le hp hq) (mul_near hp hs h1 h2)
  have t4 := move (c := (k.c4 : ℝ)) (d := l.c4) (one_mul_le hp hp) (mul_near hp hr h1 h1)
  have t5 := move (c := (k.c5 : ℝ)) (d := l.c5) (one_mul_le hq hq) (mul_near hq hs h2 h2)
  have e : k.at p q - l.at r s = (k.c0 - l.c0) + (k.c1 * p - l.c1 * r) + (k.c2 * q - l.c2 * s) + (k.c3 * (p * q) - l.c3 * (r * s))
      + (k.c4 * (p * p) - l.c4 * (r * r)) + (k.c5 * (q * q) - l.c5 * (s * s)) := by simp only [Quad.at]; ring
  rw [e]
  refine ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans
    (add_le_add ((abs_add_le _ _).trans (add_le_add le_rfl t1)) t2)) t3)) t4)) t5)).trans (le_of_eq ?_)
  simp only [Quad.far]; push_cast; ring

noncomputable def Piece.next (ρ : ℚ) (u : Piece) (val : ℕ → ℝ) (z : ℝ) : ℝ :=
  let p := u.wp * val u.p
  let q := u.wq * val u.q
  let a := ρ * clip (u.a.at p q)
  a * z + (1 - |a|) * clip (u.b.at p q)

variable (N P : Net)

/-- The new number of unit `i`: it reads the input, and the new and the old numbers of the units before it. A wire from a later unit says 0. -/
noncomputable def Net.new (N : Net) (x : ℝ) (old : ℕ → ℝ) (i : ℕ) : ℝ :=
  (N.piece i).next N.ρ (fun j => if j = 0 then x else if _h : (j - 1) / 2 < i then (if j % 2 = 1 then Net.new N x old ((j - 1) / 2) else old ((j - 1) / 2)) else 0) (old i)
  termination_by i
  decreasing_by exact _h

/-- What the wires say to unit `i`. -/
noncomputable def Net.val (N : Net) (x : ℝ) (old : ℕ → ℝ) (i j : ℕ) : ℝ := if j = 0 then x else if (j - 1) / 2 < i then (if j % 2 = 1 then N.new x old ((j - 1) / 2) else old ((j - 1) / 2)) else 0

theorem Net.new_eq (x : ℝ) (old : ℕ → ℝ) (i : ℕ) : N.new x old i = (N.piece i).next N.ρ (N.val x old i) (old i) := by
  rw [Net.new]; congr 1

/-- Somebody changes some numbers of the memory. -/
def patch (act : ℕ → Option ℝ) (z : ℕ → ℝ) (i : ℕ) : ℝ := (act i).getD (z i)

/-- The memory after `t` inputs, with changes `act t` before input `t`. -/
noncomputable def Net.mem (N : Net) (x : ℕ → ℝ) (act : ℕ → ℕ → Option ℝ) : ℕ → ℕ → ℝ
  | 0 => fun _ => 0
  | t + 1 => N.new (x t) (patch (act t) (Net.mem N x act t))

noncomputable def Net.answer (N : Net) (z : ℕ → ℝ) : ℝ := (∑ i ∈ Finset.range N.units.size, (N.c.getD i 0 : ℝ) * z i) + N.d

theorem total_eq (f : ℕ → ℚ) (n : ℕ) : total f n = ∑ i ∈ Finset.range n, f i := by
  induction n with
  | zero => rfl
  | succ n h => rw [total, h, Finset.sum_range_succ]

/-! ## What it proves -/

theorem keep_abs {a z b : ℝ} (ha : |a| ≤ 1) (hz : |z| ≤ 1) (hb : |b| ≤ 1) : |a * z + (1 - |a|) * b| ≤ 1 := by
  have h1 := term_le (c := a) hz
  have h2 := term_le (c := 1 - |a|) hb
  rw [abs_of_nonneg (by linarith : 0 ≤ 1 - |a|)] at h2
  linarith [abs_add_le (a * z) ((1 - |a|) * b)]

theorem gate_abs {ρ : ℚ} (r0 : 0 ≤ ρ) (r1 : ρ ≤ 1) (v : ℝ) : |(ρ : ℝ) * clip v| ≤ 1 := by
  have r0' : (0 : ℝ) ≤ ρ := by exact_mod_cast r0
  have r1' : (ρ : ℝ) ≤ 1 := by exact_mod_cast r1
  have := term_le (c := (ρ : ℝ)) (clip_abs v)
  rw [abs_of_nonneg r0'] at this; exact this.trans r1'

/-- One unit in the two networks. The error of the gate counts twice, and the part of the memory that is lost pays for it. -/
theorem keep_near {a a' b b' z w A da db e : ℝ} (haA : |a| ≤ A) (ha1 : |a| ≤ 1) (hz : |z - w| ≤ e) (hw : |w| ≤ 1) (hb' : |b'| ≤ 1)
    (hda : |a - a'| ≤ da) (hdb : |b - b'| ≤ db) (h1 : db ≤ e) (h2 : 2 * da ≤ (1 - A) * (e - db)) :
    |(a * z + (1 - |a|) * b) - (a' * w + (1 - |a'|) * b')| ≤ e := by
  have e1 : (a * z + (1 - |a|) * b) - (a' * w + (1 - |a'|) * b') = a * (z - w) + (1 - |a|) * (b - b') + ((a - a') * w + (|a'| - |a|) * b') := by ring
  have t1 : |a * (z - w)| ≤ |a| * e := by rw [abs_mul]; exact mul_le_mul_of_nonneg_left hz (abs_nonneg _)
  have t2 : |(1 - |a|) * (b - b')| ≤ (1 - |a|) * db := by
    rw [abs_mul, abs_of_nonneg (by linarith : 0 ≤ 1 - |a|)]; exact mul_le_mul_of_nonneg_left hdb (by linarith)
  have t3 : |(a - a') * w| ≤ da := (term_le hw).trans hda
  have t4 : |(|a'| - |a|) * b'| ≤ da := (term_le hb').trans ((abs_abs_sub_abs_le_abs_sub _ _).trans (by rwa [abs_sub_comm]))
  have t5 : (1 - A) * (e - db) ≤ (1 - |a|) * (e - db) := mul_le_mul_of_nonneg_right (by linarith) (by linarith)
  rw [e1]
  have s1 := abs_add_le (a * (z - w) + (1 - |a|) * (b - b')) ((a - a') * w + (|a'| - |a|) * b')
  have s2 := abs_add_le (a * (z - w)) ((1 - |a|) * (b - b'))
  have s3 := abs_add_le ((a - a') * w) ((|a'| - |a|) * b')
  nlinarith

theorem new_abs (r0 : 0 ≤ N.ρ) (r1 : N.ρ ≤ 1) (x : ℝ) {old : ℕ → ℝ} (h : ∀ i, |old i| ≤ 1) (i : ℕ) : |N.new x old i| ≤ 1 := by
  rw [Net.new_eq]; exact keep_abs (gate_abs r0 r1 _) (h i) (clip_abs _)

theorem val_abs (r0 : 0 ≤ N.ρ) (r1 : N.ρ ≤ 1) {x : ℝ} (hx : |x| ≤ 1) {old : ℕ → ℝ} (h : ∀ i, |old i| ≤ 1) (i j : ℕ) : |N.val x old i j| ≤ 1 := by
  unfold Net.val; split_ifs
  · exact hx
  · exact new_abs N r0 r1 x h _
  · exact h _
  · simp

theorem apart_ok {E : Array ℚ} {i s s' : ℕ} {w w' : ℚ} {v v' : ℕ → ℝ} (hv : ∀ j, |v j| ≤ 1) (hv' : ∀ j, |v' j| ≤ 1)
    (h : ∀ j, |v j - v' j| ≤ wire E i j) : |w * v s - w' * v' s'| ≤ apart E i s s' w w' := by
  unfold apart; split_ifs with e
  · subst e; have := move (c := (w : ℝ)) (d := w') (hv s) (h s); push_cast; exact this
  · push_cast; exact (abs_sub _ _).trans (add_le_add (term_le (hv s)) (term_le (hv' s')))

theorem unit_abs {w : ℚ} (h : |w| ≤ 1) {v : ℝ} (hv : |v| ≤ 1) : |(w : ℝ) * v| ≤ 1 := one_mul_le (by exact_mod_cast h) hv

theorem piece_ok {ρ : ℚ} (r0 : 0 ≤ ρ) (r1 : ρ ≤ 1) {E : Array ℚ} {i : ℕ} {u v : Piece} (ok : okPiece ρ E i u v = true) {f g : ℕ → ℝ}
    (hf : ∀ j, |f j| ≤ 1) (hg : ∀ j, |g j| ≤ 1) (h : ∀ j, |f j - g j| ≤ wire E i j) {z w : ℝ} (hz : |z| ≤ 1) (hw : |w| ≤ 1)
    (hzw : |z - w| ≤ E.getD i 0) : |u.next ρ f z - v.next ρ g w| ≤ E.getD i 0 := by
  simp only [okPiece, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨p1, p2⟩, q1⟩, q2⟩, ok⟩ := ok
  rcases ok with ok | ⟨o1, o2⟩
  · have a1 : |u.next ρ f z| ≤ 1 := keep_abs (gate_abs r0 r1 _) hz (clip_abs _)
    have a2 : |v.next ρ g w| ≤ 1 := keep_abs (gate_abs r0 r1 _) hw (clip_abs _)
    have : (2 : ℝ) ≤ (E.getD i 0 : ℚ) := by exact_mod_cast ok
    linarith [abs_sub (u.next ρ f z) (v.next ρ g w)]
  · have r0' : (0 : ℝ) ≤ ρ := by exact_mod_cast r0
    have P := apart_ok (s := u.p) (s' := v.p) (w := u.wp) (w' := v.wp) hf hg h
    have Q := apart_ok (s := u.q) (s' := v.q) (w := u.wq) (w' := v.wq) hf hg h
    have da := Quad.near u.a v.a (unit_abs p1 (hf u.p)) (unit_abs q1 (hf u.q)) (unit_abs p2 (hg v.p)) (unit_abs q2 (hg v.q)) P Q
    have db := Quad.near u.b v.b (unit_abs p1 (hf u.p)) (unit_abs q1 (hf u.q)) (unit_abs p2 (hg v.p)) (unit_abs q2 (hg v.q)) P Q
    have sz := u.a.at_le (unit_abs p1 (hf u.p)) (unit_abs q1 (hf u.q))
    refine keep_near (A := (ρ * min 1 u.a.size : ℚ)) (da := (ρ * u.a.far v.a (apart E i u.p v.p u.wp v.wp) (apart E i u.q v.q u.wq v.wq) : ℚ)) ?_ (gate_abs r0 r1 _) hzw hw
      (clip_abs _) ?_ ((clip_near _ _).trans db) (by exact_mod_cast o1) (by exact_mod_cast o2)
    · push_cast; rw [abs_mul, abs_of_nonneg r0']
      exact mul_le_mul_of_nonneg_left (le_min (clip_abs _) ((clip_le _).trans sz)) r0'
    · push_cast; rw [← mul_sub, abs_mul, abs_of_nonneg r0']
      exact mul_le_mul_of_nonneg_left ((clip_near _ _).trans da) r0'

theorem patch_abs {act : ℕ → Option ℝ} (ha : ∀ i v, act i = some v → |v| ≤ 1) {z : ℕ → ℝ} (hz : ∀ i, |z i| ≤ 1) (i : ℕ) : |patch act z i| ≤ 1 := by
  unfold patch; cases h : act i with
  | none => simpa using hz i
  | some v => simpa using ha i v h

theorem mem_abs (r0 : 0 ≤ N.ρ) (r1 : N.ρ ≤ 1) (x : ℕ → ℝ) {act : ℕ → ℕ → Option ℝ} (ha : ∀ t i v, act t i = some v → |v| ≤ 1) (t i : ℕ) : |N.mem x act t i| ≤ 1 := by
  induction t generalizing i with
  | zero => simp [Net.mem]
  | succ t h => exact new_abs N r0 r1 _ (patch_abs (ha t) h) i

/-- **One look at each unit, and it is true for every stream of every length, and every list of changes in the memory.** -/
theorem sound {E : Array ℚ} {eps : ℚ} (ok : check N P E eps = true) (pos : ∀ i, 0 ≤ E.getD i 0) (x : ℕ → ℝ) (hx : ∀ t, |x t| ≤ 1)
    (act : ℕ → ℕ → Option ℝ) (ha : ∀ t i v, act t i = some v → |v| ≤ 1) (t : ℕ) :
    (∀ i < N.units.size, |N.mem x act t i - P.mem x act t i| ≤ E.getD i 0) ∧ |N.answer (N.mem x act t) - P.answer (P.mem x act t)| ≤ eps := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at ok
  obtain ⟨⟨⟨⟨⟨r0, r1⟩, rr⟩, ss⟩, units⟩, out⟩ := ok
  have r0' : 0 ≤ P.ρ := rr ▸ r0
  have r1' : P.ρ ≤ 1 := rr ▸ r1
  have near : ∀ t, ∀ i < N.units.size, |N.mem x act t i - P.mem x act t i| ≤ E.getD i 0 := by
    intro t
    induction t with
    | zero => intro i _; simpa [Net.mem] using pos i
    | succ t ih =>
      have zN := patch_abs (ha t) (mem_abs N r0 r1 x ha t)
      have zP := patch_abs (ha t) (mem_abs P r0' r1' x ha t)
      have old : ∀ i < N.units.size, |patch (act t) (N.mem x act t) i - patch (act t) (P.mem x act t) i| ≤ E.getD i 0 := by
        intro i hi; unfold patch; cases act t i with
        | none => simpa using ih i hi
        | some v => simpa using pos i
      intro i
      induction i using Nat.strong_induction_on with
      | _ i before =>
        intro hi
        simp only [Net.mem]
        rw [Net.new_eq, Net.new_eq, ← rr]
        refine piece_ok r0 r1 (units i hi) (val_abs N r0 r1 (hx t) zN i) (val_abs P r0' r1' (hx t) zP i) ?_ (zN i) (zP i) (old i hi)
        intro j
        unfold Net.val wire; split_ifs with a b c
        · simp
        · exact before _ b (by omega)
        · exact old _ (by omega)
        · simp
  refine ⟨near t, ?_⟩
  rw [total_eq] at out
  have out' : (∑ i ∈ Finset.range N.units.size, (|(N.c.getD i 0 : ℝ) - P.c.getD i 0| + |(P.c.getD i 0 : ℝ)| * E.getD i 0)) + |(N.d : ℝ) - P.d| ≤ eps := by exact_mod_cast out
  have e : N.answer (N.mem x act t) - P.answer (P.mem x act t)
      = (∑ i ∈ Finset.range N.units.size, ((N.c.getD i 0 : ℝ) * N.mem x act t i - P.c.getD i 0 * P.mem x act t i)) + ((N.d : ℝ) - P.d) := by
    simp only [Net.answer, ← ss, Finset.sum_sub_distrib]; ring
  rw [e]
  refine (abs_add_le _ _).trans ((add_le_add ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi => ?_)) le_rfl).trans out')
  exact move (mem_abs N r0 r1 x ha t i) (near t i (Finset.mem_range.1 hi))

theorem getD_pos {E : Array ℚ} (h : E.all (fun e => decide (0 ≤ e)) = true) (i : ℕ) : 0 ≤ E.getD i 0 := by
  rw [Array.all_eq_true] at h
  by_cases c : i < E.size
  · simpa [Array.getD, c] using h i c
  · simp [Array.getD, c]

/-- What the program `glasscheck` asks. -/
theorem yes {E : Array ℚ} {eps : ℚ} (ok : (check N P E eps && E.all (fun e => decide (0 ≤ e))) = true) (x : ℕ → ℝ) (hx : ∀ t, |x t| ≤ 1)
    (act : ℕ → ℕ → Option ℝ) (ha : ∀ t i v, act t i = some v → |v| ≤ 1) (t : ℕ) :
    (∀ i < N.units.size, |N.mem x act t i - P.mem x act t i| ≤ E.getD i 0) ∧ |N.answer (N.mem x act t) - P.answer (P.mem x act t)| ≤ eps := by
  rw [Bool.and_eq_true] at ok; exact sound N P ok.1 (getD_pos ok.2) x hx act ha t

end Glass

#print axioms Glass.yes
#print axioms Glass.sound
