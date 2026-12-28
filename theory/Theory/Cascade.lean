import Mathlib.Topology.MetricSpace.Basic
import Mathlib.Topology.UniformSpace.HeineCantor
import Mathlib.Tactic

/-!
# Cascades: the local proof is not only for glass networks

A cascade is any network of units in an order, each with one number, that go `z i' = a i * z i + b i`, where the gate `a i` and the drive `b i` are
**any functions** of the input and of the units **before** `i` (their new and their old numbers), and `|a i| ≤ ρ i < 1`. The input can be of any type.
The recurrent part of a quasi-recurrent network (Bradbury and others 2016), of a strongly typed one (Balduzzi and Ghifary 2016) and of a selective state space
layer has this form, when its gates stay under a number less than one. What is between the layers goes into the functions `a` and `b`.

* `cascade`: one inequality for each unit is a proof for every stream of every length, and after any changes in the memory.
* `cascade_always`: if the functions are uniformly continuous on the box where the units live, all cascades near enough have that proof, within any `ε`.

* `mix`: the finer bound when a unit mixes what it had with something new, `z' = f z + (1 - |f|) d`, and all is in [-1, 1]. The gate has to stay under a number
  less than one only for memories in the box: with inputs in a range, a sigmoid always does. It is the bound of `research/INV-04/qrnn.py` and `text.py`.

It does not say that the numbers are good for a large network: `da` and `db` can grow from layer to layer.
-/

namespace Cascade

/-- What a gate or a drive is: a function of the unit, the input, the new numbers and the old ones. -/
abbrev Part (X : Type*) := ℕ → X → (ℕ → ℝ) → (ℕ → ℝ) → ℝ

/-- `z` goes as the cascade says. `s t` is the memory at `t` after somebody may have changed it. -/
def Goes {X : Type*} (n : ℕ) (a b : Part X) (x : ℕ → X) (z s : ℕ → ℕ → ℝ) : Prop :=
  ∀ t, ∀ i < n, z (t + 1) i = a i (x t) (z (t + 1)) (s t) * s t i + b i (x t) (z (t + 1)) (s t)

/-- Up to `i`, the two memories are near and the second is in its box. -/
def Near (E R : ℕ → ℝ) (i : ℕ) (u v : ℕ → ℝ) : Prop := ∀ j < i, |u j - v j| ≤ E j ∧ |v j| ≤ R j

/-- **One inequality for each unit is a proof for every stream.** -/
theorem cascade {X : Type*} {n : ℕ} {a b a' b' : Part X} {ρ R E da db : ℕ → ℝ}
    (gate : ∀ i < n, ∀ x u o, |a i x u o| ≤ ρ i)
    (box : ∀ i < n, ∀ x v p, (∀ j < i, |v j| ≤ R j) → (∀ j < i, |p j| ≤ R j) → |p i| ≤ R i → |a' i x v p * p i + b' i x v p| ≤ R i)
    (near : ∀ i < n, ∀ x u v o p, Near E R i u v → Near E R i o p → |a i x u o - a' i x v p| ≤ da i ∧ |b i x u o - b' i x v p| ≤ db i)
    (closes : ∀ i < n, ρ i * E i + da i * R i + db i ≤ E i)
    {x : ℕ → X} {z s z' s' : ℕ → ℕ → ℝ} (goes : Goes n a b x z s) (goes' : Goes n a' b' x z' s')
    (start : Near E R n (z 0) (z' 0))
    (change : ∀ t, ∀ i < n, (s t i = z t i ∧ s' t i = z' t i) ∨ (|s t i - s' t i| ≤ E i ∧ |s' t i| ≤ R i)) :
    ∀ t, Near E R n (z t) (z' t) := by
  intro t
  induction t with
  | zero => exact start
  | succ t ih =>
    have old : Near E R n (s t) (s' t) := fun i hi => by
      rcases change t i hi with ⟨h, h'⟩ | h
      · rw [h, h']; exact ih i hi
      · exact h
    intro i
    induction i using Nat.strong_induction_on with
    | _ i up =>
      intro hi
      have new : Near E R i (z (t + 1)) (z' (t + 1)) := fun j hj => up j hj (hj.trans hi)
      have old' : Near E R i (s t) (s' t) := fun j hj => old j (hj.trans hi)
      obtain ⟨e, r⟩ := old i hi
      obtain ⟨A, B⟩ := near i hi (x t) _ _ _ _ new old'
      have g := gate i hi (x t) (z (t + 1)) (s t)
      refine ⟨?_, ?_⟩
      · rw [goes t i hi, goes' t i hi]
        set p := a i (x t) (z (t + 1)) (s t); set q := a' i (x t) (z' (t + 1)) (s' t)
        set c := b i (x t) (z (t + 1)) (s t); set d := b' i (x t) (z' (t + 1)) (s' t)
        have split : p * s t i + c - (q * s' t i + d) = p * (s t i - s' t i) + (p - q) * s' t i + (c - d) := by ring
        rw [split]
        have h1 : |p * (s t i - s' t i)| ≤ ρ i * E i := by
          rw [abs_mul]; exact mul_le_mul g e (abs_nonneg _) ((abs_nonneg _).trans g)
        have h2 : |(p - q) * s' t i| ≤ da i * R i := by
          rw [abs_mul]; exact mul_le_mul A r (abs_nonneg _) ((abs_nonneg _).trans A)
        calc _ ≤ |p * (s t i - s' t i)| + |(p - q) * s' t i| + |c - d| := abs_add_three _ _ _
          _ ≤ _ := by linarith [closes i hi]
      · rw [goes' t i hi]
        exact box i hi (x t) _ _ (fun j hj => (new j hj).2) (fun j hj => (old' j hj).2) r

/-- The two memories are in the box and near, up to `i`. -/
def Both (E : ℕ → ℝ) (i : ℕ) (u v : ℕ → ℝ) : Prop := ∀ j < i, |u j - v j| ≤ E j ∧ |u j| ≤ 1 ∧ |v j| ≤ 1

/-- `z` mixes what it had and something new. -/
def Mixes {X : Type*} (n : ℕ) (f d : Part X) (x : ℕ → X) (z s : ℕ → ℕ → ℝ) : Prop :=
  ∀ t, ∀ i < n, z (t + 1) i = f i (x t) (z (t + 1)) (s t) * s t i + (1 - |f i (x t) (z (t + 1)) (s t)|) * d i (x t) (z (t + 1)) (s t)

theorem mix_box {f s d : ℝ} (hf : |f| ≤ 1) (hs : |s| ≤ 1) (hd : |d| ≤ 1) : |f * s + (1 - |f|) * d| ≤ 1 := by
  calc _ ≤ |f * s| + |(1 - |f|) * d| := abs_add_le _ _
    _ = |f| * |s| + (1 - |f|) * |d| := by rw [abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.2 hf)]
    _ ≤ |f| * 1 + (1 - |f|) * 1 := add_le_add (mul_le_mul_of_nonneg_left hs (abs_nonneg _)) (mul_le_mul_of_nonneg_left hd (sub_nonneg.2 hf))
    _ = 1 := by ring

/-- **The finer bound for units that mix**: `E ≥ dd + 2 df / (1 - ρ)`, for every stream of every length and after any changes. -/
theorem mix {X : Type*} {n : ℕ} {f d f' d' : Part X} {ρ E df dd : ℕ → ℝ} (r : ∀ i < n, ρ i < 1)
    (part : ∀ i < n, ∀ x u v o p, Both E i u v → Both E i o p → |f i x u o| ≤ ρ i ∧ |f' i x v p| ≤ 1 ∧ |d i x u o| ≤ 1 ∧ |d' i x v p| ≤ 1 ∧
      |f i x u o - f' i x v p| ≤ df i ∧ |d i x u o - d' i x v p| ≤ dd i)
    (closes : ∀ i < n, dd i + 2 * df i / (1 - ρ i) ≤ E i)
    {x : ℕ → X} {z s z' s' : ℕ → ℕ → ℝ} (goes : Mixes n f d x z s) (goes' : Mixes n f' d' x z' s')
    (start : Both E n (z 0) (z' 0))
    (change : ∀ t, ∀ i < n, (s t i = z t i ∧ s' t i = z' t i) ∨ (|s t i - s' t i| ≤ E i ∧ |s t i| ≤ 1 ∧ |s' t i| ≤ 1)) :
    ∀ t, Both E n (z t) (z' t) := by
  intro t
  induction t with
  | zero => exact start
  | succ t ih =>
    have old : Both E n (s t) (s' t) := fun i hi => by
      rcases change t i hi with ⟨h, h'⟩ | h
      · rw [h, h']; exact ih i hi
      · exact h
    intro i
    induction i using Nat.strong_induction_on with
    | _ i up =>
      intro hi
      obtain ⟨e, b1, b2⟩ := old i hi
      obtain ⟨g, g', h, h', A, B⟩ := part i hi (x t) _ _ _ _ (fun j hj => up j hj (hj.trans hi)) (fun j hj => old j (hj.trans hi))
      have c := closes i hi
      have q : 0 < 1 - ρ i := by linarith [r i hi]
      rw [goes t i hi, goes' t i hi]
      set p := f i (x t) (z (t + 1)) (s t); set p' := f' i (x t) (z' (t + 1)) (s' t)
      set k := d i (x t) (z (t + 1)) (s t); set k' := d' i (x t) (z' (t + 1)) (s' t)
      refine ⟨?_, mix_box (g.trans (r i hi).le) b1 h, mix_box g' b2 h'⟩
      have split : p * s t i + (1 - |p|) * k - (p' * s' t i + (1 - |p'|) * k') =
          p * (s t i - s' t i) + (p - p') * s' t i + (1 - |p|) * (k - k') + (|p'| - |p|) * k' := by ring
      have p1 : 0 ≤ 1 - |p| := by linarith
      have h1 : |p * (s t i - s' t i)| ≤ |p| * E i := by rw [abs_mul]; exact mul_le_mul_of_nonneg_left e (abs_nonneg _)
      have h2 : |(p - p') * s' t i| ≤ df i := by
        rw [abs_mul]; exact (mul_le_mul A b2 (abs_nonneg _) ((abs_nonneg _).trans A)).trans (mul_one _).le
      have h3 : |(1 - |p|) * (k - k')| ≤ (1 - |p|) * dd i := by rw [abs_mul, abs_of_nonneg p1]; exact mul_le_mul_of_nonneg_left B p1
      have h4 : |(|p'| - |p|) * k'| ≤ df i := by
        rw [abs_mul]
        exact (mul_le_mul ((abs_abs_sub_abs_le _ _).trans (by rw [abs_sub_comm]; exact A)) h' (abs_nonneg _) ((abs_nonneg _).trans A)).trans (mul_one _).le
      have room : 2 * df i ≤ (1 - ρ i) * (E i - dd i) := by
        have : 2 * df i / (1 - ρ i) ≤ E i - dd i := by linarith
        rw [div_le_iff₀ q] at this; linarith
      have pos : 0 ≤ E i - dd i := by
        have : 0 ≤ 2 * df i / (1 - ρ i) := div_nonneg (by linarith [(abs_nonneg _).trans A]) q.le
        linarith
      have more : (1 - ρ i) * (E i - dd i) ≤ (1 - |p|) * (E i - dd i) := mul_le_mul_of_nonneg_right (by linarith) pos
      rw [split]
      calc _ ≤ |p * (s t i - s' t i) + (p - p') * s' t i + (1 - |p|) * (k - k')| + |(|p'| - |p|) * k'| := abs_add_le _ _
        _ ≤ |p * (s t i - s' t i)| + |(p - p') * s' t i| + |(1 - |p|) * (k - k')| + |(|p'| - |p|) * k'| := by linarith [abs_add_three (p * (s t i - s' t i)) ((p - p') * s' t i) ((1 - |p|) * (k - k'))]
        _ ≤ E i := by nlinarith

/-- The functions of the cascade are uniformly continuous on the box, a little larger. -/
def Smooth {X : Type*} (n : ℕ) (R : ℕ → ℝ) (f : Part X) : Prop :=
  ∀ i < n, ∀ η > 0, ∃ δ > 0, ∀ x u v o p, (∀ j < i, |u j - v j| ≤ δ ∧ |v j| ≤ R j) → (∀ j < i, |o j - p j| ≤ δ ∧ |p j| ≤ R j) →
    |f i x u o - f i x v p| ≤ η

/-- Two parts are within `δ` on the box. -/
def Close {X : Type*} (n : ℕ) (R : ℕ → ℝ) (δ : ℝ) (f g : Part X) : Prop :=
  ∀ i < n, ∀ x v p, (∀ j < i, |v j| ≤ R j) → (∀ j < i, |p j| ≤ R j) → |f i x v p - g i x v p| ≤ δ

/-- The bounds, chosen from the last unit to the first. -/
theorem choose {X : Type*} {n : ℕ} {a b : Part X} {ρ R : ℕ → ℝ} (r : ∀ i < n, ρ i < 1) (R0 : ∀ i < n, 0 ≤ R i) (sa : Smooth n R a) (sb : Smooth n R b)
    {ε : ℝ} (pos : 0 < ε) : ∀ k ≤ n, ∃ β > 0, ∃ E η : ℕ → ℝ, β ≤ ε ∧ (∀ i, 0 < E i ∧ E i ≤ ε ∧ 0 < η i) ∧
      ∀ i < n, n - k ≤ i → ρ i * E i + 2 * η i * R i + 2 * η i ≤ E i ∧ β ≤ η i ∧
        ∀ D : ℕ → ℝ, (∀ j < n - k, D j ≤ β) → (∀ j, n - k ≤ j → D j = E j) → ∀ x u v o p, Near D R i u v → Near D R i o p →
          |a i x u o - a i x v p| ≤ η i ∧ |b i x u o - b i x v p| ≤ η i := by
  intro k
  induction k with
  | zero => intro _; exact ⟨ε, pos, fun _ => ε, fun _ => 1, le_rfl, fun _ => ⟨pos, le_rfl, one_pos⟩, fun i hi h => by omega⟩
  | succ k ih =>
    intro hk
    obtain ⟨β, β0, E, η, βε, good, rest⟩ := ih (by omega)
    set m := n - (k + 1) with hm
    have mn : m < n := by omega
    have next : n - k = m + 1 := by omega
    have q : 0 < 1 - ρ m := by linarith [r m mn]
    have Rm := R0 m mn
    set h := β * (1 - ρ m) / (2 * R m + 2) with hh
    have h0 : 0 < h := by positivity
    obtain ⟨d1, d10, c1⟩ := sa m mn h h0
    obtain ⟨d2, d20, c2⟩ := sb m mn h h0
    refine ⟨min β (min h (min d1 d2)), by positivity, Function.update E m β, Function.update η m h, (min_le_left _ _).trans βε, ?_, ?_⟩
    · intro i
      by_cases e : i = m
      · subst e; simpa using ⟨β0, βε, h0⟩
      · simpa [Function.update_of_ne e] using good i
    · intro i hi hmi
      by_cases e : i = m
      · subst e
        simp only [Function.update_self]
        refine ⟨?_, (min_le_right _ _).trans (min_le_left _ _), ?_⟩
        · have : h * (2 * R m + 2) = β * (1 - ρ m) := by rw [hh]; field_simp
          nlinarith
        · intro D small _ x u v o p nu no
          have l1 : min β (min h (min d1 d2)) ≤ d1 := (min_le_right _ _).trans ((min_le_right _ _).trans (min_le_left _ _))
          have l2 : min β (min h (min d1 d2)) ≤ d2 := (min_le_right _ _).trans ((min_le_right _ _).trans (min_le_right _ _))
          exact ⟨c1 x u v o p (fun j hj => ⟨(nu j hj).1.trans ((small j hj).trans l1), (nu j hj).2⟩) (fun j hj => ⟨(no j hj).1.trans ((small j hj).trans l1), (no j hj).2⟩),
            c2 x u v o p (fun j hj => ⟨(nu j hj).1.trans ((small j hj).trans l2), (nu j hj).2⟩) (fun j hj => ⟨(no j hj).1.trans ((small j hj).trans l2), (no j hj).2⟩)⟩
      · obtain ⟨p1, p2, p3⟩ := rest i hi (by omega)
        simp only [Function.update_of_ne e]
        refine ⟨p1, (min_le_left _ _).trans p2, fun D small same x u v o p nu no => ?_⟩
        -- the bound of unit `m` is `β` now
        refine p3 (fun j => if j ≤ m then β else E j) (fun j hj => by rw [ite_eq_left (by omega)]) (fun j hj => by rw [ite_eq_right (by omega)]) x u v o p ?_ ?_
        all_goals
          intro j hj
          have key : D j ≤ if j ≤ m then β else E j := by
            split_ifs with c
            · rcases c.lt_or_eq with c | c
              · exact (small j c).trans (min_le_left _ _)
              · rw [same j (by omega), c, Function.update_self]
            · rw [same j (by omega), Function.update_of_ne (by omega)]
          first
            | exact ⟨(nu j hj).1.trans key, (nu j hj).2⟩
            | exact ⟨(no j hj).1.trans key, (no j hj).2⟩

/-- **Every cascade that forgets has the local proof.** For every `ε` there is `δ > 0` so that every cascade whose gates and drives are within `δ` on the box
is within `ε`, unit by unit, for every stream of every length and after any changes. -/
theorem cascade_always {X : Type*} {n : ℕ} {a b : Part X} {ρ R : ℕ → ℝ} (r : ∀ i < n, ρ i < 1) (R0 : ∀ i < n, 0 ≤ R i)
    (gate : ∀ i < n, ∀ x u o, |a i x u o| ≤ ρ i) (sa : Smooth n R a) (sb : Smooth n R b) {ε : ℝ} (pos : 0 < ε) :
    ∃ δ > 0, ∃ E : ℕ → ℝ, (∀ i, 0 < E i ∧ E i ≤ ε) ∧ ∀ a' b' : Part X, Close n R δ a a' → Close n R δ b b' →
      (∀ i < n, ∀ x v p, (∀ j < i, |v j| ≤ R j) → (∀ j < i, |p j| ≤ R j) → |p i| ≤ R i → |a' i x v p * p i + b' i x v p| ≤ R i) →
      ∀ (x : ℕ → X) (z s z' s' : ℕ → ℕ → ℝ), Goes n a b x z s → Goes n a' b' x z' s' → Near E R n (z 0) (z' 0) →
        (∀ t, ∀ i < n, (s t i = z t i ∧ s' t i = z' t i) ∨ (|s t i - s' t i| ≤ E i ∧ |s' t i| ≤ R i)) → ∀ t, Near E R n (z t) (z' t) := by
  obtain ⟨β, β0, E, η, -, good, rest⟩ := choose r R0 sa sb pos n le_rfl
  refine ⟨β, β0, E, fun i => ⟨(good i).1, (good i).2.1⟩, fun a' b' ca cb box x z s z' s' goes goes' start change => ?_⟩
  refine cascade (da := fun i => 2 * η i) (db := fun i => 2 * η i) gate box ?_ (fun i hi => (rest i hi (by omega)).1) goes goes' start change
  intro i hi x u v o p nu no
  obtain ⟨-, small, same⟩ := rest i hi (by omega)
  obtain ⟨h1, h2⟩ := same E (fun j hj => by omega) (fun _ _ => rfl) x u v o p nu no
  have k1 := ca i hi x v p (fun j hj => (nu j hj).2) (fun j hj => (no j hj).2)
  have k2 := cb i hi x v p (fun j hj => (nu j hj).2) (fun j hj => (no j hj).2)
  constructor
  · calc _ ≤ |a i x u o - a i x v p| + |a i x v p - a' i x v p| := abs_sub_le _ _ _
      _ ≤ _ := by linarith
  · calc _ ≤ |b i x u o - b i x v p| + |b i x v p - b' i x v p| := abs_sub_le _ _ _
      _ ≤ _ := by linarith

end Cascade

#print axioms Cascade.cascade
#print axioms Cascade.cascade_always
#print axioms Cascade.mix
