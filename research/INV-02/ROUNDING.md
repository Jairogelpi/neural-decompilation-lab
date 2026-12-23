# INV-02 · Why the verifier's bounds hold in floating point

**Status:** 2026-12-23. A proof on paper of the bounds in `verifier.py`, written by the same author as the code. Revised after a review: exact inequalities instead of first-order terms, assumptions checked by the code, and the case of units with zero inputs. **Nobody else has reviewed it and no proof assistant has checked it.** It replaces the short argument in the header of the file, which had a gap (section 5).

## 1. What is claimed

If `verify` answers **certified**, then |N(x) − P(x)| ≤ ε for every real x in the domain. N is the network with its stored weights, in real arithmetic. It is not a claim about the values a computer gives when it runs N.

A **counterexample** needs none of this: it is checked in rational arithmetic.

**Assumptions**
1. Float64 with rounding to nearest. Sums may be done in any order, with or without fused operations. Results that underflow may be set to 0.
2. Matrix products are computed as sums of products, not with Strassen-like methods.
3. The input is inside these limits. **`check` verifies all of them and refuses the rest:** at most 10 layers of width up to 10⁴; float64 weights; every weight, constant and corner of the domain at most 10¹² in size; expressions of at most 64 operations and degree 13; only the operations and conditions of the language; a domain that is not empty.
4. Python, numpy and the hardware work as documented.

**Notation.** u = 2⁻⁵³ and γₙ = n·u/(1 − n·u). For a sum of n products, in any order, the computed value differs from the exact one by at most γₙ times the sum of absolute values, plus an absolute term from underflow (section 5). This is the standard bound, with no terms left out, and (1 + γₐ)(1 + γ_b) ≤ 1 + γₐ₊_b.

## 2. In real arithmetic

1. **ReLU, upper line.** For z in [l, u′] with l < 0 < u′, the code uses a·z + s with s ≥ max(−l·a, u′ − u′·a). ReLU is convex, so it is enough to check both ends: at l the line is ≥ 0, and at u′ it is ≥ u′. This holds for **any** slope a, so the rounding of a does not matter.
2. **ReLU, lower line.** ReLU(z) ≥ α·z for any α in [0, 1].
3. **Backward step.** A positive coefficient takes the upper line and a negative one the lower line. The result is still an upper bound.
4. **Fixed sides.** If z ≥ 0 in the region, adding β·z with β ≥ 0 can only raise the bound. The same with z ≤ 0 and β ≤ 0. The code clips β to the right sign.
5. **Box.** A linear function D·(x − xc) is at most |D|·r when |x − xc| ≤ r.
6. **Program.** Each expression is c + A·(x − xc) + e with |e| ≤ rad. For a product, what is left out is at most R₁R₂ + (|c₁| + R₁)e₂ + (|c₂| + R₂)e₁ + e₁e₂.
7. **Branch and bound.** The children of a region cover it. Boxes are closed on both sides of a threshold, which only enlarges them. A region is discarded only if its bound is ≤ ε or if it is empty.

So any α, β, slope a and coefficients give a valid bound. The optimiser needs no proof.

## 3. Errors do not propagate, and the margin is enough

After each backward step, the **stored** coefficients C are taken as the exact starting point of the next one. Only the error of the step itself is owed. An error δ in the coefficient of a value v costs |δ|·|v|, and |v| is at most the stored `sizes` or `zsize`, a bound proved in an earlier layer.

Let n be the largest width (inputs included), L the number of layers and **M** the exact value of the sum that `mag` computes.

| Operation | Error at most | Part of M |
|---|---|---|
| C·b | γₙ·\|C\|·\|b\| | `size @ abs(b)` |
| C·Wᵀ | γₙ·\|C\|·\|W\|ᵀ·`sizes` | `size @ abs(W).T` with `sizes` |
| Adding β at the last layer | γ₁·(\|C\| + \|β\|)·\|z\| | the two rows above, because `size` = \|C\| + \|β\| |
| Constants of the upper line | γₙ·(sum) | `add` |
| pos·a + neg·α + β (pos or neg is 0) | γ₂·(\|C\| + \|β\|)·`zsize` | `(abs(C) + abs(extra))` with `zsize` |
| A·xc, A − Aₚ and \|D\|·r | γₙ₊₂·(\|A\| + \|Aₚ\|)·(top + r) | the same product |
| Adding the at most 2L + 7 pieces | γ₂L₊₇·(1 + γₙ₊₂)·M | all of M |

**Total error.** At most γ_K·M with K = n + 2L + 12.

**What the code adds.** G = g·`mag`, with g = 16·S·u and S = Σ(inputs + outputs + 20) over the layers. g is exact, because S is a small integer. `mag` is a sum of positive terms, so its computed value is at least (1 − γ₂K)·M. Adding G has one more rounding, at most u·((1 + γ_K)·M + G).

**So it is enough that**

(1 − u)²·(1 − γ₂K)·16·S·u ≥ γ_K + u·(1 + γ_K)

- S ≥ n + 1 + 20L, because one layer has n on one side and at least 1 on the other. For L ≥ 1 this is more than K + 1.
- S ≤ 200,200 under assumption 3, so S·u < 3·10⁻¹¹.
- The left side is then more than 15.99·S·u, and the right side less than 1.01·S·u. ∎

The factor 16 is therefore not an estimate: 2 would already be enough.

## 4. The other places

- **Radius.** The stored r is at least (hi − xc)·(1 − u)²·(1 + 8u) > hi − xc, and the same for the other side. xc need not be the exact centre.
- **Constant of the upper line.** a ≤ 1, because the computed u′ − l is at least u′. The errors are at most u·|l| for −l·a, 2u·|u′| for u′ − u′·a, and u·(1 + 3u)·max(|l|, |u′|) for the last sum. Together less than 5u·(|l| + |u′|), and the code adds 8u·(|l| + |u′|), itself computed within a factor (1 − u)³.
- **Program.** By induction on the expression, with |x − xc| ≤ r. For + and −, the errors of c and A cost at most u·`size`. For ×, those of c and A cost at most γ₂·`size`, and `rad` can fall short by at most γ₂d₊₈·`size`. In both cases, less than γ₂d₊₁₄·`size` with all the sums included. The code adds 16·(d + 10)·u·`size`, with `size` computed within (1 − γ₂d₊₈).
- **Bounds of the units.** They come from the same procedure, layer by layer, so they hold by induction.
- **NaN or infinity.** An infinite term makes `mag` infinite or NaN, so the bound is infinite or NaN and fails `<= eps`. It never certifies.

### Units whose inputs are all exactly 0 cannot discard a valid region

These units get no absolute margin (section 5), so they need their own argument. Let z be such a unit, s = ±1, v = s·b, and T the computed bound of s·z.

1. Every input with a weight different from 0 has a stored size of 0. That size is a proved bound, so the input **is** 0 in the whole region. Then s·z = v exactly.
2. By sections 3 and 5, T is at least the maximum of s·z in the region, minus at most 10⁻¹¹⁴ of underflow.
3. **If the region has any point**, that maximum is v, so T ≥ v − 10⁻¹¹⁴.
4. The code leaves T as it is only if T < fl(v − 10⁻¹⁰⁰). If that rounds to v, neighbouring floats are more than 10⁻¹⁰⁰ apart there, so T < v means T < v − 10⁻¹⁰⁰. If it does not, it is at most v − 10⁻¹⁰⁰/2. In both cases T < v − 10⁻¹¹⁴, which contradicts 3. **So the region has no points**, and any bound is valid for it.
5. Otherwise the code uses max(T, v) ≥ v, which is valid. ∎

**A region is called empty** only if a proved lower bound is above a proved upper one, or if a fixed side contradicts a proved bound strictly. A region with one point satisfies all its proved bounds, so it is never discarded. Fixed sides are closed (z ≥ 0 and z ≤ 0), so the two halves cover the whole.

## 5. The gap that was found: underflow

The old argument said that every error is relative. A product below about 10⁻³⁰⁸ breaks that: it may become 0, with no relative bound and with `mag` also 0.

**It gave a false certificate.** With N = 0, P = x₀·x₁, both inputs near 10⁻²⁰⁰ and ε = 0, the answer was "certified", and the true error is about 10⁻⁴⁰⁰. The case is artificial and no reported result comes near it. But the guarantee as written was false, and 1,000 controls did not show it.

**Correction.** One underflow costs at most 2⁻¹⁰²² < 2.3·10⁻³⁰⁸ in a coefficient or a term, even if the machine sets it to 0.
- *Network.* It is multiplied by the true value of a unit. With assumption 3 that is below 10¹⁵⁸ in the last hidden layer. A bound has fewer than 10¹⁰ operations. Total below 10⁻¹³⁹.
- *Program.* A value is at most 2⁶⁴·(10¹²)¹³ < 10¹⁷⁶, with fewer than 10⁸ operations. Total below 10⁻¹²³.

Both are below 10⁻¹¹⁴. The code adds 10⁻¹⁰⁰ to `mag`, which gives at least 3·10⁻¹¹⁴ after multiplying by g, because S ≥ 22. It also adds 10⁻¹⁰⁰ to the constant of the upper line.

**Two first versions of the correction were discarded.** They were sound, but they solved fewer controls. One added the margin to units that are exactly 0, which became undecided. The other set those units to b and so hid that some regions are empty. The comparison with the previous version, case by case, showed it; the pass criterion alone did not, because both met it.

## 6. The second gap: the program was not checked

Found on the same day, while turning the assumptions into code. The verifier trusted the form of the program. It read `>=` as `<=` and any unknown operation, such as `/`, as a product. An empty domain was certified. **Each of these could give a false certificate with ordinary numbers**, unlike the underflow.

Our search only writes `>`, `<=`, `+`, `−` and `×`, so no reported result is affected. Now `check` refuses anything outside the language, and a test covers each case.

## 7. Checks

- **Exact arithmetic** (`rounding.py`, `results/rounding.json`). 400 cases built to be bad for rounding, with halves that almost cancel. No ReLU is undecided and the program has degree 1, so the bound has no other looseness and the true maximum is computed exactly.
  - With the margin: **0 wrong bounds of 400**. Without it: 218 wrong. So the test can detect the fault it looks for.
  - The largest share of the margin used was 0.035 %, over the 366 cases where it can be computed. In the other 34 the version without margin gave no finite bound. The margin is generous; it was not reduced.
- **The 1,000 controls, repeated on Modal** (`results/verifier_controls_modal_r3.json`): pass, 0 wrong, and the same answer as before in all 1,000.
- **Z3, repeated** (`results/verifier_z3_r2.json`): agrees on 40 of 40.
- **Tests:** the false certificate of section 5, and the refusal of everything outside assumption 3.
- **After adding `check`** the 1,000 controls ran again: pass, 0 wrong, none refused, and the same answer in all 1,000.

These checks support the proof and do not replace it.

## 8. What is still missing

**The certification is provisional until someone other than the author reviews this proof.** That cannot be solved here. There is a way to need less trust: store the regions of a certificate and check each one with a small separate program in rational arithmetic. Then sections 3 to 5 would not be needed for that certificate. It has not been built, and its cost with tens of thousands of regions is unknown.
