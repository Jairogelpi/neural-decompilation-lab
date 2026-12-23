# INV-02 · Why the verifier's bounds hold in floating point

**Status:** 2026-12-23. A proof on paper of the bounds in `verifier.py`, written by the same author as the code. **Nobody else has reviewed it and no proof assistant has checked it.** It replaces the short argument in the header of the file, which had a gap (section 5).

## 1. What is claimed

If `verify` answers **certified**, then |N(x) − P(x)| ≤ ε for every real x in the domain. N is the network with its stored weights, in real arithmetic. It is not a claim about the values a computer gives when it runs N.

A **counterexample** needs none of this: it is checked in rational arithmetic.

**Assumptions**
1. Float64 with rounding to nearest. Sums may be done in any order, with or without fused operations. Results that underflow may be set to 0.
2. Matrix products are computed as sums of products, not with Strassen-like methods.
3. At most 10 layers, and all numbers (weights, domain, constants) at most 10¹² in size. `verify` refuses anything else. Widths below 10⁶ and programs of at most 12 operations are assumed and not checked.
4. Python, numpy and the hardware work as documented.

Notation: u = 2⁻⁵³. A sum of n products computed in floats differs from the exact one by at most about n·u·(sum of absolute values), plus an absolute term from underflow (section 5).

## 2. In real arithmetic

1. **ReLU, upper line.** For z in [l, u′] with l < 0 < u′, the code uses a·z + s with s ≥ max(−l·a, u′ − u′·a). ReLU is convex, so it is enough to check both ends: at l the line is ≥ 0, and at u′ it is ≥ u′. This holds for **any** slope a, so the rounding of a does not matter.
2. **ReLU, lower line.** ReLU(z) ≥ α·z for any α in [0, 1].
3. **Backward step.** A positive coefficient takes the upper line and a negative one the lower line. The result is still an upper bound.
4. **Fixed sides.** If z ≥ 0 in the region, adding β·z with β ≥ 0 can only raise the bound. The same with z ≤ 0 and β ≤ 0. The code clips β to the right sign.
5. **Box.** A linear function D·(x − xc) is at most |D|·r when |x − xc| ≤ r.
6. **Program.** Each expression is c + A·(x − xc) + e with |e| ≤ rad. For a product, what is left out is at most R₁R₂ + (|c₁| + R₁)e₂ + (|c₂| + R₂)e₁ + e₁e₂.
7. **Branch and bound.** The children of a region cover it. Boxes are closed on both sides of a threshold, which only enlarges them. A region is discarded only if its bound is ≤ ε or if it is empty.

So any α, β, slope a and coefficients give a valid bound. The optimiser needs no proof.

## 3. Errors do not propagate

After each backward step, the **stored** coefficients C are taken as the exact starting point of the next one. Only the error of the step itself is owed. An error δ in the coefficient of a value v costs |δ|·|v|, and |v| is at most the stored size of that value, `sizes` or `zsize`, which is a bound proved in an earlier layer.

| Operation | Error at most | Counted in `mag` as |
|---|---|---|
| C·b | n·u·\|C\|·\|b\| | `size @ abs(b)` |
| C·Wᵀ | n·u·\|C\|·\|W\|ᵀ, times the size of the inputs | `size @ abs(W).T` with `sizes` |
| Adding β at the last layer | u·(\|C\| + \|β\|)·\|z\| | the two rows above, because `size` = \|C\| + \|β\| |
| Constants s of the upper line | n·u·(sum) | `add` |
| pos·a + neg·α + β | 3u·(\|C\| + \|β\|)·\|z\| | `(abs(C) + abs(extra))` with `zsize` |
| A·xc, D = A − Aₚ and \|D\|·r | (n + 2)·u·(\|A\| + \|Aₚ\|)·(top + r) | the same product |
| Adding the pieces | (2L + 6)·u·(all of the above) | everything in `mag` |

With L layers, the total is at most (n_max + 2L + 10)·u·`mag`, to first order. The code adds **g·`mag`** with g = 16·Σ(inputs + outputs + 20)·u over the layers. As n_max + 2L + 10 ≤ Σ(inputs + outputs + 20), the margin is about 16 times what is needed. That also pays for the rounding of `mag` itself and the second-order terms.

## 4. The other places

- **Radius.** r = max(hi − xc, xc − lo)·(1 + 8u). Each subtraction has a relative error of u, so r is not too small. xc need not be the exact centre.
- **Constant s.** Its error is at most 3u·(|l| + |u′|), and the code adds 8u.
- **Program.** For + and −, at most (d + 5)·u·`size`. For ×, at most (2d + 8)·u·`size`. The code uses 16·(d + 10)·u.
- **Bounds of the units.** They come from the same procedure, layer by layer, so they hold by induction. A region is "empty" only if a proved lower bound is above a proved upper one.
- **Units whose inputs are all exactly 0.** Their value is b exactly, so they get no absolute margin. If the computed bound is below b by less than 10⁻¹⁰⁰, it is raised to b. If it is below by more, the fixed sides contradict each other: the region is empty and any bound is valid.
- **NaN or infinity.** A NaN fails `<= eps`, so it never certifies.

## 5. The gap that was found: underflow

The old argument said that every error is relative. A product below about 10⁻³⁰⁸ breaks that: it may become 0, with no relative bound and with `mag` also 0.

**It gave a false certificate.** With N = 0, P = x₀·x₁, both inputs near 10⁻²⁰⁰ and ε = 0, the answer was "certified", and the true error is about 10⁻⁴⁰⁰. The case is artificial and no reported result comes near it. But the guarantee as written was false, and 1,000 controls did not show it.

**Correction.** An underflow costs at most 2⁻¹⁰²² ≈ 2·10⁻³⁰⁸ per operation. Multiplied by the largest value that assumption 3 allows (about 10¹⁸⁰ with 10 layers of width 10⁶; 10¹⁵⁶ for a program of 12 operations) and by the number of operations, it stays below 10⁻¹¹⁴. The code adds 10⁻¹⁰⁰ to `mag`, which becomes at least 10⁻¹¹⁴ after g, and 10⁻¹⁰⁰ to s.

**Two first versions of the correction were discarded.** They were sound, but they solved fewer controls. One added the margin to units that are exactly 0, which became undecided. The other set those units to b and so hid that some regions are empty. The comparison with the previous version, case by case, showed it; the pass criterion alone did not, because both met it.

## 6. Checks

- **Exact arithmetic** (`rounding.py`, `results/rounding.json`). 400 cases built to be bad for rounding, with halves that almost cancel. No ReLU is undecided and the program has degree 1, so the bound has no other looseness and the true maximum is computed exactly.
  - With the margin: **0 wrong bounds of 400**. Without it: 218 wrong. So the test can detect the fault it looks for.
  - The largest share of the margin used was 0.035 %, over the 366 cases where it can be computed. In the other 34 the version without margin gave no finite bound. The margin is generous; it was not reduced.
- **The 1,000 controls, repeated on Modal** (`results/verifier_controls_modal_r3.json`): pass, 0 wrong, and the same answer as before in all 1,000.
- **Z3, repeated** (`results/verifier_z3_r2.json`): agrees on 40 of 40.
- **Tests:** the false certificate of section 5, and the refusal of numbers outside assumption 3.

These checks support the proof and do not replace it. What is still missing is a review by someone other than the author.
