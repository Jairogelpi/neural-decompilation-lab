# INV-01.04 · Review of Appendix A

**Date:** 2026-12-22. **Reviewed:** Appendix A, the two-point rule of A1.2 and `bench.TwoPointCert` at the frozen commit `000a9e8`.

**Who:** two AI passes, one by the agent that develops this repository and one adversarial pass by a separate instance with a clean context. **This is not an independent human or machine-checked (Lean, Coq) proof review**, and it does not replace one.

## Conclusion

**No error was found.** The argument leaves four hypotheses or steps unstated. They are supplied here and hold in the benchmark. No verdict of `RESULTS.md` changes.

**Statement.** Assume that:
1. v is fixed, or independent of the masks;
2. |v(x)| ≤ 1 for **every** x, not only for the masks observed;
3. each mask is uniform on {0,1}ⁿ given the previous ones.

Then, with probability at least 1 − α, no order ≤ 2 coefficient gets a wrong label at any time, whatever the stopping rule.

## Proof, completed

Notation: y_i = (v(X_i)χ_S(X_i) + 1)/2, m* = (1 + θ_S)/2, F_i = the past up to i, α' = α/N₂.

1. **Lemma 1 holds as written**, including the clipping junction and m = 0, 1.
2. **Martingale (gap 1).** Predictable bets are not enough: E[y_i | F_{i−1}] = m* is also needed, and it follows from hypotheses 1 and 3. Since σ̂²_{i−1} ≥ 1/(4i), each λ_i is bounded, so the factors are integrable. Hence M_t(m*) is a nonnegative martingale with mean 1, and by Ville G_S = {∀t: M_t(m*) < 1/α'} has probability at least 1 − α'.
3. **Each crossing excludes a fixed set.** On G_S, by Lemma 1:
   - ½K⁺(d₊) ≥ 1/α' at any time implies m* > d₊;
   - ½K⁻(d₋) ≥ 1/α' implies m* < d₋;
   - ½K⁻(d₊) ≥ 1/α' implies m* < d₊;
   - ½K⁺(d₋) ≥ 1/α' implies m* > d₋.
4. **Crossings at different times (gap 2).** These are statements about a constant, so they can be combined even if they happen at different times. "Relevant" then implies |θ_S| > δ and "negligible" implies |θ_S| < δ, both strictly. At |θ_S| = δ any label is outside G_S.
5. **Family and stopping (gap 3).** A union bound over the N₂ coefficients gives α, with any dependence between them. G_S covers all t, so any stopping rule is allowed, even the one used here, which knows the true target set.
6. **Bound on v (gap 4).** The run-time check on observed values cannot replace hypothesis 2. The benchmark meets it through the ℓ₁ certificate.

## Checks

`tests/test_inv0104_appendix_a.py`:
- Lemma 1 in exact rational arithmetic, on 20,000 random cases;
- full enumeration of 2,187 paths for each m* in {d₋, 1/2, d₊}: E[M_T(m*)] = 1 exactly, the crossing probability is at most α, and every wrong label implies the Ville event;
- the code against an independent scalar version: same crossing times, and capitals equal to 10⁻⁸;
- changing the future data does not change past crossings.

Counterexamples from the adversarial pass (not in the tests) show that the hypotheses are needed. The rule fails almost always if each mask is repeated 100 times, if v is chosen after seeing the masks, or if v exceeds 1 on rare inputs.

## What this means for the results

- **Pr3.** The certified side now has a reviewed argument, within the limits stated above.
- **Pr4 is weak evidence.** If the theorem holds, about 0.09 labelled runs are expected in 500, so 0 of 500 is nearly automatic. It checks the implementation and adds little about the method.
- **Pr5 measures an oracle cost.** The run stops when every coefficient of the *true* target set is labelled. A real user does not know that set, so R_cert is not the cost of a deployable procedure.
- **Real networks.** Hypothesis 2 needs a proven bound on v for all inputs. Without one there is no guarantee.
- The guarantee is per run, not across runs or configurations. "Relevant" does not certify the sign.
- **Rounding error is not covered by the proof.** A rough estimate puts its effect on α at a relative 10⁻⁴ for t = 10⁶.
