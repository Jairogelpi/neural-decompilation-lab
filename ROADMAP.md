# Roadmap

Statuses are updated only when supporting evidence is committed.

| ID | Investigation | Category | Status |
|----|---------------|----------|--------|
| INV-00 | Anatomy of a Neural Black Box | Foundations | Educational, reproducible. New: [where is the knowledge stored?](research/INV-00/STORAGE.md), pilot run, its three criteria failed: a constant learned by one network can seldom be moved cleanly to another (4 of 20), and no single layer holds it (6 of 20). We stop looking for a place in the parameters |
| INV-01 | Neural Interaction Recovery (from exhaustive ablation to compressed sensing) | Foundations + reproduction | Suspended on 2026-12-23, one question open ([decision](papers/decision_2026-12-23.md)) |
| INV-02 | [Certified functional decompilation](research/INV-02/DESIGN.md): do the weights help to find the program? | Program extraction, novelty not established | Active. Verifier passed its controls on dedicated cores. [Step 3](research/INV-02/STEP3.md) passed with an easy test. [Rare branches](research/INV-02/F4_PILOT.md): [training missed the extreme points](research/INV-02/F4_LEARNING.md); fixed for k = 2, close for k = 4 and not for k = 6, where the verifier is also a limit, and the central prediction Q2 must be reconsidered. [With and without weights](research/INV-02/ACCESS.md): no difference shown when looking for a hidden branch. Evaluation not approved |

## Next steps

| Step | Work | Status |
|------|------|--------|
| INV-01.01 | Full-text reading and synthesis of 12 papers ([synthesis](papers/NDL-H001_synthesis.md)) | Done |
| INV-01.02 | Statistical originality audit of certified sparse interaction recovery ([bibliographic](papers/NDL-H001_originality.md), [mathematical](papers/NDL-H001_math_audit.md)) | In progress |
| INV-01.03 | Walsh and Möbius foundations ([10 labs](research/INV-01.03/README.md)) | Done (educational) |
| INV-01.04 | Benchmark with planted interactions (incl. linear/sigmoid output controls) ([design](research/INV-01.04/DESIGN.md), [results](research/INV-01.04/RESULTS.md)) | Evaluated and repeated with the same verdicts: Pr4, Pr5, Pr7 confirmed; Pr1, Pr2 refuted; Pr3, Pr6 inconclusive. AI review of Appendix A found no error ([review](research/INV-01.04/APPENDIX_A_REVIEW.md)). External validation pending: proof review by a mathematician and independent reproduction |
| INV-01.05 | SPEX and LASSO-Walsh (Epistatic Circuits) on planted functions and GPT-2 small ([design](research/INV-01.05/DESIGN.md), [results](research/INV-01.05/RESULTS.md)) | Evaluated and audited: Pr2, Pr5 confirmed; Pr3 refuted on the tested budgets; Pr4 refuted (partial reproduction); Pr1 inconclusive. SPEX's published results were not reproduced. Independent reproduction pending |
| INV-01.06 | Check of the reproducibility issues found in the synthesis | Suspended; partial evidence in the [results of INV-01.05](research/INV-01.05/RESULTS.md) |
| INV-01.07 | Can interventions give us the program a small network runs? H001 v3 was not formulated ([results](research/INV-01.07/RESULTS.md)) | Suspended. Negative for the methods tried; no definitive evaluation was run. Open: [K5](research/INV-01.07/K5_DETECTOR.md), a false mechanism that the published detector does not see. **Reopened only for [H4](research/INV-01.07/H4.md)**, the order of the computation whatever the representation (210 of 210 hand-built networks right; it does not decide with curved redundancy or noise). [Trained networks](research/INV-01.07/H4_LIMITS.md): it finds the order in 30 of 30 networks trained by parts, and no stages in 30 of 30 trained from zero; whether these have none or H4 does not see them is open. [Curved redundancy](research/INV-01.07/H4_CURVED.md): no criterion can resist all of it (proof); a repair test was tried and rejected, it sees what is stored and not what is used. [When stages appear](research/INV-01.07/H4_WHEN.md): with a very narrow layer, 29 of 98 networks trained from zero find an order by themselves (25 join a and b first), 0 of 60 without it. [Use and cost](research/INV-01.07/H4_COST.md), the program can replace the first layers in 16 of those 29, criterion (80 %) not met: at least 15 follow it for one sign of c only and the median of H4 hid it; that the cheapest order wins failed its first test. [Regions](research/INV-01.07/H4_REGIONS.md): paused, development unfinished; the search finds the sign of c by itself, and still nothing in 8 wide networks. **Now:** [from a network to a program without it](research/INV-01.07/EXTRACT.md), design, not run. New and small: [H1](research/INV-01.07/SHARES_H1.md), bounds that refute mechanisms (passed on hand-built networks; useless with much redundancy, wrong under rotations), from the [review of the objective](papers/objective_2026-12-23.md) |
| INV-01.08 | Own method | Not started |
| INV-01.09 | Independent validation and publication | Postponed until there is a contribution to defend |

Later investigations are added only when work on them starts.
