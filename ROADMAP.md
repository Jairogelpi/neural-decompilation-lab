# Roadmap

Statuses are updated only when supporting evidence is committed.

| ID | Investigation | Category | Status |
|----|---------------|----------|--------|
| INV-00 | Anatomy of a Neural Black Box | Foundations | Educational, reproducible |
| INV-01 | Neural Interaction Recovery (from exhaustive ablation to compressed sensing) | Foundations + reproduction | Planned |

## Next steps

| Step | Work | Status |
|------|------|--------|
| INV-01.01 | Full-text reading and synthesis of 12 papers ([synthesis](papers/NDL-H001_synthesis.md)) | Done |
| INV-01.02 | Statistical originality audit of certified sparse interaction recovery ([bibliographic](papers/NDL-H001_originality.md), [mathematical](papers/NDL-H001_math_audit.md)) | In progress |
| INV-01.03 | Walsh and Möbius foundations ([10 labs](research/INV-01.03/README.md)) | Done (educational) |
| INV-01.04 | Benchmark with planted interactions (incl. linear/sigmoid output controls) ([design](research/INV-01.04/DESIGN.md), [results](research/INV-01.04/RESULTS.md)) | Evaluated and repeated with the same verdicts: Pr4, Pr5, Pr7 confirmed; Pr1, Pr2 refuted; Pr3, Pr6 inconclusive. AI review of Appendix A found no error ([review](research/INV-01.04/APPENDIX_A_REVIEW.md)). External validation pending: proof review by a mathematician and independent reproduction |
| INV-01.05 | SPEX and LASSO-Walsh (Epistatic Circuits) on planted functions and GPT-2 small ([design](research/INV-01.05/DESIGN.md), [results](research/INV-01.05/RESULTS.md)) | Evaluated and audited: Pr2, Pr5 confirmed; Pr3 refuted on the tested budgets; Pr4 refuted (partial reproduction); Pr1 inconclusive. SPEX's published results were not reproduced. Independent reproduction pending |
| INV-01.06 | Check of the reproducibility issues found in the synthesis | Pending |
| INV-01.07 | Preregistration of H001 v3, refutation criteria fixed in advance | Pending |
| INV-01.08 | Own method | Pending |
| INV-01.09 | Independent validation and publication | Pending |

Later investigations are added only when work on them starts.
