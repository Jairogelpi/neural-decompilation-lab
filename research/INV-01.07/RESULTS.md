# INV-01.07 · Closing summary

**Status:** 2026-12-22, suspended on 2026-12-23 ([decision](../../papers/decision_2026-12-23.md)); only [K5](K5_DETECTOR.md) stays open. **No definitive evaluation was run.** Everything here is development work: hand-built networks, five trained networks and five untrained ones. No evaluation seed and no T2 network was used.

**Question.** Can interventions on a small trained network give us the program it runs? **Answer: not with the methods tried.**

| Stage | Result | Where |
|---|---|---|
| Rev. 2, whole units | **Negative.** 0.46, below predicting "no change" (0.50). Best grouping found by search: 0.69. One control failed | `DESIGN.md` §8 |
| Diagnosis, learned linear directions | 0.93 on five trained networks. In layer 1: 0.91, against 0.68 for the best rival program | `DIAGNOSIS.md` |
| Rev. 3, which program? | **Stopped.** Four of four controls failed | `DESIGN_R3.md` §8 |
| Rev. 4, is the unused branch stored? | **Stopped.** Two of six controls failed, one of them a false "yes" (0.55 at every number of directions) | `DESIGN_R4.md` §7 |

## What we learned

1. **Whole units were not good pieces** in these networks.
2. **Our program is compatible with the networks, and the rivals tried are not.** That is all the 0.93 shows. It does not show that the networks work that way.
3. **The instrument can create what it looks for.** In K5, where the product is switched off, learned directions made the network act as if it were stored. Present, recoverable and used are three different things, and we did not manage to separate them.
4. **The controls on known networks did their job.** They stopped two designs before any trained network was used, at a cost of minutes.

## Errors of ours worth remembering

- The failure of K1 in the pilot was first blamed on the method; it was the replacement value.
- Revision 3 compared three programs that were identical by construction. It could be seen on paper.
- The limit of 0.50 in revision 4 had no calculation behind it.

## Limits

One architecture, one size, one task. The method is that of DAS; there is no contribution of ours to claim. The failure is of these designs, not proof that mechanisms cannot be recovered.

**H001 v3 was not formulated.** The roadmap reserved this number for it.
