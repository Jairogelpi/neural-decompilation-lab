# Are We Recovering Mechanisms? Objective-Level Recovery Gaps in Mechanistic Interpretability

- **Citation:** Chuqin Geng, Li Zhang, Haolin Ye, Mark Zhang, Luke Zhang, Xujie Si (University of Toronto / McGill University). arXiv preprint 2610.02098 [cs.LG]. v1 submitted 1 Oct 2026; **v2 (10 Oct 2026) was read**. The arXiv comment says "35 pages, 3 figures". License CC BY 4.0. Venue/peer review: none stated, so treated as an unreviewed preprint. URLs: https://arxiv.org/abs/2610.02098 and https://arxiv.org/html/2610.02098
- **What was read:** The full HTML v2: the abstract, Sections 1–7 (including Limitations) and Appendices A–E, with all table captions, all appendix prose and most table bodies. The text was converted from HTML.
  - **Not accessed or not fully checked:** the figure images (Fig. 1–3; I used only their captions and the numbers quoted in the text); some middle rows of the long tables (Table 13 rows for InterpBench task 111 onward, the tail of Table 15, most of Table 18, and some rows of Table 25), which got cut when displayed; the PDF itself; and the v1 vs v2 differences (not verified).

## Problem
Automated circuit discovery (ACDC, EAP, EAP-IG, Edge-SP) treats recovery as a search problem. It assumes the evaluation objective, intervention-based faithfulness, can tell a better circuit from a worse one. The authors argue that replacing signals outside a circuit (with resampled, mean or zero values) changes the computational environment of the components that are kept. They call this **context distortion**. The question they ask (§1): "Can faithfulness prefer an equally sized circuit that reproduces the model's behavior less well?" A "yes" means an **objective-level recovery gap**: better search cannot fix a wrong preference built into the objective.

## Method
**Circuit and interventions (§2.1).** $M$ is the intact model. $S$ is an edge mask (for Acronym, a head mask). $M_{S,a}$ is the circuit executed under intervention $a\in\{\text{resample},\text{mean},\text{zero}\}$, applied to the excluded connections during the forward pass. Kept components compute normally but receive replaced inputs.

**Validation faithfulness (Eq. 1):**
$$F_a(S)=-\mathbb{E}_{x\in V}\left[D_{\mathrm{KL}}\left(p_M(\cdot\mid x)\,\|\,p_{S,a}(\cdot\mid x)\right)\right]$$
Secondary metrics (Eq. 6, App. A.2), where $P$ is the set of task-correct classes and $N$ the other valid classes:
$$F^{\mathrm{LD}}=\tfrac{1}{|P|}\sum_{j\in P}z_j-\tfrac{1}{|N|}\sum_{j\in N}z_j,\qquad F^{\mathrm{PD}}=\sum_{j\in P}p_j-\sum_{j\in N}p_j$$
PD uses the full softmax with no renormalisation.

**Held-out behaviour (Eq. 2).** This is agreement with the intact model's answers, mistakes included, under **fixed ordinary resampling** on a disjoint test set $T$:
$$Q(S)=\mathbb{E}_{x\in T}\left[\tfrac{1}{|I_x|}\sum_{i\in I_x}\mathbf{1}\{\hat y_{S,\mathrm{resample}}(x,i)=\hat y_M(x,i)\}\right]$$
Greater-Than instead uses semantic accuracy: the predicted ending must be greater than the starting year.

**Misranking (Eq. 3).** Let $B$ be the circuit with higher $Q$ and $W$ the other. The pair is misranked if $Q(B)>Q(W)$ and $F_a(W)>F_a(B)$. Two quantities are reported:
- $\Delta Q=Q(B)-Q(W)$, the behavioural deficit, in percentage points (pp).
- $\Delta F=F_a(W)-F_a(B)$.

**Objective-level gap (Eq. 4).** Discovery targets $S^\star_{F,a}\in\arg\max_{S\in\mathcal S_K}F_a(S)$. If $F_a$ misranks, then even an exact maximiser of $F_a$ fails the $Q$ test.

**Pair rules (App. A.3):**
- Every compared pair has exactly the same executable size.
- Duplicate masks are merged.
- R–C means reference–candidate pairs; C–C means candidate–candidate pairs (same task and same method).
- Rates = strict reversals / all eligible pairs, with $Q$ ties and score ties kept in the denominator.
- Tie tolerance: $|a-b|\le10^{-6}+10^{-6}\max(|a|,|b|)$.
- Paired bootstrap over prompts, 10,000 replicates "wherever we report these intervals".

**Controlled candidates (§3, App. B.2).** Swap $k$ reference components for $k$ excluded ones, with $k=\max(1,\lfloor fK+0.5\rfloor)$, for one edit and for $f\in\{0.05,0.10,0.20,0.50,0.75\}$. 30 seeds per band (seeds 0–19 and 810–819). Candidates are generated before scoring and none are filtered out.

**InterpBench conversion (App. B.1).** Native node-level references are converted to an "outgoing-edge closure". For example, task 113 goes from 30 projected edges to 587 closure edges. The check: identical answers at every scored position, with maximum logit error below $8\times10^{-13}$ (Table 8). `ioi_next_token` is excluded because its closure is unresolved.

**Partial context restoration (§5, Algorithm 1, Eq. 5).** An excluded edge $e\notin S$ is fed the recipient prompt's intact activation $h^M_e(x)$ if $e\in R$, and keeps its original replacement $r_{a,e}(x)$ otherwise.
- Restorable edges (those excluded by either mask) are grouped by receiving node, giving the group set $\mathcal G$.
- Search runs over levels $f\in(0.8,0.4,0.2,0.1,0.05)$ with 10 predetermined draws per level, at most 50 validation trials per case. The first validation success becomes the parent subset for the next level.
- Every validation success is then tested unchanged on held-out prompts. "Repaired" means KL strictly prefers $B$ on both splits.
- $Q$ is not recomputed for the restored hybrids.

**Computational cost:**
- H100 nodes (Trillium), fixed container, 30-minute cap per instance.
- Discovery: 1,680 runs, Edge-SP capped at 300 updates.
- Restoration: at most 50 trials per case.
- Total GPU-hours: not reported (not verified).

## Experimental setup
- **Models:** GPT-2 small (IOI, Greater-Than, Acronym); a 4-layer attention-only model of width 512 (Docstring); 10 InterpBench semi-synthetic transformers (tasks 113, 97, 2, 82, 111, 45, 58, 93, 103, 25).
- **Tasks and reference sizes (Table 1):**

  | Task | Reference size |
  |---|---|
  | IOI | 963 edges |
  | Greater-Than | 235 edges |
  | Docstring | 24 edges |
  | Acronym | 8 heads |
  | InterpBench | 72–587 edges |

- **Data:** per task, 100 validation prompts, 100 disjoint test prompts and a 100-prompt mean bank. Resampling uses 3 donors per recipient, the same for every candidate. Discovery uses 100 separate prompts per seed.
  - Prompt strata: ABBA template for IOI, century strata for Greater-Than, 41-token prompts for Docstring, four-word prompts for Acronym.
  - InterpBench has 9 valid positions per prompt.
- **Baselines / discovery methods:** released implementations of EAP, EAP-IG (30 integration steps), ACDC (circuit taken from its pruning order), and Edge-SP (Adam, learning rate 0.01, sparsity coefficient 1, ≤300 updates, microbatch 4). Each produces a circuit of exactly the reference size. FP32 for mask optimisation, FP64 for InterpBench evaluation.
- **Metrics:** KL (primary), LD and PD for $F$; $Q$ for behaviour; misranking rate; mean, median and IQR of $\Delta Q$; count of failures with $\Delta Q\ge5$ pp.
- **Ablation type:** resample, mean and zero, all three throughout. $Q$ always uses resampling.
- **Seeds:** 30 (0–19 and 810–819).
- **Compute:** H100 nodes, 30 minutes per instance. Totals not reported.

## Main results
**Controlled edits, no discovery algorithm (Table 2, Table 3, Table 12, Fig. 2):**
- C–C misranking under resampling appears in all 14 tasks: 4.4–7.8% for the Human suite, 0.7–16.3% for InterpBench.
- The intervention changes the rate. Greater-Than C–C goes from 4.4% (resampling) to 53.4% (zero). For IOI R–C, mean ablation gives 33.9% and zero gives 3.9%.
- Largest mean deficits: InterpBench task 93 zero R–C, 71.7% rate with a 61.29 pp deficit; Greater-Than zero C–C, 25.52 pp; Acronym zero C–C, 25.48 pp.
- Task 97 has 0% R–C misranking under every intervention, yet C–C misranking is 4.5%, 9.9% and 18.2% (resampling, mean, zero).
- Table 3, failures with deficit ≥5 pp under resampling (C–C): 333 Human (median $\Delta Q$ 1.00 pp) and 1,138 InterpBench (median 0.52 pp). Under zero: median 14.11 pp (Human) and 13.67 pp (InterpBench).
- Edit size does not give a monotone pattern. Docstring zero R–C goes from 23/30 after one edit to 0/30 at 75%. IOI mean R–C goes 2/30 → 25/30 (5%) → 0/30 (50%) (B.4). Greater-Than zero R–C is 26/30 at 50%.
- Across metrics, pooled resampling C–C rates are KL 3.7%, LD 6.1%, PD 5.2% (Table 14). All three metrics misrank the same 5,809 Human and 14,864 InterpBench C–C comparisons; 2,378 and 6,851 of those have deficits ≥5 pp (Table 6).

**Discovery outputs (§4, Tables 4, 5, 17–20):**
- Across the 14 tasks, the four methods produce 1,680 circuits, all of exact reference size (C.2).
- Candidate quality varies widely (Table 4). Task 97: EAP mean $Q$ 25.82%, EAP-IG 100%. Docstring reference $Q$ = 34.00%, while Edge-SP candidates reach 37.19% and ACDC 35.99%.
- Human resampling C–C KL misranking (Table 5): EAP 15.9%, EAP-IG 24.4%, ACDC 20.6%, Edge-SP 13.2%. InterpBench range: 2.5% (EAP-IG) to 16.2% (Edge-SP).
- The intervention shifts the rate: Human EAP-IG goes 24.4% → 46.2% (mean); InterpBench ACDC goes 8.4% → 51.9% (zero). Human Edge-SP under zero has a mean deficit of 11.75 pp.
- Pooled C–C KL rates (Table 20):

  | Suite | Resampling | Mean | Zero |
  |---|---|---|---|
  | Human | 18.0% | 27.6% | 41.2% |
  | InterpBench | 8.7% | 12.0% | 28.9% |

  LD and PD on Human resampling C–C: 16.4% and 17.6%.
- Deficits in discovery misrankings are mostly small (Table 19). Human resampling C–C: 959 failures, median $\Delta Q$ 0.67 pp, only 36 with ≥5 pp. InterpBench resampling C–C: 1,310 failures, median 0.11 pp, 2 with ≥5 pp.
- All three metrics fail together on 1,354 Human and 3,019 InterpBench discovery comparisons, of which 144 and 150 have ≥5 pp deficits (Table 6).

**Context restoration (§5, Table 7, Tables 21–26, Fig. 3):**
- Cohort: 100 persistent misrankings, all with $\Delta Q\ge0.5$ pp (mean 3.36 pp).
- 96/100 repaired: 49/50 Human, 47/50 InterpBench. By intervention: resampling 49/50, mean 23/25, zero 24/25. By pair type: R–C 46/47, C–C 50/53.
- Confirmed repairs by restoration level (Table 7/22):

  | Level | Validation | Held-out confirmed | Median groups | Median sites |
  |---|---|---|---|---|
  | 80% | 92 | 92 | 10 | 283 |
  | 40% | 88 | 87 | 5 | 128 |
  | 20% | 84 | 82 | 2 | 83.5 |
  | 10% | 76 | 66 | 1 | 31 |
  | 5% | 72 | 60 | 1 | 17 |

- If only the first validation success per level is tested, 95/100 are confirmed (D.4).
- Unrepaired cases (Table 25): IOI EAP-IG resampling R–C; 113 ACDC mean C–C; 103 EAP mean C–C; 25 ACDC zero C–C.

**Ties (App. E, Table 28).** Of 30,134 InterpBench discovery C–C comparisons where no metric misranks, 17,130 have tied $Q$.

## Hypotheses and claims

| Claim | Evidence | Status (as reported) |
|---|---|---|
| H1: Faithfulness can prefer an equal-size, behaviourally worse circuit with no discovery algorithm involved | Table 2/3/12: controlled edits, all 14 tasks, all 3 interventions | Supported |
| H2: Misranking happens under ordinary resampling, not only mean/zero | Table 2 (resampling C–C in all 14 tasks); Table 5 | Supported |
| H3: A worse candidate can outscore the known-mechanism reference | R–C reversals in Table 2 (e.g. task 93 zero: 71.7%, 61.29 pp) | Supported |
| H4: Correct R–C ranking does not imply correct C–C ranking | Task 97: 0% R–C, 4.5–18.2% C–C | Supported |
| H5: Misranking grows with edit size | Fig. 2, Table 13: non-monotone (Docstring 23/30 → 0/30) | Falsified / not supported (authors: edit size "alone does not determine" it) |
| H6: Misranking affects real discovery outputs (EAP, EAP-IG, ACDC, Edge-SP) | Table 5/17: Human resampling C–C 13.2–24.4% | Supported |
| H7: It is not an artifact of the KL metric | LD/PD rates similar (Tables 14, 15, 18, 20); all-three failures (Table 6) | Supported |
| H8: Agreement across metrics guarantees a sound choice | 2,378 of 5,809 all-three Human controlled failures have ≥5 pp deficits | Falsified |
| H9: The problem is worse in pretrained LMs than in InterpBench | Table 20 pooled rates and deficits | Supported descriptively; authors decline to attribute the cause to scale or synthetic construction |
| H10: Context distortion contributes to misranking | Restoration repairs 96/100 (Tables 22–26) | Supported (authors say "contributes", not "the only cause") |
| H11: Small context changes can flip preference | 60/100 repaired at 5% (median 1 group, 17 sites) | Supported |
| Restoration is minimal or location-specific; random restorations would not work as well | No matched random controls, no minimality tests (D.3) | Not tested (stated explicitly) |
| Restored hybrids are better circuits | $Q$ not recomputed after restoration (D.2) | Not tested |
| Faithfulness misranks *mechanisms*, not just behaviour | $Q$ is behavioural agreement | Not tested (Limitations) |
| Negative result | 4/100 persistent misrankings unrepaired within budget | Reported |

## Limitations stated by the authors
- $Q$ measures behavioural agreement, not mechanism identity. They show a ranking failure "relative to behavior, not mechanism identity" (§7).
- Context restoration is a diagnostic, not a faithfulness score. Restored signals may supply information the circuit would not compute itself.
- How to isolate a circuit's effect without causing distortion remains open.
- Restoration search looks for sufficient repairs only: no minimality, no location-specificity, no matched random controls (D.3).
- Pairs share circuits and repeat across interventions, so the comparisons are dependent. Rates describe the candidate pools, not independent observations (A.3, App. E).
- The Human vs InterpBench contrast is confounded by differences in tasks, pools and tie frequencies (C.5).
- `ioi_next_token` was excluded because its conversion is unresolved; task 25's 75% band could not be built.

## Limitations we identify
1. **No noise-floor baseline (most serious).** $F$ is computed on $V$ and $Q$ on a different $T$, each with 100 prompts and $Q$ in steps of about 0.33 pp. Some rank flips are expected from sampling noise alone. No null is reported, such as the flip rate between $Q_V$ and $Q_T$, or between $F_V$ and $F_T$. Without it, resampling misranking rates of a few percent with median deficits of 0.11–1.00 pp (Tables 16, 19) cannot be told apart from noise. Persistence on both splits is required only for the §5 cohort, not for the §3–4 rates. Bootstrap intervals are described in A.3, but I did not find them reported for the main rates (not verified).
2. **$Q$ is not intervention-free.** $Q$ itself uses ordinary resampling, so the "ground truth" is computed in a distorted context. Misranking under resampling then compares two resampling-based quantities (KL vs argmax agreement), which partly reduces to "distribution distance vs decision-boundary agreement disagree". The authors acknowledge this in §2.2. A sensible candidate for $Q$ (e.g. agreement under restoration, or a behaviour-and-mechanism metric on InterpBench nodes) is missing.
3. **Possible confound in restoration.** Restoring intact signals on edges excluded by *either* mask gives $W$ edges that only $B$ has, and gives $B$ edges that only $W$ has. A repair can therefore come from giving $B$ the components it lacks, i.e. moving both circuits toward $B\cup W$ or toward the full model, rather than from "fixing context". At 80% restoration (median 283 sites, up to 6,597 at Q3) both circuits get close to the intact model. Without random-subset or matched-size controls, the 96/100 figure is weak evidence for context distortion specifically.
4. **Selection and search.** 100 cases were selected with deficits as low as 0.5 pp, then up to 50 tries per case. Near-tied pairs can flip with small perturbations, so how often random perturbations would flip them is the missing control.
5. **Scale and coverage:**
   - Only GPT-2 small, a 4-layer toy model and InterpBench.
   - No SAE or feature circuits, no larger models.
   - No attribution baselines other than these four methods.
   - No alternative evaluation objectives (e.g. causal scrubbing, interchange-intervention accuracy, MIB scores) compared on the same pairs.
6. **Few distinct candidates.** Several discovery pools are tiny after deduplication (Acronym EAP-IG has 4 masks; ACDC 97 has 5), so some per-cell rates rest on very few pairs.
7. **No size–quality tradeoff.** Matching size exactly removes the sparsity–faithfulness tradeoff that real discovery faces.
8. **No released code, so the results are hard to audit** (see the next section).

## Code and reproducibility
- **Repo URL:** none found in the paper's HTML (no GitHub or code-availability statement). Not verified whether one exists elsewhere.
- **License:** the paper is CC BY 4.0; code license unknown.
- **Completeness:** detailed protocol (seeds, prompt counts, donors, tolerances, hyperparameters, Algorithm 1), but no released masks, candidate pools or prompt splits that I could find.
- **What reproduction would need:**
  - Models: GPT-2 small, the Docstring 4-layer attention-only model, InterpBench models.
  - Released implementations of ACDC, EAP, EAP-IG and Edge-SP, plus an edge-level patching executor (e.g. TransformerLens style) supporting factorised Q/K/V and residual edges.
  - The InterpBench outgoing-edge closure conversion.
  - Compute: H100s were used. The controlled-edit §3 experiment on Docstring and InterpBench (around 100–600 edges, about 150–180 candidates per task) is likely feasible on CPU or a single consumer GPU (estimate, not verified).

## Relevance to NDL-H001
**Already covered:**
- Strong empirical evidence that the *recovery target* depends on the intervention baseline (resample, mean or zero). Any "guaranteed" recovery error that is defined through an interventional score must say which intervention distribution it refers to.
- A clean protocol for judging a scoring rule separately from search: frozen candidates of equal size, pairwise misranking, ties kept in the denominator.
- A diagnostic (partial restoration) for when a score's preference depends on context.

**Not covered:**
- Intervention budget or efficiency (no sample-complexity analysis).
- Interactions among components (no Möbius or Walsh–Hadamard terms; circuits are binary masks).
- Formal guarantees or confidence bounds on misranking.
- Detecting insufficient evidence: no abstention rule, even though ties are frequent (17,130 of 30,134 InterpBench "None" comparisons have tied $Q$). That is exactly where "insufficient evidence" detection is needed.

**Implications and counterexamples for H001:**
- A method can recover the interaction coefficients of $f$ *under baseline $a$* with certified small error and still certify the wrong circuit, if the target $f_a$ itself is distorted. Guarantees need to be stated relative to a target, e.g. "error w.r.t. $f_{\text{resample}}$", and should report how much recovered interactions change across baselines.
- The INV-01 two-neuron example already shows this: with "off" fixed at 0, $c_0=0$, $c_A=c_B=10$, $c_{AB}=-10$. Changing what "disabled" means (mean or donor values) changes the coefficients, and possibly the sign of the interaction.
- A certification that ignores near-ties will report false confidence. H001 should output "insufficient evidence" when $|\Delta F|$ falls inside a bootstrap or confidence-sequence band.

**Small-lab experiments (CPU-scale):**
1. **Noise-floor null for misranking.** On toy MLPs or Tracr/InterpBench-small models, compute misranking between $F$ on $V$ and $Q$ on $T$, alongside flip rates between $Q_V$ and $Q_T$. Test whether the reported resampling rates exceed noise.
2. **Baseline sensitivity of interaction recovery.** Small networks with planted pairwise or 3-way interactions: estimate Möbius / Fourier (Walsh–Hadamard) coefficients under zero, mean and resample ablation with a fixed intervention budget. Measure how far support and sign change, and whether a sparse-Fourier method (SPEX-style) recovers the *same* top interactions across baselines.
3. **Restoration with controls.** Re-run Algorithm 1 against (a) random edge subsets matched in size and (b) restoring only edges in $B\setminus W$ or only in $W\setminus B$, to separate "context repair" from "adding missing components".
4. **Abstention rule.** Add a paired bootstrap or anytime-valid confidence interval on $\Delta F$, in the spirit of the CIF paper the lab plans to study. Refuse to rank when the interval contains 0, and measure how much of the misranking mass that removes vs how many correct rankings it gives up.
5. **Docstring (4-layer attention-only, 24-edge reference).** Probably CPU-feasible (estimate). Reproduce the Table 2 Docstring row (resampling C–C 5.6%, zero 18.6%) as a sanity check before building an H001 method.

---
I read the full v2 HTML. I did not see the figure images, the PDF, or some middle rows of the long tables (13, 15, 18, 25), and I did not check v1. The paper mentions no code repository. Points 1 and 3 under "Limitations we identify" are my own critique, not the authors' claims.
