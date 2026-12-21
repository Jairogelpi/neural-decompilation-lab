# Mechanistic Interpretability as Statistical Estimation: A Variance Analysis

- **Citation:** Maxime Méloux, François Portet, Maxime Peyrard (Université Grenoble Alpes, CNRS, Grenoble INP, LIG). arXiv:2510.00845 [cs.LG]. The PDF footer of v4 reads "Proceedings of the 43rd International Conference on Machine Learning … Copyright 2026", so it is presented as an ICML 2026 paper. Versions: v1 2025-10-01, v2 2025-10-02, v3 2026-02-03, v4 2026-05-28. **I read v4.** URLs: https://arxiv.org/html/2510.00845 , https://arxiv.org/pdf/2510.00845v4 , https://arxiv.org/abs/2510.00845 . License: CC BY 4.0.
- **What was read:** The full text of v4, end to end. That covers the HTML main text (§1–§6, Acknowledgements, Impact Statement, References) and the PDF appendix "Additional plots": Fig. 5–8, Tables 3–10, plus the sections "Circuit stability summary", "Variability of exact CMA", "Hyperparameter sensitivity results on all models", "Noise experiment CVs" and "Detailed noise results".
  - **Figures:** I could only read captions and axis text. I could not read plotted values from the figures (Fig. 1–4, 6–8, and the plotted Table 10). Values below that come only from figures are marked as such.
  - **Not compared:** I did not diff v4 against earlier versions.

## Problem
- **Framing:** Circuit discovery is treated as a statistical estimation pipeline built on causal mediation analysis (CMA). The pipeline has three steps:
  1. per-input causal importance scores;
  2. aggregation over a finite dataset;
  3. a discrete selection heuristic.
- **Question:** How stable is each stage, and how much do the following change the circuit that comes out?
  - **Data factors:** bootstrap resampling, meta-distribution shift, paraphrasing, choice of counterfactual.
  - **Method factors:** estimator, aggregation function, ablation type.
- **Thesis:** Even the exact single-input CMA score is "a volatile random variable rather than a fixed property" (Abstract). Approximations (the EAP family) and aggregation amplify this, so reported circuits are unstable point estimates.
- **Distinction the paper keeps (§6.1):** *estimator instability* (what they measure) versus *non-identifiability*. They describe the second as a theoretical property that holds even with infinite samples, and they do **not** claim to prove it.

## Method
**Per-input score: the natural indirect effect (NIE), §3.1, Eq. 1.** The direction is clean→corrupted, which is the opposite of the restoration direction used by ACDC, EAP and EAP-IG (footnote 1):
$$S(e,x,x_{\text{corr}})=\mathbb{E}[Y(x,M_e(x_{\text{corr}}))]-\mathbb{E}[Y(x,M_e(x))]$$
Here $Y(x,m)$ is the output metric $\mathcal{L}$ of $f_\theta$ (logit or probability difference) with input set to $x$ and mediator set to $m$.

**Population target, §3.2.**
- Target: $\mu_e=\mathbb{E}_{(x,x_{\text{corr}})\sim\mathcal{D}}[S(e,x,x_{\text{corr}})]$.
- Estimate: $\hat S(e)$, the empirical mean over a finite $D=\{(x_i,x_{\text{corr},i})\}$. Other aggregators, such as the median, are allowed.
- Circuit: $C=\mathcal{A}(\{\hat S(e)\}_{e\in f_\theta},\Lambda)$, where $\Lambda$ holds the sparsity thresholds or connectivity constraints. **The concrete selection rule and the circuit sizes or thresholds used are not specified beyond "EAP-IG library … default hyperparameters" (§5): not verified.**

**Estimators of $S$, §3.3.**
- **Cost of exact NIE:** stated as $2\times N_{edges}\times N_{samples}$ forward passes. gpt2-small has 32,491 edges (Fig. 6).
- **EAP:** first-order Taylor expansion, $\nabla\mathcal{L}(x)\cdot(M_e(x)-M_e(x_{\text{corr}}))$.
- **EAP-IG (inputs):** gradients averaged over $m$ interpolation steps between $x$ and $x_{\text{corr}}$. The value of $m$ is not given (not verified).
- **EAP-IG (activations):** integration over interpolated activations instead of inputs.
- **Clean-corrupted:** the gradient averaged at only the two endpoints.

**Stability metrics, §3.4.**
- **Structural:** mean and variance of the pairwise Jaccard index, $J(E_i,E_j)=\frac{|E_i\cap E_j|}{|E_i\cup E_j|}$.
- **Functional:** circuit error $\text{CE}(C_i,f_\theta)=\frac{1}{|D|}\sum_{x\in D}\mathbb{1}[f_{C_i}(x)\neq f_\theta(x)]$, and $D_{KL}(P_{f_\theta}\|P_{f_{C_i}})$.
- **Reported for both:** $\mu$, $\sigma^2$ and $CV=\sigma/|\mu|$. They say CE and KL are "highly correlated".
- **Not specified:** how non-circuit edges are ablated when evaluating $f_{C_i}$ (not verified).

**Assumptions:**
- A population-level score exists.
- Edges are scored independently, one at a time. Interaction or joint effects are never estimated.
- Edges are weighted equally in the Jaccard index (acknowledged in §6.3).

## Experimental setup
- **Tasks** (following Hanna et al. 2024; clean/corrupted pairs):
  - IOI: Wang et al. generator; metric is logit difference.
  - SVA: adapted from the Warstadt et al. generator, singular/plural nouns only; logit difference; no paraphrasing for this task.
  - Greater-Than: Hanna et al. 2023 dataset and generator; probability difference.
- **Models:** gpt2-small, Llama-3.2-1B, Llama-3.2-1B-Instruct.
- **Perturbation regimes (§4):**
  - bootstrap, with $n=100$ resampled datasets and the full pipeline re-run on each;
  - meta-dataset: new datasets from the same generator;
  - prompt paraphrasing;
  - intervention definition: Gaussian noise on token embeddings, amplitude in {0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5};
  - methodological: estimator (EAP, EAP-IG-inputs, EAP-IG-activations, clean-corrupted), aggregation (sum or median), ablation type (patching, mean, mean-positional, and zero in Table 9).
- **Figure 1:** 125 gpt2-small Greater-Than circuits with all parameters varied at once. The frequency analysis uses 330 circuits (Fig. 6, Table 3).
- **Exact CMA (§5.1):** gpt2-small only. The text says "restrict ourselves to the IOI dataset", but Fig. 2 is captioned Greater-Than, Fig. 7 is IOI, and §6.3 says IOI and Greater-Than. This is an internal inconsistency.
- **Not reported:**
  - dataset sizes;
  - baselines: there is no random-circuit or null baseline, and no exact-CMA-selected circuit to compare EAP against;
  - seeds and confidence intervals on the stability metrics themselves;
  - compute: only "HPC resources of IDRIS" (allocation 2025-AD011014834).

## Main results
- **Exact CMA variability (§5.1, Fig. 2, Fig. 7):**
  - Exact edge scores have CV ≈ 0.5, meaning the standard deviation is about half the mean.
  - EAP has lower mean and std but a consistently higher CV, often >1. The authors read this as a signal-to-noise ratio below 1.
  - These values come from figures and text only; there is no table of per-edge numbers.
- **Resampling, averaged over models and tasks (Table 1):**

  | Strategy | CE μ | CE CV | Jaccard μ | Jaccard CV |
  |---|---|---|---|---|
  | Bootstrap | 0.440 | 0.123 | 0.561 | 0.335 |
  | Meta-dataset | 0.300 | 0.094 | 0.790 | 0.132 |
  | Paraphrasing | 0.150 | 0.134 | 0.799 | 0.131 |

  I re-averaged the bootstrap rows of Table 4 and the paraphrasing rows of Table 6 and they match (≈0.44 and ≈0.56; ≈0.148). The paraphrasing average excludes SVA.
- **Per model and task, bootstrap (Table 4):**
  - Jaccard μ: Llama-1B and Instruct are 0.42 / 0.33 on Greater-Than and 0.39 / 0.34 on IOI (IOI CV 0.85 / 0.76). gpt2-small IOI is 0.67. SVA is 0.66 / 0.69.
  - The gpt2-small SVA row has CE 0.08 and Jaccard reported as 1.00 with zero variance. Table 9 shows SVA circuits of size 1 for gpt2-small, so this is a degenerate case.
  - gpt2-small Greater-Than is missing from Tables 4–6 and 9, and no reason is given.
- **Meta-dataset (Table 5):** Jaccard ranges 0.51 (Llama-Instruct, Greater-Than) to 0.88 (gpt2 IOI).
- **Paraphrasing (Table 6):** Jaccard ranges 0.64 to 0.89.
- **SVA faithfulness:** CE ≈ 0.74–0.80 for the Llama models in all regimes, so those circuits are largely unfaithful.
- **Model size (§5.2):** The Llama models are less stable than gpt2-small, and instruction tuning does not change stability significantly. Some gpt2-small bootstrap Jaccard distributions are multimodal.
- **Hyperparameters (Table 2 / Table 7, Llama-3.2-1B-Instruct):**
  - Jaccard to the median circuit falls to 0.086 for EAP-IG-inputs (median, patching) on Greater-Than and to 0.071 for clean-corrupted on IOI.
  - CE is nearly constant across configurations (e.g. 0.20 on Greater-Than, except mean-positional at 0.41) while the edge sets differ. Circuit sizes are small: 3–33 edges.
- **Hyperparameters, other models:**
  - Table 8 (Llama-1B): IOI sizes range 5 to 448 edges, with Jaccard as low as 0.016 (clean-corrupted). Greater-Than is mostly "-".
  - Table 9 (gpt2-small): EAP-IG-activations gives Jaccard 0.042 on IOI and 0.000 on SVA (21 edges against 1-edge circuits).
- **Edge frequency (Fig. 6, Table 3; gpt2-small Greater-Than, 330 circuits):**
  - 464 of 32,491 edges appear at least once.
  - 231 appear in ≥10% of circuits, 94 in ≥30%, and 7 in >80%.
  - The most frequent edge is m10→logits at 0.915.
- **Noise amplitude (§5.4, Fig. 4, Fig. 8, Table 10):** The Jaccard CV peaks at a "critical regime" of amplitude ≈ 0.2. The Fig. 8 CV axis spans 0–0.2. I could not read exact values from the plots.

## Hypotheses and claims
| Claim | Evidence | Status (authors) |
|---|---|---|
| Exact single-input CMA scores vary strongly across inputs | Fig. 2 and Fig. 7, CV ≈ 0.5; gpt2-small only | Supported |
| EAP adds approximation noise on top of intrinsic variance | Fig. 2: EAP CV often >1 | Supported (one model, two tasks) |
| Circuits are unstable under bootstrap resampling | Table 1: Jaccard 0.561; Tables 4 and Fig. 3 | Supported |
| Meta-distribution shift or paraphrasing destabilizes circuits more than sampling | Table 1: shift and paraphrasing are *more* stable (0.79 / 0.80) | Falsified (they report the mechanism is "somewhat more robust" to semantic shift) |
| Bootstrap circuits are less faithful | CE 0.440, the highest in Table 1 | Supported |
| Stability degrades with model scale | gpt2 vs Llama-1B, Fig. 3, Tables 4–6 | Supported (two scales; "suggests") |
| Instruction tuning changes stability | Llama-1B vs Instruct | Not supported (no significant change) |
| Different EAP variants converge to the same circuit | Tables 2, 7–9 | Falsified (Jaccard down to 0.016–0.086) |
| Circuits are invariant to perturbation strength | Fig. 4 and Fig. 8, CV peak near 0.2 | Falsified |
| Multimodal Jaccard indicates non-identifiability | gpt2-small violins | Inconclusive ("consistent with", alternatives not ruled out) |
| Instability proves non-identifiability | none | Not tested; explicitly not claimed (§6.1) |
| A weighted stable "functional core" exists | Fig. 6: 7 edges in >80% of circuits | Not tested (listed as a limitation) |
| Non-EAP methods (NAP, HAP, RelP, GIM) are equally unstable | argued, not run | Not tested |
| Bootstrap Jaccard ≥ 0.8 with n ≥ 100 is an adequate stability bar | none | Proposed, called "tentative" |

## Limitations stated by the authors
- Only the EAP family was tested. They argue that the aggregation and selection steps amplify noise for any method, and that GIM may behave differently.
- Exact CMA was run only on gpt2-small (IOI and Greater-Than). Generalizing to other models rests on approximate estimators.
- Only three classic tasks with fairly discrete linguistic rules were used. Fuzzier reasoning or open-ended generation may behave differently.
- The Jaccard index weights all edges equally, which may hide a stable core inside a fluctuating periphery.
- Instability does not equal non-identifiability. Part of it may be finite-sample or approximation error that could be reduced.
- The 0.8 Jaccard threshold is tentative.
- **Future directions they list:** a posterior over circuits (Bayesian structure learning); splitting variance into estimator and intrinsic parts; stability-aware selection (penalizing score variance, shrinkage or robust aggregators).

## Limitations we identify
- **No ground truth.** No model has a planted circuit, so instability cannot be separated from correct recovery of a truly diffuse or redundant mechanism. Low Jaccard might be correct if several edges are interchangeable.
- **Missing baselines:**
  - the expected Jaccard of random or size-matched circuits;
  - circuits selected from exact CMA scores (exact scores are only compared against EAP at the score level);
  - circuit sizes reported together with the Jaccard values.

  The Jaccard index is strongly size-dependent: 1-edge SVA circuits give J = 1.00, and sizes run from 1 to 448 in Tables 8–9. This confounds the model-size claim, because the Llama graphs are much larger than gpt2-small's 32,491 edges.
- **The bootstrap result is counterintuitive.** Bootstrap, which reuses the same data, is *less* stable than fresh meta-datasets. This may reflect different dataset sizes, or duplicate-heavy resamples (about 63% unique samples per bootstrap draw). Dataset sizes are not reported, so this cannot be checked.
- **Many circuits are unfaithful.** CE ≈ 0.66–0.80 (Llama IOI/SVA under bootstrap; SVA in every regime), so "instability" partly measures noise among circuits that fail anyway. Stability and faithfulness are not analyzed jointly.
- **Missing details hurt reproducibility.**
  - the selection rule and threshold;
  - the IG step count;
  - $|D|$;
  - seeds and compute;
  - CE is defined by an indicator whose definition of "$\neq$" (argmax?) is not verified.
- **Missing table entries.** gpt2-small Greater-Than is absent from Tables 4–6, and most of Llama-1B Greater-Than is absent from Table 8, with no explanation.
- **Internal inconsistencies:** which tasks the exact-CMA experiment used (§5.1 text vs Fig. 2); the appendix heading "Variability of exact CMA on the Greater-Than task" sits above IOI content; Table 10 is said to be "equivalent of Table 4"; the noise experiments are referenced as §5.3 instead of §5.4.
- **No uncertainty on the stability metrics.** They are point estimates, without CIs over the 100 bootstraps or across seeds.
- **No guarantees or sample-complexity analysis.** There is no bound linking the score variance (CV ≈ 0.5 to >1) to how many inputs or interventions are needed for a given selection error. The 0.8 threshold is heuristic.
- **Only single-edge effects are scored.** Non-additive interactions are not considered. Redundancy (OR-like) or synergy (AND/XOR-like) between edges would on its own make single-edge NIE scores unstable and selection rules sensitive. This is an untested alternative explanation of the instability.
- **Untested regimes:** models above 1B parameters, non-language models, toy models with known mechanisms, and resample ablation as a separate condition (mean, mean-positional, zero and patching were tested).

## Code and reproducibility
- **Repository:** No repository URL appears in the v4 HTML or PDF; the only GitHub link is meta-llama. Code availability: not verified. They use "the EAP-IG library … default hyperparameters" (the library of Hanna et al. 2024), but no URL or version is given in the paper.
- **Data:** All task generators are public (Wang et al. 2023; Warstadt et al. 2020, adapted; Hanna et al. 2023).
- **What reproduction would need:**
  - gpt2-small and Llama-3.2-1B / -Instruct weights (Llama is license-gated);
  - the EAP-IG library;
  - re-implemented bootstrap, meta-dataset and paraphrase generators;
  - the selection rule and dataset sizes, which must be guessed.
- **Compute:**
  - gpt2-small EAP runs with 100 bootstraps are feasible on a single GPU, and probably on CPU at small $|D|$.
  - Exact CMA over 32,491 edges takes about $2\times32{,}491\times N$ forward passes by their count. That is heavy but possible on GPU for gpt2-small.
  - The Llama-1B sweeps used an HPC allocation.

## Relevance to NDL-H001
**Already covered:**
- Strong empirical evidence that the *estimand* (per-input effect) is broadly distributed and that cheap estimators (EAP) push the SNR below 1. This motivates the "explicit guarantees" and "insufficient evidence" parts of H001.
- A concrete stability protocol: bootstrap with n ≥ 100, pairwise Jaccard, and CE/KL with CV. It can serve as a baseline evaluation and a heuristic flag.
- Evidence that the choice of counterfactual (noise amplitude, mean vs patching) changes the recovered set. Any H001 guarantee must therefore be stated relative to a fixed intervention distribution.

**Not covered:**
- Any reduction in the number of interventions; exact CMA is called prohibitive.
- Any finite-sample guarantee or error bound on recovery.
- Any interactions: only single-edge additive scores are used. There are no Walsh–Hadamard, Fourier, SPEX-style or epistatic terms.
- A principled rule for "insufficient evidence"; only the tentative 0.8 threshold.
- Adaptive sampling.
- Ground-truth validation.

**Counterexample relevant to our INV-01 toy example.** Take an OR-like pair: $f(0,0)=0$, $f(1,0)=f(0,1)=f(1,1)=10$.
- From the clean state with both components on, patching A alone or B alone leaves the output at 10. The single-edge NIE is 0 for both.
- The joint effect is 10, because $c_{AB}=-10$.
- So single-edge CMA ranks both components as irrelevant. Which redundant edge a selection rule picks can flip between resamples, which is the kind of instability this paper measures.
- This toy example is our own, not the paper's.

**Experiments a small lab could run (CPU-scale):**
1. **Planted-circuit toy MLPs or 1–2-layer transformers** with known redundant (OR) and synergistic (AND/XOR) edge pairs. Compare three things:
   - single-edge exact NIE combined with bootstrap Jaccard (this paper's protocol);
   - an order-2 Walsh–Hadamard / sparse Fourier recovery over masks;
   - the true support.

   This tests whether the instability disappears once interactions are modeled.
2. **Sample complexity versus the paper's CVs.** Use synthetic score distributions with CV of 0.5 and of >1. Measure how many inputs a confidence-interval-based selection (empirical Bernstein or another anytime-valid bound) needs before it certifies the top-k edges. Check whether the Jaccard ≥ 0.8 bar agrees with certified recovery.
3. **Calibrate the "insufficient evidence" flag.** On planted models, measure the false-certification rate of (a) the bootstrap Jaccard ≥ 0.8 rule and (b) a confidence-interval-gap rule, as functions of $|D|$ and the number of interventions.
4. **Size-controlled Jaccard baseline.** Compute the expected Jaccard of random circuits at matched size, to re-read Tables 4–9 fairly. This is cheap with no model at all.
5. **gpt2-small replication on one task** (IOI), using EAP-IG with 100 bootstraps. Report circuit size alongside Jaccard, and check whether the 7 edges in >80% of circuits form a stable core under a weighted metric.

---
I could not read values plotted in Fig. 1–4, 6–8 or Table 10, and I did not compare v4 with v1–v3. No code repository is linked in the paper, so reproducing it means guessing the selection rule, the dataset sizes and the IG step count.
