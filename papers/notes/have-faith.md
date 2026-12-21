# Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms
- **Citation:** Michael Hanna (ILLC, University of Amsterdam), Sandro Pezzelle (ILLC, University of Amsterdam), Yonatan Belinkov (Technion). The arXiv comments field says "COLM 2024". v1 is dated 26 Mar 2024 and v2 is dated 15 Jul 2024. I read v2, the latest version. URLs: https://arxiv.org/abs/2403.17806 and https://arxiv.org/html/2403.17806. Licence: CC BY 4.0.
- **What was read:** The full text of the arXiv HTML version (v2): the abstract, sections 1–6, the references and appendices A–K. **Limitation of this reading:** the figures are images. I could read their captions and the values the authors state in the text, but **not the plotted curves themselves.** Any value that exists only in a figure (Figs. 3, 4, 5, 7–14) is marked "not verified". I did not read the PDF or the TeX source. I did not check the code repositories beyond their GitHub metadata.

## Problem
In the circuits framework, finding which edges matter usually means a causal intervention on every edge, and that scales badly. GPT-2 small alone has 32,491 edges (§1). Edge attribution patching (EAP; Nanda 2023) approximates all edge effects with two forward passes and one backward pass. Its circuits had been validated mainly by **overlap** with circuits found by hand (Syed et al. 2023). The paper asks two questions:
1. How **faithful** are EAP circuits?
2. Does overlap imply faithfulness, either within a task or across tasks?

To address the first, it proposes EAP-IG, which brings integrated gradients into EAP.

## Method
**Computational graph (§2).** The nodes are attention heads and MLPs. The input of a node $v$ is the sum of the outputs of all upstream nodes $u$ that have an edge $(u,v)$.

**Task.** A task is a set of clean/corrupted minimal pairs $(s, s')$ plus a metric $M$ (logit diff or prob diff). The loss is $L=-M$, or KL divergence.

**Faithfulness intervention (§2).** For each node $v$, the circuit indicator is $i_e\in\{0,1\}$ and the patched input is
$$\text{input}(v)=\sum_{e=(u,v)\in E_v} i_e\, z_u + (1-i_e)\, z'_u$$
Here $z_u$ is $u$'s output on the *current, partially corrupted* forward pass, and $z'_u$ is its output on the corrupted input. Ablation type: **activation patching with corrupted counterfactual inputs**. The authors mention mean ablation and zero ablation but do not test them.

**Normalised faithfulness (§4.2).** With $b$ = clean performance and $b'$ = corrupted performance of the full model, a circuit with performance $m$ scores
$$\frac{m-b'}{b-b'}$$

**EAP (Eq. 1):**
$$\Delta L(e)\approx (z'_u-z_u)^\top \nabla_v L(s)$$

**EAP-IG (Eq. 3).** Integrated gradients along the straight line between the corrupted and clean **input embeddings**, with $m$ steps:
$$(z'_u-z_u)\,\frac{1}{m}\sum_{k=1}^{m}\frac{\partial L\!\left(z'+\tfrac{k}{m}(z-z')\right)}{\partial z_v}$$
- Unlike EAP, it can be used with a KL loss. EAP's KL gradient on the unpatched clean input is zero (§3).
- They use $m=5$ (App. C).

**Variants compared (App. D):**
- Marks et al. (2024): interpolation in activation space, done sublayer by sublayer (Eq. 4). Its cost grows with depth.
- Miller et al. (2024) / AutoCircuit `mask_gradient_prune_scores` (Eqs. 5–6).
- Clean-Corrupted baseline (Eq. 7): $(z'_u-z_u)^\top(\tfrac12\nabla_vL(s)+\tfrac12\nabla_vL(s'))$.

**Circuit selection (App. E).** A greedy procedure, which the authors compare to Dijkstra:
1. Start from the logits.
2. At each step, add the edge with the largest **|score|** whose child is already in the circuit, together with its parent node.
3. Afterwards, recursively prune nodes with no parent or no child.

Edges are ranked by absolute value so that negatively important components are kept. The authors say the exact max-flow version of the problem is "likely NP-hard"; they give no proof.

**Computational cost:**
- EAP: 2 forward passes and 1 backward pass.
- EAP-IG: about $m$ times EAP, i.e. 5 forward and backward passes over the data (App. C).
- Activation patching: one intervention per edge. The authors call it slow; no wall-clock time is given.
- Faithfulness evaluation is the bottleneck in large models, because its cost grows with the number of nodes in the circuit (App. K).

**Assumptions (implicit):**
- Clean and corrupted activations are close, which is the authors' explanation for why few IG steps suffice (App. C).
- Scoring each edge independently is enough.
- The metric captures the behaviour of interest.

## Experimental setup
- **Models:**
  - GPT-2 small (main experiments).
  - GPT-2 XL (1.5B) and Pythia-2.8B (App. K). These runs omit activation patching and evaluate faithfulness on only 100 examples per task.
- **Tasks and datasets (§4.1, App. A, App. I):**

| Task | Metric | Size |
|---|---|---|
| IOI | logit diff | 1000 sentences, from Wang et al.'s generator |
| Gender-Bias | logit diff | 986 inputs, filtered from 2704 made with Vig et al.'s code |
| Greater-Than | prob diff | 1000 sentences |
| Capital-Country | logit diff | 190 examples |
| SVA | prob diff | 2000 examples sampled from Newman et al. 2021 |
| Hypernymy | prob diff | 198 inputs, keeping only those where GPT-2 small's prob diff ≥ 0.1 |
| Greater-Than (Price), Greater-Than (Sequence), Country-Capital | prob diff, prob diff, logit diff | used only in the cross-task analysis; sizes not verified |

- **Baselines:** EAP, activation patching (the "ground truth" being approximated), EAP-IG-KL and activation-patching-KL.
  - App. D adds: EAP-IG with m=2, the Marks et al. variant, the Miller et al. variant and the Clean-Corrupted baseline.
  - App. B adds: overlap with circuits found by hand (IOI, Greater-Than).
  - Not compared: ACDC, AtP*, Ferrando & Voita. The authors say they could not compare against the last two.
- **Metrics:**
  - Normalised faithfulness at $n = 30, 40, \dots, 100, 200, \dots, 1000$ edges, extended to 2000 when no circuit is faithful at 1000.
  - Pearson and Kendall correlation with activation-patching scores.
  - Ranking overlap $|X[{:}n]\cap Y[{:}n]|/n$ for $n=1..400$.
  - Node and edge IoU.
  - Hypergeometric significance test for overlap (App. H).
  - Cross-task faithfulness.
  - Node and edge recall (App. J).
- **Ablation type:** corrupted-input patching only.
- **Target:** circuits holding 1–2% of edges that recover ≥85% of performance.
- **Seeds / variance / confidence intervals:** not reported (not verified).
- **Compute and hardware:** not reported. Implemented in TransformerLens.

## Main results
- **Baselines (Table 1, App. A), clean / corrupted, GPT-2 small:**

| Task | Clean | Corrupted |
|---|---|---|
| IOI | 3.80 | 0.03 |
| Gender-Bias | 0.88 | −3.22 |
| Greater-Than | 0.81 | −0.46 |
| Capital-Country | 6.12 | −6.72 |
| SVA | 0.16 | −0.16 |
| Hypernymy | 0.21 | −0.07 |
| Greater-Than (Price) | 0.65 | −0.24 |
| Greater-Than (Sequence) | 0.90 | −0.75 |
| Country-Capital | 6.78 | −6.86 |

- **Faithfulness (Fig. 3, §4.3):**
  - **IOI:** Activation patching passes 0.8 quickly, while EAP and EAP-IG plateau at about 0.6. This holds with logit diff but not with KL.
  - **Gender-Bias:** EAP and EAP-IG fall slightly short, only for n ≤ 500, and still exceed 0.8.
  - **Greater-Than:** EAP-IG beats EAP by about 0.1 at small n.
  - **Capital-Country:** EAP-IG beats EAP by ≥0.2 at every n.
  - **SVA:** The EAP circuit is completely unfaithful until n=1000. At n=100 and 200 it is pruned to nothing. At n=1000 it is pruned to 807 edges, against 916 for EAP-IG and 970 for EAP-IG-KL. The cause is a missing input→MLP0 edge.
  - **Hypernymy:** By n=2000, EAP-IG-KL is fully faithful while EAP is about halfway. Neither activation-patching circuit reaches that level, and the authors flag possible missing negative heads.
  - Exact per-n curve values: not verified (figure only).
- **Why EAP-IG works (§4.4, Fig. 4, App. F):**
  - The Pearson correlation of EAP-IG with activation patching is "consistently high (above 0.8)". EAP's is always lower. All are p<0.01.
  - EAP-IG has **worse** Kendall correlation with activation patching than EAP does.
  - EAP-IG has no consistently lower approximation error. The difference between the two is dwarfed by the size of the errors themselves.
  - EAP-IG has higher top-n ranking overlap only at small n (<50).
- **Steps (App. C, Fig. 7):**
  - m=2 fails on Greater-Than and mimics EAP's spike on IOI.
  - Every m>2 gives similarly high faithfulness. m=3 would suffice, and m=5 was used.
- **Variants (App. D, Fig. 8):**
  - EAP-IG performs about as well as the slower Marks et al. variant.
  - It beats the Miller et al. variant on every task except IOI.
  - **The Clean-Corrupted baseline is strong: EAP-IG beats it only on SVA.**
  - EAP-IG with m=2 does worse than both m=5 and Clean-Corrupted.
- **Overlap with hand-found circuits (App. B, Fig. 6):**
  - IOI: edge precision/recall is similar for EAP and EAP-IG. On nodes, EAP-IG is better at first and slips at high recall.
  - Greater-Than: EAP-IG dominates on both precision and recall.
- **Overlap ≠ faithfulness, within a task (App. G):**
  - The smallest EAP circuit for IOI containing ≥90% of the hand-found circuit's nodes has **0% faithfulness**.
  - For Greater-Than, the equivalent circuit is **51% faithful**.
  - On SVA, the EAP circuit's node/edge IoU with the activation-patching circuit exceeds EAP-IG's around n=250, yet EAP's faithfulness is poor there.
- **Across tasks (§5, Fig. 5, App. I–J):**
  - Circuits used: the smallest ≥85%-faithful circuit per task. For the three extra tasks these were EAP-IG-KL circuits of 300, 200 and 300 edges.
  - Node IoU is at least about 0.25 for every task pair; edge IoU is often 0.05–0.15.
  - Greater-Than variants: node IoU ≥0.6. Capital-Country ↔ Country-Capital edge IoU: about 0.4.
  - Correlation between faithfulness and node IoU: r=0.86. With edge IoU: r=0.83. Both p<0.001.
  - Regression R²: 0.74 (node), 0.70 (edge), 0.74 (both).
  - **Counterexample:** node IoU between Capital-Country and Hypernymy is 0.58. The Hypernymy circuit is 0.61 faithful on Capital-Country, but only 0.2 in the reverse direction. The Greater-Than (Price)/(Sequence) pair has a similar IoU of 0.64, yet high faithfulness both ways.
  - Asymmetric node/edge recall (App. J) captures some trends but overestimates similarity, for example between Greater-Than and Hypernymy.
- **Larger models (App. K, Figs. 13–14):**
  - Where EAP and EAP-IG differ, EAP-IG is better.
  - Hypernymy is still hard.
  - The total failure seen on SVA disappears, though very low n was not tested.

## Hypotheses and claims
| Claim | Evidence | Status (as reported) |
|---|---|---|
| EAP-IG circuits are as faithful as or more faithful than EAP circuits | Fig. 3 (6 tasks), Figs. 13–14 | Supported |
| EAP-IG matches activation-patching circuits | IOI plateau at about 0.6 vs >0.8; Gender-Bias gap for n≤500 | **Falsified** for IOI (logit diff); mixed elsewhere |
| EAP-IG works because it approximates patching scores more accurately | App. F: no consistently lower error; worse Kendall correlation | **Falsified** |
| EAP-IG gets the top (critical) edges right | Pearson >0.8; top-n overlap higher only for n<50 | Supported, weakly |
| IG needs many steps (20–300) | App. C: m≥3 suffices | Falsified for this setting |
| The interpolation path matters | App. D: Clean-Corrupted ≈ EAP-IG except on SVA | **Largely not supported**; a negative result for the IG motivation |
| EAP-IG beats other IG variants | App. D: about equal to Marks et al.; beats Miller et al. except on IOI | Partially supported |
| High node overlap with hand-found circuits implies faithfulness | App. G: 90% node recall gives 0% (IOI) and 51% (Greater-Than) | **Falsified** |
| Cross-task overlap predicts cross-task faithfulness | r=0.86, but counterexamples at moderate IoU | Inconclusive: holds only at the extremes |
| Asymmetric recall predicts faithfulness | App. J | Not supported |
| EAP-IG circuits are *complete* | §6: "We would like to prove…" | Not tested |
| Results transfer to models of 1.5–2.8B | App. K, no activation-patching reference, 100 examples | Supported, with a reduced protocol |
| Mean ablation would give similar results to patching | §2, stated as a belief | Not tested |

## Limitations stated by the authors
- Activation-patching circuits are themselves imperfect, because they score edges independently (§4).
- Hypernymy: EAP-IG-KL may miss heads that contribute negatively (§4.3).
- There is room for improvement over EAP-IG, as IOI shows.
- The faithfulness test (patching with corrupted inputs) is not universal. Zero ablation and mean ablation were not tested (§2).
- No comparison with Ferrando & Voita or AtP*, because those works were contemporaneous and had no public code (fn. 3).
- Completeness is not measured and is hard to test. Random-ablation tests are costly and ill-defined (§6).
- Overlap metrics ignore which edges overlap. The authors suggest weighted graph edit distance and publishing edge scores (§6).
- In large models, faithfulness evaluation is the bottleneck. This led them to drop activation patching and use 100 examples (App. K).
- The IOI hand-found reference circuit treats MLPs ambiguously, which biases the overlap assessment (App. B).
- The greedy search is approximate. The exact max-flow subgraph is "likely NP-hard" (App. E).

## Limitations we identify
- **No error guarantees.** The faithfulness scores are point estimates on a fixed dataset. There are no confidence intervals, no seeds and no variance across example subsets. Hypernymy has only 198 examples and Capital-Country only 190, and App. K uses 100 examples, so differences of about 0.1 (Greater-Than) may not be robust. Not verified.
- **Faithfulness is a single aggregate.** Normalising by $(b-b')$ is unstable when the clean–corrupted gap is small. SVA's gap is 0.32 prob diff and Hypernymy's is 0.28 (Table 1). Faithfulness above 1, and cancellation between examples, are possible and not discussed.
- **Interactions are ignored.** Every scorer (EAP, IG, activation patching) is a first-order, per-edge attribution. Circuit performance is a non-additive function of the edge set. The SVA "input→MLP0" failure and the poor Kendall correlation fit strong interactions or saturation. The paper does not quantify interaction effects. This is the gap most relevant to NDL.
- **The IG motivation is weakened by the authors' own results.** Clean-Corrupted ≈ EAP-IG, and m=3 is enough. The gain may come from simply averaging two gradients, not from integration along the path. No ablation isolates this.
- **The choice of metric changes the conclusions.** IOI behaves very differently under logit diff and KL. KL circuits sometimes look "better" than activation patching, which suggests they optimise the evaluation proxy. The authors mention this caution only for Hypernymy.
- **Greedy selection is confounded with the scorer.** Faithfulness depends on scores + greedy search + pruning together. The paper does not report how each scorer would do under an oracle or alternative selection, nor sensitivity to the selection rule (App. G admits the edge order differs from the ranking).
- **No minimality or uniqueness check.** Many different circuits could reach the same faithfulness, and the paper does not test this. The authors themselves note completeness is open.
- **Cross-task analysis depends on chosen sizes.** It uses one circuit size per task. The large Hypernymy circuit's "faithfulness" on other tasks is largely a size effect. The 0.86 correlation comes from about 9×9 pairs that are not independent, so the p<0.001 is likely overstated.
- **Untested regimes:** neuron or SAE-feature granularity, models trained from scratch with a known ground-truth circuit, other corruption distributions, and positional (per-token) edges.
- **Missing baselines:** ACDC, AtP*, random edge sets of equal size, and edge-mask learning methods.

## Code and reproducibility
- **Experiment code:** https://github.com/hannamw/eap-ig-faithfulness. GitHub metadata shows **no licence file** (`license: null`); last push July 2024; description "Code for 'Automatic Circuit Finding and Faithfulness'". Completeness not verified, since I did not inspect the contents.
- **Library:** https://github.com/hannamw/eap-ig. **MIT** licence; still maintained (last push May 2026). It implements EAP, EAP-IG and other circuit-finding methods.
- **Dependencies:** TransformerLens; GPT-2 small, GPT-2 XL and Pythia-2.8B (public weights).
- **Data:**
  - IOI and Greater-Than come from public generators.
  - Gender-Bias uses Vig et al.'s code.
  - SVA comes from Newman et al. 2021.
  - Hypernymy comes from Van Overschelde et al. 2004 category norms.
  - Capital-Country was built by the authors.
- **Hardware:** not stated. My estimate: GPT-2 small (32,491 edges) is feasible on one GPU, and EAP/EAP-IG may be feasible on CPU. Full activation patching over every edge on 1000 examples is heavy on CPU. GPT-2 XL and Pythia-2.8B need a GPU. Cost not verified.
- **Missing for exact reproduction:** seeds, data splits and filtering scripts (whether the repo has them is not verified), and runtime figures.

## Relevance to NDL-H001
**What it already covers:**
- A cheap screen with only about 2 to 5 forward and backward passes, against one intervention per edge for activation patching. Its key negative lesson: score accuracy ≠ circuit quality, and overlap ≠ faithfulness. Any NDL recovery claim must be judged by intervention-based faithfulness, not by overlap with a reference.
- It gives concrete failure cases to use as test cases:
  - IOI under logit diff.
  - SVA with a missing input→MLP0 edge.
  - Moderate-IoU asymmetry across tasks (0.58 IoU, faithfulness 0.61 vs 0.2).

**What it does not cover:**
- **No guarantees.** There are no recovery-error bounds, confidence intervals or sample-complexity statements.
- **No detection of insufficient evidence.** Nothing flags that a circuit or score set is untrustworthy. The authors find failures only by comparing against expensive activation patching.
- **No higher-order interactions.** All scorers are per-edge, first-order approximations. No Fourier/Walsh–Hadamard or Shapley-style interaction recovery appears, so the paper cannot explain *why* first-order scores fail.
- No adaptive allocation of interventions.

**Possible counterexamples to NDL-H001 suggested by this work:**
- If faithful circuits depend on a few edges whose effect is purely interactive (AND-like, as in the user's two-neuron example where $f(1,1)=f(1,0)=f(0,1)$), then any first-order screen misses them. A sparse interaction recovery method needs interventions that cover those pairs. A "reduced intervention count" claim could fail exactly where the interaction is the mechanism.
- High recovery accuracy on scores (low error or high correlation) may not imply circuit faithfulness, as App. F shows. The guarantee NDL proves must be about the quantity that matters (faithfulness of the selected set), not the coefficient error.

**Experiments a small lab could run on CPU:**
1. **Toy ground truth.** Build small MLPs or 1–2-layer transformers with planted circuits that include pure AND/XOR interactions between components. Compare EAP, EAP-IG, Clean-Corrupted and exhaustive patching against a Walsh–Hadamard/Möbius decomposition over components. Measure recovery of the planted interaction terms and faithfulness per intervention spent.
2. **Interaction test for EAP failures.** On GPT-2 small SVA, which is CPU-feasible with TransformerLens, measure the pairwise interaction $f(1,1)-f(1,0)-f(0,1)+f(0,0)$ for the top edges. Check whether the input→MLP0 failure is explained by saturation or interaction.
3. **Uncertainty on faithfulness.** Bootstrap the examples (e.g. the 190 Capital-Country or 198 Hypernymy examples) to put confidence intervals on normalised faithfulness. Test whether the about-0.1 Greater-Than gap and the cross-task asymmetries survive. Check how small $(b-b')$ inflates the variance.
4. **An "insufficient evidence" detector.** Use disagreement between cheap scorers (EAP vs EAP-IG vs Clean-Corrupted rankings in the top-n), or between metrics (logit diff vs KL), to predict when a circuit will be unfaithful. Validate on the paper's known failures: IOI, SVA at low n, Hypernymy.
5. **Selection sensitivity.** Hold the scores fixed and vary the selection procedure (greedy vs top-n vs random equal-size sets). This separates scorer quality from search quality.

---
Not done in this review: I did not read the plotted figure values, the PDF or the TeX source, and I did not inspect what the repositories contain, so every curve-level number above is marked "not verified". The experiment repository has no licence file, so reusing its code is legally unclear; the MIT-licensed `eap-ig` library is the safer base.
