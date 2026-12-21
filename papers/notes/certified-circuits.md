# Certified Circuits: Stability Guarantees for Mechanistic Circuits

- **Citation:** Alaa Anani, Tobias Lorenz, Bernt Schiele, Mario Fritz, Jonas Fischer (MPI for Informatics; CISPA). *Certified Circuits: Stability Guarantees for Mechanistic Circuits.* Published at ICML 2026, according to the arXiv comments field and the repo BibTeX (Proc. 43rd ICML). arXiv:2602.22968 [cs.AI; also cs.CV, cs.CY]. v1 26 Feb 2026, v2 2 Mar 2026, v3 28 May 2026, **v4 4 Nov 2026 (version read)**. License: CC BY 4.0. URLs: https://arxiv.org/html/2602.22968 (v4), https://arxiv.org/abs/2602.22968, https://github.com/AlaaAnani/certified-circuits
- **What was read:** The whole v4 HTML text: abstract, §1–7, impact statement, references, and appendices A (proof), B (setup), C (hyperparameter theory and Algorithm 1/2), D (runtime), E (language), F.1–F.6 (vision). **Not accessible as content:** figures are images. I read their captions and the text that describes them, but no numbers read off plots (Figs. 3, 4, 6, 9–16), because the HTML gives none. I did not read the PDF or the TeX source. I did not compare against v1–v3, so I can't say what changed between versions. The GitHub repo was checked (README and file tree).

## Problem
Circuit discovery methods are brittle. The circuit they find depends strongly on the concept dataset: adding, removing or swapping a few semantically equivalent examples can change it. Such circuits often fail to transfer out of distribution. The paper cites Méloux et al. 2025, Miller et al. 2024, Friedman et al. 2024 and uit de Bos & Garriga-Alonso 2024 for this. The question is whether a circuit captures the concept or just artifacts of one dataset. The paper's goal is a *dataset-level* robustness certificate. For every concept dataset $\mathcal{D}'$ within edit distance $r$ of $\mathcal{D}$, each non-abstaining component's in/out decision is provably unchanged. The authors claim this is the first such certificate. They contrast it with Hadad et al. 2026 (ICLR), which certifies a *fixed* circuit's faithfulness under input perturbations using exact NN verifiers.

## Method
**Setup (§3.1).** The model is a computational graph $G=(\mathcal{V},\mathcal{E})$. Components are $\mathcal{U}\subseteq\mathcal{V}$ (node-level) or $\mathcal{U}\subseteq\mathcal{E}$ (edge-level). The concept dataset is a sequence $\mathcal{D}=(x_1,\dots,x_{|\mathcal{D}|})\in\mathcal{X}^*$. The base algorithm is treated as a black box:
$$A:\mathcal{X}^*\to\{0,1\}^{|\mathcal{U}|}.$$

**Deletion smoothing (§3.2, from RS-Del, Huang et al. 2023).** Draw $\varepsilon_i\sim\mathrm{Bernoulli}(1-p_{\mathrm{del}})$ i.i.d. and keep the subsequence $\mathcal{D}\odot\varepsilon=(x_i\mid\varepsilon_i=1)$. An arbitrary ordering is fixed only to define the Levenshtein edit distance. The authors assume $A$ uses permutation-invariant statistics.

**Smoothed inclusion probability and three-valued decision (§3.3, Eq. 3–4; component-wise abstention as in SegCertify, Fischer et al. 2021):**
$$p_u(\mathcal{D})=\mathbb{P}_\varepsilon\big[A_u(\mathcal{D}\odot\varepsilon)=1\big],\qquad
\tilde A^\tau_u(\mathcal{D})=\begin{cases}1 & p_u>\tau\\ 0 & 1-p_u>\tau\\ \oslash & \text{otherwise}\end{cases},\quad \tau\in[0.5,1).$$

**Theorem 3.1** (cited elsewhere in the text as "Theorem 3.3"; the numbering is inconsistent in the HTML). With confidence $\ge 1-\alpha$, for every $u$ with $\tilde A^\tau_u(\mathcal{D})\in\{0,1\}$ and every $\mathcal{D}'$ with $\mathrm{dist}_{\mathrm{edit}}(\mathcal{D},\mathcal{D}')\le r$, $\tilde A^\tau_u(\mathcal{D}')=\tilde A^\tau_u(\mathcal{D})$, where
$$r=\left\lfloor\frac{\log(1.5-\tau)}{\log p_{\mathrm{del}}}\right\rfloor .$$

**Proof (App. A).** It applies RS-Del (Thm 7 / Table 1 of Huang et al.) to each per-component binary classifier $h_u=A_u$. The general radius is $r^\star(\mu)=\lfloor\log(1+\nu(\eta)-\mu)/\log p_{\mathrm{del}}\rfloor$, and $\nu=\tfrac12$ for binary outputs with symmetric thresholds. $r^\star$ is monotone in $\mu=\max(p_u,1-p_u)$, so a single radius $r^\star(\tau)$ holds for all certified components. The radius depends only on $(\tau,p_{\mathrm{del}})$, not on each component's margin.

**Certified circuit (Eq. 6).** $\mathcal{U}^*=\{u:\tilde A^\tau_u=1\}$. For node-level methods, the edges are those induced between certified vertices. For edge-level methods, the vertices are the endpoints of certified edges. Abstained components are excluded.

**Estimation (§3.4, App. C.3, Algorithms 1–2).**
1. Draw $n_0$ selection masks and pick a guess $\hat c_u$ per component.
2. Draw $n$ fresh masks and count $\mathrm{cnts}_u$.
3. Compute a one-sided binomial p-value for $\hat c_u$ at level $\tau$ (Clopper–Pearson is mentioned).
4. Apply Bonferroni FWER control: certify only if $p_u\le\alpha/|\mathcal{U}|$. Otherwise abstain.
5. Return the masks and $r$.

**Assumptions.** $A$ is permutation-invariant. The guarantee covers the *smoothed* algorithm, not the base $A$. The threat model is edits to the concept dataset; model randomness and input perturbations are not covered.

**Cost.** Naively, $n_0+n$ runs of $A$. App. C.2 gives the theoretical minimum $n$ under perfect agreement with Bonferroni over 3,840 components: 53–154 samples for $\tau\in[0.7,0.9]$. The union bound costs about 2× over per-vertex certification. $n=1000$ certifies $\tau$ up to $\tau^*=0.985$ at $\alpha=0.001$. App. D: caching per-image attribution scores brings the cost to about 2.4× one baseline run (more in Main results). The value of $n_0$ used is **not stated** (not verified).

## Experimental setup
- **Base algorithms (4):**
  - Vision: per-layer top-$K$ over residual-block output channels, scored by relevance (default), activation or rank.
  - Language: EAP-IG (Hanna et al. 2024), top-$K$ edges.
  - For certified circuits, $K$ is the *effective* retained fraction after abstention, averaged across layers. So the certified size is always ≤ the baseline at a fixed target $K$.
- **Vision models and data:**
  - Models: ResNet-101 (main), ResNet-50, ViT-B/16 (App. F.3), torchvision ImageNet-pretrained. ResNet-101 has 256+512+1024+2048 = 3,840 candidate vertices. ViT-B/16 has 12×768 = 9,216 vertices (MLP fc2 output channels, no token positions).
  - Concepts: 100 random ImageNet classes, $|\mathcal{D}_c|=50$ images from the ImageNet **validation** split. ID testing uses "same validation images".
  - OOD: OOD-CV (only 6 classes), ImageNet-A, ImageNet-O, ImageNet-C (defocus blur, severity 2).
- **Language:**
  - Model: GPT-2 Small (HuggingFace).
  - Tasks: IOI, IOI-Hard, Greater-Than. 100 train / 100 ID test / 100 OOD test prompts per task.
  - OOD splits are built by the authors (Table 3): object/place distractors, repeated Q&A detours, pre-answer distractor insertion.
  - Graph: EAP graph (Syed et al. 2023) with 32,491 candidate edges.
- **Metric:** cACC (Eq. 7), the mean over classes of the pruned model's accuracy on that class's concept set. For language, exact next-token argmax accuracy. Compactness is $K$ at peak cACC over a sweep $K\in(0,1]$. Structural stability is per-class vertex IoU between ImageNet-discovered and OOD-rediscovered circuits (Fig. 6).
- **Ablation type:**
  - Vision: **zero ablation** of non-circuit channels at each residual block.
  - Language: "restricting computation to certified-in edges". Whether pruned edges are zeroed or patched with corrupted activations is **not stated** (not verified).
- **Hyperparameters:**
  - Vision: $p_{\mathrm{del}}=0.6$, $\tau=0.95$ ⇒ $r=1$.
  - Language: sweep $\tau\in\{0.85,0.90,0.95\}$, $p_{\mathrm{del}}\in\{0.85,0.95,0.99\}$, best per task/split reported (Table 2).
  - All: $n=1000$, $\alpha=0.001$.
- **Seeds / statistics:** 40 independent certification seeds (App. F.2). Table 5 reports ± uncertainties (the source of the ± is not explicitly stated; presumably over classes) and paired class-level significance tests.
- **Compute:** Intel i7-14700, 62 GiB RAM, one RTX 4090, batch size 50 (App. D).
- **Extra baseline:** "vanilla majority vote", the same $n$ masks with >50% inclusion and no $\tau$ (App. F.5, vision only, figure only).

## Main results
**Table 1** (peak cACC / size $K$; Δ computed on unrounded values):

| Setting | Full | Baseline | Certified | ΔcACC | K base → cert | ΔK |
|---|---|---|---|---|---|---|
| ResNet-101 ID ImageNet | 0.78 | 0.83 | 0.95 | ↑14% | 0.700 → 0.336 | ↓52% |
| OOD ImageNet-A | 0.07 | 0.60 | 0.94 | ↑56% | 0.400 → 0.342 | ↓15% |
| OOD-CV | 0.20 | 0.73 | 0.93 | ↑28% | 0.400 → 0.269 | ↓33% |
| ImageNet-C | 0.57 | 0.72 | 0.92 | ↑28% | 0.700 → 0.416 | ↓41% |
| ImageNet-O | 0.81 | 0.93 | 0.98 | ↑6% | 0.700 → 0.417 | ↓41% |
| GPT-2 ID IOI / IOI-Hard / GT | 1.00 | 1.00 | 1.00 | 0% | 0.300→0.129 / 0.200→0.125 / 0.040→0.010 | ↓58 / 38 / 75% |
| GPT-2 OOD IOI | 0.98 | 0.99 | 1.00 | ↑2% | 0.800 → 0.487 | ↓40% |
| OOD IOI-Hard | 0.79 | 0.85 | 0.91 | ↑8% | 0.300 → 0.297 | ↓2% |
| OOD Greater-Than | 1.00 | 1.00 | 1.00 | 0% | 0.040 → 0.008 | ↓80% |

- **Table 2 radii:**
  - Vision: $r=1$ everywhere.
  - Language ID: IOI $r=9$ ($\tau$ .90, $p$ .95); IOI-Hard $r=42$ (.85, .99); GT $r=50$ (.90, .99).
  - Language OOD: IOI $r=8$; IOI-Hard $r=42$; GT $r=59$ (.95, .99).
- **Table 5 (three vision scorers, ResNet-101):**
  - ImageNet-A cACC gains: relevance ↑56%, activation ↑84% (0.20→0.36), rank ↑20% (0.24→0.28).
  - Rank gives small compactness gains (↓2–18%).
  - OOD-CV rank (0.44→0.46, ↑5%) has no significance marker. All other rows have p<0.05 to p<0.001.
- **§5.2 / Fig. 5:**
  - Digital-watch circuit: cACC ↑26% at a 34% smaller size.
  - Abstained neurons fire on co-occurring cues (hands, wrists); certified-in neurons fire on watch faces and dials. This is qualitative.
- **§5.4 / Fig. 6:**
  - Certified circuits have higher median IoU and tighter spread on rediscovery.
  - The largest stability gains are reported for OOD-CV ("100%") and ImageNet-A ("85%"). The exact IoU values are only in the figure.
  - ImageNet-O shows high variance for both methods.
- **App. F.2:** pairwise IoU across 40 seeds stays above 0.95 even for the 10 least stable classes. The mean over 100 classes is 0.973 ± 0.0015 (95% CI).
- **App. F.3 (ViT-B/16):** certified ≈ baseline. Peak cACC differs by at most about 2 points, with gains of about 2 points on ImageNet-A and OOD-CV at smaller $K$.
- **App. F.4 (larger vision radii):**
  - At $|\mathcal{D}_c|=50$, $r=11$ and $59$ degrade, because only about 0–3 images remain per subsample.
  - At $|\mathcal{D}_c|=1000$, $r=59$ beats the baseline on every dataset (Fig. 13).
  - At fixed $K=0.6$ with $|\mathcal{D}_c|=50$, cACC drops sharply past $r\approx3$ and abstention rises toward 50–75%. At $|\mathcal{D}_c|=100$, cACC is near baseline up to $r=5$. At $|\mathcal{D}_c|=500$, cACC is stable for $r\in[1,11]$ with abstention below 30% (Fig. 14).
- **App. E:** language radii from 8 to 59 at matched or higher cACC. Certified curves saturate 2–10× earlier in $K$. The $r=42/50/59$ curves are "nearly indistinguishable" (Fig. 10).
- **App. F.5:** certified beats majority vote "by a wide margin" on all five vision benchmarks. Majority vote beats the uncertified baseline. Figure only, no numbers.
- **App. D (Table 4, ResNet-101, per class):**
  - Baseline: 1.007 s.
  - Naive certified at $n=1000$: 1007 s.
  - Optimized: 2.420 s (≈416× speedup; decision rule 0.194 s).
  - Majority vote optimized: 2.247 s.

## Hypotheses and claims

| Claim | Evidence | Status (as reported by authors) |
|---|---|---|
| Non-abstaining decisions are invariant for all $\mathcal{D}'$ within edit distance $r$, with prob. ≥ 1−α | Thm 3.1, App. A (reduction to RS-Del + SegCertify), Bonferroni in App. C.3 | Supported (proof) |
| Certified circuits are more sufficient (higher peak cACC) than uncertified ones | Table 1, Table 5, Fig. 3 | Supported for ResNets. Language ID is saturated (0% gain). ViT ≈ baseline (≤ ~2 pts) |
| Certified circuits are more compact | Table 1 (↓2–80%), Fig. 4 | Supported. Small effect for OOD IOI-Hard (↓2%) and rank scorer (↓2–18%) |
| Certified circuits generalize better OOD | Table 1 (ImageNet-A ↑56%, OOD-CV ↑28%), Fig. 3/4 | Supported (vision). Language only ↑2–8% |
| Abstained components are spurious and "actively harmful" | Fig. 5, App. F.6 (qualitative visualizations), cACC rising as K shrinks | Supported by authors, qualitatively only |
| Certified circuits converge to an "invariant core" under shift | Fig. 6 IoU | Supported, except ImageNet-O (high variance for both) |
| Certification is stable across seeds | App. F.2, IoU above 0.95 | Supported |
| Gains come from the τ threshold, not just ensemble averaging | App. F.5 vs. majority vote | Supported (vision only, figure only) |
| Overhead is about 2.4×, nearly independent of $n$ | Table 4 | Supported for cached score-based top-K on ResNet-101 only |
| Large radii are possible without sufficiency loss given enough data | App. E.2 ($r$ up to 59), F.4 | Supported for $|\mathcal{D}_c|\ge500$–1000 (vision) and language |
| **Negative:** large radii on small concept datasets | F.4: $|\mathcal{D}_c|=50$ degrades at $r=11,59$; abstention 50–75% | Reported failure regime |
| **Negative / null:** benefit on ViT | F.3: certified closely tracks baseline | Essentially inconclusive / marginal |
| **Negative / null:** language ID sufficiency | Table 1: 1.00 vs 1.00 | No gain (ceiling) |
| Prior instability comes from components selected inconsistently across dataset variants | §6 discussion | Claimed as "supported". The evidence is indirect |
| Extends to larger LMs, multimodal and sparse-activation architectures | — | Not tested (explicitly open) |

## Limitations stated by the authors
- Certification needs $n$ runs of the base algorithm. Caching keeps the overhead at about 2.4× ($n=1000$, App. D).
- Larger radii need higher $p_{\mathrm{del}}$, which starves the base algorithm on very small concept datasets. Larger $|\mathcal{D}|$ fixes this (F.4, E.2).
- A single sparsity $K$ is used across layers; layer-wise budgets might be better.
- Larger LMs, multimodal and sparse-activation models are not validated.
- Impact statement: certified explanations may be misread as complete. Guarantees are relative to a specific threat model and concept dataset.

## Limitations we identify
1. **Stability is not correctness.** The certificate says a decision is *invariant to dataset edits*, not that the component is causally relevant or that the circuit is faithful. A spurious cue present in nearly every example of $\mathcal{D}$ (e.g., water background) would be certified-in very stably. No ground-truth (planted-circuit) evaluation measures precision or recall of recovered components.
2. **The guarantee applies to the smoothed $\tilde A^\tau$, defined through the unknown true $p_u$.** It does not say the base algorithm's circuit is stable. It also holds only relative to the base algorithm's own biases: a systematically wrong scorer yields a stably wrong circuit.
3. **ID evaluation is in-sample.** B.1 says ID testing uses the *same* validation images used for discovery. The ImageNet ID cACC of 0.95 therefore measures fit, not generalization.
4. **Peak-over-K reporting means oracle selection.** Peak cACC and the corresponding $K$ are chosen per dataset, including OOD test sets. Language $(\tau,p_{\mathrm{del}})$ is tuned per task *and split*, OOD included ("best configuration"). Reported OOD numbers are therefore optimistic.
5. **cACC may reward class collapse.**
   - The metric is accuracy on class-$c$ images only, with no penalty for predicting $c$ on other classes.
   - Pruned circuits beat the full model by large margins (ImageNet-A 0.94 vs 0.07; ImageNet 0.95 vs 0.78). That is consistent with the pruned model being biased toward class $c$ rather than with "better concept capture".
   - No specificity or false-positive metric, logit-difference recovery or KL faithfulness is reported. Language uses argmax over the vocabulary; the answer/distractor logit difference is not reported.
6. **ImageNet-O inconsistency.** It contains classes *not* in ImageNet-1k, yet the paper evaluates "the same 100 classes" and reports full-model cACC of 0.81. How the class labels are defined here is unclear (not verified).
7. **Zero ablation in vision.** Zero ablation is known to push activations off-distribution. There is no mean or resample comparison, and the language ablation type is unspecified.
8. **Missing baselines:**
   - Stability selection (Meinshausen & Bühlmann) and bootstrap/subsample frequency thresholds, conceptually the closest non-certified alternatives.
   - Majority vote is tested only in vision, with no numbers.
   - No ACDC or activation-patching base algorithm. These are where the $n$-run cost is real, because caching per-example gradient scores does not apply to iterative intervention-based search. The 2.4× claim covers only score-caching top-K on ResNet-101.
9. **Per-component marginal decisions only.** Each component is certified independently. There is no notion of joint or interaction structure, no guarantee that the certified set is connected or functional, and no consideration of dependence between components (Bonferroni over 32,491 edges is conservative but valid).
10. **The radius is uniform and coarse.** $r$ depends only on $(\tau,p_{\mathrm{del}})$. In vision $r=1$ is a weak guarantee, one edit out of 50 images. Large radii need $p_{\mathrm{del}}\approx0.99$, so each subsample holds about 1% of the data. Whether the base algorithm is even meaningful on such tiny subsets is a separate validity issue. Behavior on near-empty subsamples (empty $\mathcal{D}\odot\varepsilon$) is not discussed.
11. **Small language experiments.** 100 prompts per split on GPT-2 Small, three tasks, and the OOD splits are the authors' own. Language accuracy is saturated at 1.00, so the language evidence is mostly about compactness.
12. **Minor:** $n_0$ is not given. Theorem numbering is inconsistent (3.1 vs 3.3). Only one run per configuration is reported for the cACC tables, apart from the seed study.

## Code and reproducibility
- **Repo:** https://github.com/AlaaAnani/certified-circuits. As checked on 2026-12-21: no license, about 5 stars, last push 2026-05-28. It contains only README.md and image assets, and the README says **"Code will be released soon."** **No code is available.**
- **To reproduce you would need:**
  - Models: torchvision ResNet-50/101 and ViT-B/16, HuggingFace GPT-2 Small.
  - Vision data: ImageNet val, ImageNet-A/O/C, OOD-CV.
  - A relevance (LRP-style) attribution implementation; which one is not verified.
  - An EAP-IG implementation on the Syed et al. graph.
  - IOI/Greater-Than data generators plus the authors' OOD prompt construction (only examples in Table 3).
  - Hardware: one RTX 4090-class GPU is reported. The CPU-only feasibility of vision experiments is not verified; language experiments on GPT-2 Small are plausibly CPU-feasible with score caching.
- **Unknowns:** $n_0$, the 100-class list, the relevance method details, the language ablation scheme, and the OOD prompt generators.
- **Self-contained enough to reimplement:** the algorithm. The Clopper–Pearson test plus Bonferroni is standard, and RS-Del's radius formula is given.

## Relevance to NDL-H001
**What it already covers**
- **"Detect when evidence is insufficient":** abstention ($\oslash$) is an explicit, statistically grounded "insufficient evidence" output per component, with FWER control (Bonferroni, α = 0.001). This maps directly onto the H001 insufficiency-detection clause.
- **Explicit guarantees:** a formal, high-probability certificate, but on **stability** (invariance to ≤ $r$ concept-dataset edits). It is not a guarantee on **recovery error** relative to the true mechanism.
- **Algorithm-agnostic wrapper:** it can be layered on any recovery procedure H001 develops.
- **Sample complexity:** App. C.2 gives explicit minimum-$n$ curves (53–154 masks for τ ∈ [0.7, 0.9]).

**What it does not cover**
- **Interactions.** Decisions are per component and marginal, so there is no recovery of pairwise or higher-order interactions (Walsh–Hadamard / Fourier coefficients as in SPEX). That is the core of INV-01.
- **Fewer interventions.** It *multiplies* base-algorithm runs ($n_0+n$). The cheapness depends on caching gradient scores; intervention-based (patching/ablation) base algorithms get no such saving, and that is not evaluated.
- **Recovery-error guarantees** with respect to ground truth (precision, recall, coefficient error). It certifies the procedure's consistency, not its accuracy.
- Adaptive sampling (cf. CIF) and guarantees under interventional rather than data-subsampling randomness.

**Possible counterexamples (to test)**
1. **Stable but wrong.** A spurious feature present in 100% of the concept data gets certified-in. Certified ≠ correct.
2. **AND interaction.** Two components matter only jointly ($f = c_{AB}\,ab$, like the INV-01 toy). A marginal top-K scorer may rank both low. Certification then *stably excludes* them, a certified false negative.
3. **OR / redundancy** (the INV-01 table: $f(1,0)=f(0,1)=f(1,1)=10$, so $c_A=c_B=10$, $c_{AB}=-10$). Ablation-based scoring of either neuron alone shows no effect when the other is present. This tests whether certification abstains (good) or stably excludes (bad).
4. **cACC collapse.** A circuit that always predicts class $c$ scores cACC = 1.

**CPU-scale experiments a small lab could run**
- **E1 — planted circuits.** Use toy MLPs (e.g., 2–20 hidden units) with known Boolean structure (AND/OR/XOR, redundancy). Wrap simple base algorithms (activation top-K, single-ablation effect, gradient×activation) with Algorithm 1, and also a Fourier/Walsh–Hadamard base algorithm. Measure precision and recall of certified-in sets against ground truth, the abstention rate, and the false-certification rate as functions of τ, $p_{\mathrm{del}}$, $|\mathcal{D}|$ and $n$.
- **E2 — interaction-level certification.** Apply the same smoothing to *coefficient* decisions (is $|c_S|>\delta$?) instead of component inclusion. This is a direct H001 extension, and it combines the dataset-edit guarantee with sparse-interaction recovery.
- **E3 — intervention cost accounting.** Use an ablation-based base algorithm, where each mask needs fresh interventions. Count interventions versus $n$, then test whether reuse (ablate once per example, recompute per mask) preserves the 2.4× claim.
- **E4 — evaluation hygiene replication.** On GPT-2 Small IOI (CPU-feasible), rerun with held-out ID data, $K$ and hyperparameters fixed on a validation split, a logit-difference metric, and mean versus zero ablation. Compare against a stability-selection baseline (subsample frequency threshold without a certificate) and majority vote.
- **E5 — tiny-subsample regime.** At $p_{\mathrm{del}}=0.99$, measure how often $\mathcal{D}\odot\varepsilon$ is empty or very small and what $A$ returns then. This tests whether large radii are vacuous.

---
I relied on the v4 HTML only. Numbers that exist only in figures are not given, and I did not compare v4 with earlier versions or check the PDF. No code has been released, so none of the reported numbers can be reproduced yet.
