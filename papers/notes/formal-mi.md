# Formal Mechanistic Interpretability: Automated Circuit Discovery with Provable Guarantees

- **Citation:** Itamar Hadad, Guy Katz, Shahaf Bassan (School of Computer Science & Engineering, The Hebrew University of Jerusalem). The arXiv comment says "To appear in ICLR 2026". arXiv:2602.16823 [cs.LG; cs.LO], v1, submitted 18 Feb 2026. License CC BY 4.0. Version read: v1, HTML rendering (LaTeXML). URLs: https://arxiv.org/html/2602.16823 and https://arxiv.org/abs/2602.16823
- **What was read:** The full HTML text end to end. This covers the abstract, §1–8, Appendices A–H (background, all proofs B.1–B.8, Algorithms 3–4, the toy example, architectures, and input-robustness, patching-robustness and minimality details) and the LLM disclosure. I skimmed the reference list and did not check it entry by entry. **Not accessible as content:** the figures are images, so Fig. 1, 2, 4 and 6–11 are known only from their captions and surrounding text. That includes **Fig. 5(a)/(b)**, the only results for the minimality experiment, so I could not extract numbers for §5.3 and they are **not verified**. I did not read the PDF or the OpenReview version. Differences from a camera-ready version are not verified.

## Problem
Automated circuit discovery (ACDC-style pruning) checks faithfulness on a finite set of sampled inputs, using zero, mean or resample patching. The authors argue that the resulting circuits carry no guarantee over *continuous* domains. Small perturbations of the input, or of the patched activations, can break faithfulness. A secondary problem is that "minimal circuit" is ill-defined, and common greedy algorithms only reach weak forms of minimality. The paper asks two things:
1. Can circuits be *certified* faithful over continuous input regions and continuous patching domains, using neural-network verifiers?
2. Which algorithms provably reach which minimality notion, and under what conditions?

## Method
**Notation (§2.1).** $f_G:\mathbb{R}^n\to\mathbb{R}^d$ has computation graph $G=\langle V,E\rangle$. A circuit is $C\subseteq G$ and its complement is $\overline C=G\setminus C$. Reachable activations are $\mathcal H_G(\mathcal X)$, and the partial version is $\mathcal H_{\overline C}(\mathcal X)$. $f_C(\mathbf x\mid \overline C=\alpha)$ is the circuit run with the complement fixed to $\alpha$. Granularity (neurons, filters, heads) is chosen by the user.

**Def. 1 (input-robust circuit).** For $\mathcal Z=\bigcup_{j=1}^k \mathcal B^p_{\epsilon_p}(\mathbf x_j)$, a fixed patch $\alpha$ and tolerance $\delta$:
$$\forall \mathbf z\in\mathcal Z:\ \|f_C(\mathbf z\mid\overline C=\alpha)-f_G(\mathbf z)\|_p\le\delta .$$

**Def. 2 (patching-robust circuit).** For reference points $\{\mathbf x_j\}$ and a continuous domain $\mathcal Z$:
$$\forall \mathbf x_j,\ \forall\alpha\in\mathcal H_{\overline C}(\mathcal Z):\ \|f_C(\mathbf x_j\mid\overline C=\alpha)-f_G(\mathbf x_j)\|_p\le\delta .$$

**Certification by "siamese" encoding (§3, App. E.1.1, F.1.1, G.1):**
- Input robustness: stack $G$ and a copy $C'$ with a shared input, giving $\mathbb R^n\to\mathbb R^{2d}$. The complement of $C'$ is fixed to $\alpha$. Verify a bound on the logit difference over $\mathcal Z$.
- Patching robustness: two branches with inputs $(\mathbf x,\mathbf z)\in\mathbb R^{2n}$. The complement activations of the circuit branch are wired from the full-model branch evaluated at $\mathbf z\in\mathcal Z$, with $\mathbf x$ held fixed. For numerical stability the circuit input is put in a $10^{-5}$ $L^\infty$ ball. The output is compared with a precomputed $f_G(\mathbf x)$.
- Both properties at once: a "tripled siamese" with three branches (patching branch on $\mathcal B_{\epsilon_p}$, full model on $\mathcal B_{\epsilon_{in}}$, circuit on $\mathcal B_{\epsilon_{in}}$).
- Verifier: α,β-CROWN with branch-and-bound. Queries that time out are "unknown".

**Faithfulness predicate $\Phi(C,G)$** is generic: a sampled MSE/KL threshold, or certified robustness. The experiments use a gold-class logit difference, $|f_G(z)[k]-f_C(z)[k]|\le\delta$. Alternatives in App. E.2.3 are a winner–runner-up margin and $\ell_\infty$ over all logits ("Abs-Max").

**Minimality notions (Defs. 3–6), from weakest to strongest:**
- Quasi-minimal: some element $i$ exists with $\neg\Phi(C\setminus\{i\})$ (from Adolfi et al. 2025).
- Locally-minimal: every single element is critical.
- Subset-minimal: $\neg\Phi(C\setminus S)$ for every nonempty $S\subseteq C$. The text writes $S\subsetneq C$, which taken literally would also exclude $S=\emptyset$; the evident intent is "no proper subset is faithful".
- Cardinally-minimal: minimum $|C|$.

A Boolean XOR toy network (Fig. 3/6, App. C.3) separates all four notions.

**Algorithms:**
- Alg. 1, greedy single pass, starting from $G$ in reverse topological order: remove $i$ if $\Phi(C\setminus\{i\})$ holds.
- Alg. 3, exhaustive repeated passes until nothing changes.
- Alg. 4, binary search over prefix removals (Adolfi et al.).
- Alg. 2, an MHS loop over "blocking sets":
  1. For $t=1..t_{max}$, enumerate subsets $S$ of size $t$ that contain no known blocking set.
  2. If $\neg\Phi(G\setminus S)$, add $S$ to the blocking sets.
  3. Set $C\leftarrow \mathrm{MHS}(\text{blocking sets})$ (RC2 MaxSAT). Return $C$ if $\Phi(C)$ holds.

  Queries inside a level are independent and can be parallelised.

**Theory:**
- Prop. 1: Alg. 1 *visits* a quasi-minimal circuit, and Alg. 3 converges to a locally-minimal one. The proof assumes $\neg\Phi(\emptyset)$ and $\Phi(G)$.
- Prop. 2 (query cost): Alg. 4 uses $O(\log|G|)$ evaluations of $\Phi$, Alg. 1 uses $O(|G|)$, and Alg. 3 uses $O(|G|^2)$.
- Prop. 3: there are infinitely many configurations in which Algs. 1, 3 and 4 miss subset-minimality. The counterexample is $v_1=v_2=\mathrm{ReLU}(x)$, $v_3=x$, $f=v_1-v_2+v_3=x$ on $[0,1]$ with zero patching and $\delta=0$. Removing any one unit breaks equality, but removing the pair $\{v_1,v_2\}$ preserves it. This is a pairwise canceling interaction.
- Def. 7 (monotonic $\Phi$): $C\subseteq C'$ and $\Phi(C)$ imply $\Phi(C')$.
- Prop. 4: if $\Phi$ is monotonic, Alg. 1 returns a subset-minimal circuit.
- Prop. 5/6: $\Phi$ = "input-robust on $\mathcal Z$ AND patching-robust on $\mathcal Z'$" is monotonic if $\mathcal Z\subseteq\mathcal Z'$ and $\mathcal H_G(\mathcal Z')$ is *closed under concatenation*. Closure means that joining partial activations from different inputs stays reachable. Under these conditions Alg. 1 is subset-minimal.
- Prop. 7 (MHS duality, for monotonic $\Phi$): the MHS of all blocking sets is a cardinally-minimal circuit, and conversely. Lemma 2: under monotonicity, $B$ is a blocking set iff $\neg\Phi(G\setminus B)$.
- Prop. 8: Alg. 2's output size lower-bounds the cardinal minimum, and the output is exact for $t_{max}=|G|$.

**Computational cost:** each $\Phi$ call is one verification query, which is NP-hard for ReLU networks (cited to Katz et al. 2017). Timeouts were 45 s branch-and-bound per query for discovery (120 s for CIFAR-10 patching evaluation) and 30 s per query in the MHS experiment. With $t\le 3$, the MHS method needs "thousands of verification calls" per batch (App. G.2).

## Experimental setup
- **Models (App. D, Table 3):**

| Dataset | Model | Granularity | Components | Notes |
|---|---|---|---|---|
| MNIST | FC 784→13→11→10, trained by the authors | neurons | 31 | 95.20% test accuracy, 10,479 parameters |
| GTSRB | CNN, 2 conv layers (16+32 filters) + 2 FC | filters | 48 | from Bassan et al. 2025a |
| CIFAR-10 | ResNet2b from VNN-COMP | filters | 72 | |
| TaxiNet | regression CNN from VeriX | filters | 8 | MSE 0.848, RMSE 0.921 |

  The MNIST component count is inconsistent: App. G.2 says "34 hidden neurons" while Table 3 says 31.
- **Tasks:** classification, plus TaxiNet regression. Vision only, no transformers or language models.
- **Data:**
  - Robustness experiments: at least 100 batches of $k=3$ correctly predicted test inputs from one class. That is 100 batches for CIFAR-10/MNIST, 129 for GTSRB and 100 for TaxiNet, where TaxiNet inputs have absolute error < 0.2.
  - Minimality experiment: 50 MNIST singletons ($k=1$).
  - One circuit per batch.
- **Baselines:**
  - Alg. 1 with a *sampling-based* $\Phi$ (logit difference checked only on the $k$ batch points).
  - Zero patching, and mean patching (means from 100 random training samples).
  - Algs. 1, 4 and 2 compared with each other.
  - No ACDC, EAP, edge pruning or other published circuit-discovery tools.
- **Metric:** circuit size $|C|$, wall time, and "Robustness (%)". Robustness is the fraction of circuits certified robust over the continuous domain by the same verifier, excluding batches where the baseline's check timed out.
- **Ablation type:** zero patching in the input-robustness experiments. Zero, mean and "provable" in the patching experiments. In the provable case the patching domain is activations induced by $\mathcal B^\infty_{\epsilon_p}(\mathbf x)$ around the *same* input, not counterfactual or resample inputs.
- **Hyperparameters:**
  - Input robustness: MNIST $\epsilon=0.01$, $\delta=2.0$; CIFAR-10 $\epsilon=0.015$, $\delta=2.0$; GTSRB $\epsilon=0.001$, $\delta=5.0$; TaxiNet $\epsilon=0.005$, $\delta=0.92$.
  - Patching robustness: CIFAR-10 $\epsilon=0.03$, $\delta=0.1$; MNIST $\epsilon=0.01$, $\delta=0.5$; TaxiNet $\epsilon=0.01$, $\delta=0.92$; GTSRB $\epsilon=0.005$, $\delta=2.0$.
  - Minimality: $\epsilon_{in}=0.01$, $\epsilon_p=0.012$, $\delta=2.0$, $t_{max}=3$.
  - Order: later layers first, lexicographic inside a layer, following Conmy et al.
- **Seeds:** not reported.
- **Compute:**
  - MNIST, GTSRB and CIFAR-10 ran on one 48 GB NVIDIA L40S GPU with a 2-core, 16 GB CPU. TaxiNet ran on a 2-core, 36 GB CPU only.
  - The coverage analysis (App. E.2.4) ran on a 2-core, 16 GB CPU.
  - The MHS experiment used 14 parallel workers, with near-linear scaling claimed.
- **Timeout rates:**
  - Input experiment: 1% MNIST, 1.6% GTSRB, 1% CIFAR-10, 5% TaxiNet.
  - Patching experiment: 12% MNIST, 2% TaxiNet, 6.2% GTSRB, 31% CIFAR-10.

## Main results
- **Table 1 (input robustness, Alg. 1).** Robustness is sampling-based → provable.

| Dataset | Sampling-based robustness | Provable robustness | Size (sampling → provable) | Time (sampling → provable) |
|---|---|---|---|---|
| CIFAR-10 | 46.5±5.0% | 100% | 16.47 → 19.18 | 0.23 s → 2970.85 s |
| MNIST | 19.2±4.0% | 100% | 12.56 → 15.84 | 0.31 s → 611.93 s |
| GTSRB | 27.6±4.0% | 100% | 28.91 → 29.59 | 0.11 s → 991.08 s |
| TaxiNet | 9.5±3.0% | 100% | 5.77 → 6.82 | 0.01 s → 180.00 s |

- **Table 2 (patching robustness, Alg. 1).** Robustness is zero / mean / provable.

| Dataset | Zero | Mean | Provable | Provable size and time |
|---|---|---|---|---|
| CIFAR-10 | 46.4% | 33.3% | 100% | 65.6, 5408.5 s |
| MNIST | 58.0% | 55.7% | 100% | 17.0 (vs 20.0 zero / 19.2 mean), 714.9 s |
| GTSRB | 38.0% | 40.5% | 100% | 34.3, 2907.2 s |
| TaxiNet | 57.1% | 63.3% | 100% | 5.4, 175.7 s |

  CIFAR-10 provable circuits keep 65.6 of 72 filters.
- **Table 8 (ε sweep, input).**
  - MNIST: sampling robustness falls 46.0% → 25.3% → 19.2% → 0.0% for ε = 0.005 / 0.009 / 0.01 / 0.05. Provable size grows 14.51 → 28.75 (out of 31) at ε = 0.05.
  - TaxiNet: 62.2% → 9.5% → 2.0%.
  - CIFAR-10: 73.7% → 58.1% → 46.5%.
- **Table 9 (δ sweep, input):**
  - MNIST: sampling 15.6% / 19.2% / 34.0% at δ = 0.5 / 2 / 3.
  - TaxiNet: 32.1% → 6.1% as δ goes 0.5 → 1.2. Sampling robustness *decreases* with larger δ here, which is counter-intuitive and not discussed.
- **Table 10 (MNIST, alternative metrics):**
  - Winner–runner: sampling 73.0% robust at size 5.18, versus provable at size 12.04. Under this metric the provable circuit is more than twice as large.
  - Abs-Max: sampling 6.0%, sizes 25.55 vs 28.11.
- **Table 11 / Fig. 7 (MNIST coverage).**
  - $|C_p\setminus C_s|$ grows from 2.64 (ε = 0.005) to 16.11 (ε = 0.05), while $|C_s\setminus C_p|$ stays at 0.13–0.81.
  - IoU is about 0.9 at ε = 0.005 and drops toward about 0.5 at larger ε.
  - The percentage column in Table 11 implies a denominator of 34, which conflicts with Table 3's 31 components.
- **Table 12/13 (patching sweeps).**
  - MNIST zero patching goes 87.0% → 1.2% as ε goes 0.005 → 0.05. TaxiNet zero patching reaches 0.0% at ε = 0.05.
  - At small ε the provable circuits are *smaller*, e.g. MNIST ε = 0.005: 11.32 vs 19.87.
- **§5.3 / Fig. 5 (minimality, MNIST singletons).** Results are qualitative only:
  - MHS size lower-bounds circuit size in every run.
  - In some runs Alg. 1 meets the bound exactly, and some MHS circuits are certified faithful.
  - Alg. 4 is fastest but plateaus at larger sizes. Alg. 1 is intermediate. Alg. 2 is slowest but approaches the cardinal minimum.
  - One run produced an empty circuit ($\Phi$ held vacuously) and was excluded.
  - Numeric values are **not verified** (figure only).
- **App. E.2.6/E.2.7:** qualitative Grad-CAM and filter-activation anecdotes on GTSRB and CIFAR-10.

## Hypotheses and claims
| Claim | Evidence | Status as reported |
|---|---|---|
| Verification can certify circuit faithfulness over continuous input domains (Def. 1) | Siamese encoding; Table 1, 8, 9 | Supported (100% certified on non-timeout cases) |
| Verification can certify faithfulness over continuous patching domains (Def. 2) | Patching siamese; Table 2, 12, 13 | Supported |
| Sampling-based / zero / mean circuits are often not robust in continuous domains | Tables 1, 2, 8–13 (e.g., MNIST 19.2%, TaxiNet 9.5%) | Supported (negative result for the baselines) |
| Provable circuits have "comparable" size to sampling circuits | Tables 1, 2 | Supported per authors. Counter-evidence in Table 10 (winner–runner 5.18 vs 12.04) and Table 8 (ε = 0.05: 12.57 vs 28.75) |
| Alg. 1 visits quasi-minimal, Alg. 3 locally-minimal (Prop. 1) | Proof B.1 | Supported (proof) |
| Query complexities O(log), O(n), O(n²) (Prop. 2) | Proof B.2 | Supported (proof) |
| Greedy, exhaustive and binary search can all miss subset-minimality (Prop. 3) | Constructive ReLU counterexample, B.3 | Supported (proof; negative result) |
| Monotonic Φ ⇒ Alg. 1 subset-minimal (Prop. 4) | Proof B.4 | Supported (proof) |
| Combined input+patching Φ is monotonic under $\mathcal Z\subseteq\mathcal Z'$ and closure under concatenation (Prop. 5/6) | Proof B.5 | Supported (proof); closure not tested empirically |
| MHS of blocking sets = cardinally-minimal circuit (Prop. 7); Alg. 2 gives a lower bound (Prop. 8) | Proofs B.7, B.8; Fig. 5(a) | Supported (proof + qualitative experiment) |
| Alg. 2 sometimes recovers the exact cardinal minimum in practice | Fig. 5(a) "some MHS circuits are certified" | Supported qualitatively; counts not verified |
| Trade-off: Alg. 4 fast/weak, Alg. 1 middle, Alg. 2 slow/strong | Fig. 5(b) | Supported qualitatively |
| Robustness advantage is not tied to one output metric | Table 10 (MNIST only) | Supported per authors (one dataset) |
| Provable circuits largely contain sampling circuits | Table 11, Fig. 7 (MNIST) | Supported |
| Provable circuits are more semantically aligned / stable (Grad-CAM) | App. E.2.6, single anecdotes | Presented as suggestive; inconclusive |
| Approach scales as verifiers scale | Argument only (§7) | Not tested |
| Applicability to transformers / LLMs | — | Not tested |
| Probabilistic or statistical guarantees | Named as future work (§7) | Not tested |

## Limitations stated by the authors
- Reliance on neural-network verification queries. Verifiers remain limited for state-of-the-art models, and the authors expect the method's reach to grow as they scale (§7).
- Verification is NP-hard, so some queries time out and are reported as "unknown" (E.1.2).
- The MHS method is combinatorial: thousands of queries per batch even with $t\le 3$, which is why they used singletons and 30 s timeouts (G.2).
- The traversal order affects the resulting circuit (E, citing Conmy et al.).
- The choice of $\epsilon$ matters: too small gives trivial circuits and too large gives off-distribution perturbations (E.2).
- Monotonicity, and therefore subset-minimality and MHS optimality, holds only under the conditions of Prop. 5. Some patching schemes lose monotonicity (App. A).
- Verification remains challenging for transformers and complex architectures (App. A).
- The qualitative analyses are explicitly informal (E.2.6).

## Limitations we identify
- **Circular evaluation.** "Robustness (%)" is measured with the same verifier, domain and metric that the provable method enforces during search. 100% is therefore true by construction. The real empirical content is the baseline failure rate and the size and time cost.
- **Weak baseline.** The sampling baseline checks only the $k=3$ batch points. Missing are a baseline that samples many points in the ball, PGD/adversarial falsification inside $\Phi$ (cheap and possibly near 100%), and published discovery methods (ACDC, EAP, edge pruning). Without these, we cannot tell how much of the gain needs formal verification rather than a better empirical check.
- **Timeout handling.** Robustness statistics exclude batches where the *baseline's* check timed out. As far as I could find, the paper does not say how "unknown" results are handled inside the provable discovery loop (treated as unfaithful, so the component is kept?). Patching timeouts reach 31% on CIFAR-10. **Not verified.**
- **Monotonicity premise is untested in the experiments.** Closure under concatenation of $\mathcal H_G(\mathcal Z')$ is a strong product-set condition. Real reachable sets from an $\ell_\infty$ ball are generally correlated across components. The tripled siamese patches all complement units from a single $\mathbf z'$, which is the joint set, not a product set. So the subset-minimality (Prop. 6) and exact-MHS (Prop. 7/8) guarantees may not formally apply to the reported runs. The "lower bound" in Fig. 5(a) inherits this caveat. Incomplete verification (false "not robust") can also break monotonicity of the *computed* predicate.
- **Narrow patching domain.** "Patching robustness" uses activations from inputs within ε of the same $\mathbf x$. This is a tiny neighbourhood, unlike resample or counterfactual patching in mechanistic interpretability. Zero and mean circuits are then judged on a criterion they were not built for (an apples-to-oranges comparison).
- **Faithfulness is a single gold-class logit difference.** Other logits can drift (Abs-Max: sampling robust only 6%). Guarantees are local around $k\le 3$ points, so nothing certifies behaviour on the task distribution.
- **Scale.** 8–72 components on small vision models. The CIFAR-10 patching circuit keeps 65.6 of 72 filters, so little is pruned. Every discovery takes minutes to about 1.5 h per circuit. Transformers are untested.
- **Inconsistencies:**
  - MNIST component count: 31 (Table 3) vs 34 (G.2 and Table 11 percentages). The architecture has 13+11+10 = 34 non-input neurons.
  - Alg. 2, line 7 writes set union where it should add $S$ as an element.
  - Prop. 7's proof uses $|B'|\le|B|$ where $<$ is meant.
  - The TaxiNet δ-sweep trend (sampling robustness falls as δ grows) is unexplained.
- **Reporting gaps.** No seeds and no variance across orderings. §5.3 has no numeric table. Standard deviations come from 100 batches on a single trained model per dataset.
- **Interaction blindness of greedy search.** Prop. 3 is a canceling pairwise interaction. Blocking sets of size $t$ are essentially an order-$t$ interaction search, but the paper does not frame or quantify interactions, for example through Möbius or Fourier coefficients of $S\mapsto\Phi$ or of the output.
- **Guarantee type.** Guarantees are deterministic worst-case over a region. There is no statistical guarantee over the data distribution, and no treatment of verifier soundness (floating point) beyond the $10^{-5}$ ball.

## Code and reproducibility
- **Repo:** none linked in the HTML or the abstract page. A GitHub search for the title, a topic phrase and the arXiv id returned no repositories. **Not verified** whether code exists elsewhere, e.g. in OpenReview supplementary material.
- **License:** the paper is CC BY 4.0. Code license not applicable or unknown.
- **What reproduction needs:**
  - α,β-CROWN (open source) and RC2 MaxSAT (PySAT).
  - VNN-COMP ResNet2b (public); the GTSRB-CNN from Bassan et al. 2025a and the TaxiNet CNN from VeriX (availability not verified); retraining the MNIST 784-13-11-10 net (architecture given; training details not given).
  - A custom siamese, patching and tripled-siamese wiring as ONNX or PyTorch graphs that the verifier accepts. Not released, so it must be rebuilt.
  - Batch-sampling protocol, ε/δ per dataset, timeouts and traversal order are specified.
  - Hardware: one L40S-class GPU for the CNNs. MNIST and TaxiNet appear feasible on a 2-core CPU (E.2.4 MNIST ran on CPU). Runtimes are about 10 min per MNIST circuit, and MHS needs about 14 workers and thousands of queries.
  - Missing: seeds, how unknowns are treated during discovery, and the mean-patching sample IDs.

## Relevance to NDL-H001
NDL-H001 v2: recover relevant neural interactions with a reduced number of interventions, with explicit guarantees on recovery errors, and detect when the available evidence is insufficient.

**Already covered:**
- *Explicit guarantees:* sound, worst-case certificates that $|f_C-f_G|\le\delta$ over a continuous input and/or patching region. This is stronger than statistical bounds, but local.
- *Intervention budget, as theory:* Prop. 2 gives query counts (log, linear, quadratic) for different minimality guarantees, and Fig. 5(b) shows the time–minimality trade-off empirically.
- *Interactions:* Prop. 3 formally shows that single-component (first-order) greedy search misses pairwise canceling interactions. Blocking sets with MHS (Alg. 2) is a principled order-$t$ search, with a certified lower bound on circuit size.
- *Insufficient evidence:* partially. Verifier "unknown" (timeouts) and the MHS lower bound vs greedy circuit size gap are natural "not enough evidence" signals. The paper does not turn them into an explicit abstain/insufficiency output.

**Not covered:**
- Recovery of interaction *coefficients* (Möbius, Walsh–Hadamard or Fourier terms like $c_{AB}$). The output is a set, not an interaction structure.
- Sample-efficient recovery, compared with sparse-Fourier methods such as SPEX.
- Statistical guarantees under sampling or adaptivity (CIF-style).
- Error bounds on *which* interactions are recovered (precision/recall of components).
- Scale beyond about 72 components, and language models.
- How guarantees behave when monotonicity fails, which is the common case under zero patching.

**Counterexamples and CPU-scale experiments a small lab could run:**
1. **Reproduce Prop. 3 and the lesson example.** Build the 4-node ReLU network and the XOR toy. Compute the full $2^n$ ablation table, its Möbius/Walsh coefficients, and the paths of Algs. 1/3/4/2. Show that greedy failure coincides with large, opposite-sign second-order coefficients. The NDL-INV-01 table $f$ = (0, 10, 10, 10) is the OR-like counterpart: $c_{AB}=-10$, each single removal leaves the output unchanged, and only $\{A,B\}$ is a blocking set.
2. **Monotonicity violation audit.** On a tiny MLP (e.g. the 784-13-11-10 MNIST net, CPU), enumerate or sample pairs $C\subset C'$ and count how often $\Phi(C)\wedge\neg\Phi(C')$ under zero patching, mean patching and the joint (non-product) patching domain. This tests whether Props. 4–8 apply in practice.
3. **Cheap-falsifier baseline.** Replace the sampling $\Phi$ with PGD or random search inside the ε-ball. Measure how often it already reaches certified robustness, and at what fraction of the verifier's cost. This shows whether the formal step is necessary.
4. **Query budget vs interaction recovery.** On small networks (≤ 20 components) where the ground-truth $2^n$ ablation function is computable, compare the number of $\Phi$ or output queries needed by Alg. 2 ($t\le 2,3$) against a sparse Walsh–Hadamard / SPEX-style recovery of the same mask function at fixed inputs. Report recovery error vs number of interventions.
5. **Insufficiency detector.** Use (MHS lower bound, greedy size, unknown-rate) as an abstention rule, and calibrate how often a large gap or many timeouts predicts a wrong or unstable circuit across orderings and seeds.
6. **Ordering sensitivity.** Run Alg. 1 under many random orderings to measure the variance of circuit identity, which the paper does not report.

---
- **Not checked:** I could not read the figure contents (including all of Fig. 5's minimality numbers), the PDF or OpenReview version and its supplementary material, or the references one by one.
- **Risks:**
  - No public code was found, so reproducing the results means rebuilding the siamese verification wiring.
  - The subset-minimality and MHS optimality guarantees depend on a closure-under-concatenation assumption that the experiments do not establish.
