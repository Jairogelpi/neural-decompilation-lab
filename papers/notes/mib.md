# MIB: A Mechanistic Interpretability Benchmark

- **Citation:** Aaron Mueller, Atticus Geiger, Sarah Wiegreffe, Dana Arad, Iván Arcuschin, Adam Belfki, Yik Siu Chan, Jaden Fiotto-Kaufman, Tal Haklay, Michael Hanna, Jing Huang, Rohan Gupta, Yaniv Nikankin, Hadas Orgad, Nikhil Prakash, Anja Reusch, Aruna Sankaranarayanan, Shun Shao, Alessandro Stolfo, Martin Tutek, Amir Zur, David Bau, Yonatan Belinkov. ICML 2025 (the paper carries the ICML keyword and format). arXiv:2504.13151, **version read: v2 (09 Jun 2025)**, [cs.LG]. URLs: https://arxiv.org/html/2504.13151 (HTML read), https://arxiv.org/abs/2504.13151. Code: https://github.com/aaronmueller/mib. Data: https://huggingface.co/collections/mib-bench/mib-datasets-67f55273612ec3067a42a56b. Leaderboard: https://huggingface.co/spaces/mib-bench/leaderboard.
- **What was read:** The full arXiv HTML v2, end to end: abstract, §1–6, impact statement, author contributions, and Appendices A–F including F.5.4 and Table 18. The reference list was only skimmed.
  - **Not accessed / partial:**
    - All figures were seen only through captions and surrounding text. This includes per-layer IIA heatmaps (Figs. 8, 10, 12, 13), the CPR/CMD illustration (Fig. 2), and the leaderboard screenshots (Figs. 5–6).
    - Bold/underline marks in the tables were lost in the HTML-to-text conversion.
    - About 3.3k characters in App. C.3–C.4 (MCQA/ARC example tables, Tables 9–10) were cut in my extraction. The ARC-counterfactual example and Tables 11–13 were read.
    - The PDF was not read separately.
    - Repo: only GitHub metadata and the top-level listing were checked. The track code lives in submodules (`MIB-circuit-track`, `MIB-causal-variable-track`), which were not read.

## Problem
Mechanistic interpretability (MI) methods are usually compared with ad hoc evaluations on one or two tasks and models, so it is unclear whether new methods really improve on old ones. MIB proposes a standardized benchmark with fixed models, tasks, fixed counterfactual pairs and fixed metrics. It also runs public leaderboards scored on a private test set. It has two tracks:

1. **Circuit localization:** find the subset of components and edges of the computation graph that matters for a task.
2. **Causal variable localization:** featurize a hidden vector and align features to a variable of a hypothesized high-level causal model.

The authors frame localization plus causal validation as a core goal of MI pipelines.

## Method

**Interventions.** All evaluations use counterfactual activation patching: a component is set to the value it takes on a counterfactual input $x'$ (§2.2). The original→counterfactual mapping is fixed per instance, because the counterfactual "defines the task" (§2.2, fn. 4).

**Circuit track (§3, App. D).**
- A circuit $\mathcal{C}$ is a set of nodes and edges of $\mathcal{N}$. Faithfulness follows Marks et al. 2025 (Eq. 1):
$$f(\mathcal{C},\mathcal{N};m)=\frac{m(\mathcal{C})-m(\varnothing)}{m(\mathcal{N})-m(\varnothing)}$$
  Here $m$ is the logit difference $y'-y$ and $\varnothing$ is the fully ablated model.
- Two integrated metrics marginalize over circuit size $k$ (the fraction of edges):
$$\mathsf{CPR}=\int_0^1 f(\mathcal{C}_k)\,dk,\qquad \mathsf{CMD}=\int_0^1 |1-f(\mathcal{C}_k)|\,dk$$
  - CPR: higher is better. It rewards positively contributing components.
  - CMD: 0 is best. It rewards any strongly contributing component, including negative ones.
- **Approximation:** $f$ is evaluated at $k\in\{.001,.002,.005,.01,.02,.05,.1,.2,.5,1\}$, with $|\mathcal{C}_k|/|\mathcal{N}|\le k$, and integrated with the trapezoidal rule.
- **Weighted edge count (Eq. 2)**, for comparing node-, neuron- and edge-level circuits:
$$|\mathcal{C}|=\sum_{(u,v)\in\mathcal{C}}\frac{|N_u\cap N_\mathcal{C}|}{|N_u|}$$
  It is normalized by the number of possible edges.
- **Ground-truth check:** on an InterpBench model with a known IOI circuit, edge-level AUROC is reported.
- **Scores → circuits (App. D.1):**
  - Top-$n$ by score, or greedy growth from the logits. Greedy growth is needed for IFR.
  - High-value scores are used to build circuits for CPR; high-magnitude (absolute) scores for CMD.
- **Baseline estimators:**
  - **Exact edge activation patching (EActP):** $O(n)$ forward passes, with $n$ the number of edges.
  - **EAP (Eq. 3):** $\hat{\text{IE}}=(a_u-a'_u)\,\partial m/\partial a_v|_x$, in $O(1)$ passes. NAP is the node version, always run at neuron granularity.
  - **EAP-IG (Eq. 4):** $\hat{\text{IE}}=(a-a')\frac{1}{Z}\sum_{z=0}^{Z}\partial m(a'+\tfrac{z}{Z}(a-a'))/\partial a$, with $Z=5$.
    - IG-inputs interpolates input embeddings: $O(Z)$ passes.
    - IG-activations interpolates per layer: $O(Z\cdot L)$ passes.
  - **IFR (Eq. 5):** a non-causal similarity score, normalized per target node.
  - **UGS:** a learned edge mask with sigmoid parameters and stochastic $\alpha$ sampling, trained with a KL plus sparsity loss, $\lambda=10^{-3}$.
  - **Optimal-ablation (OA) vectors (Eq. 6):** $\arg\min_\mathbf{a}\mathcal{L}(\mathcal{N},\mathcal{D},\text{do}(\mathbf{u}=\mathbf{a}))$. Initialized at the mean; lr 1e-3, batch 20, ≤1000 steps, early stopping. These vectors are then used inside EAP; they are not learned jointly with the mask.
- **Ablation types compared:** CF (counterfactual), mean, OA. Zero ablation is not tested.

**Causal variable track (§4, App. F).**
- A featurizer $\mathcal{F}:\mathbb{R}^d\to\mathbb{F}^k$ is invertible, and features $\Pi_X$ are index subsets.
- Faithfulness is interchange intervention accuracy (IIA), written in the paper as a sum:
$$\mathsf{Faith}=\sum_{(b,c)\in\mathcal{D}}\big[\mathcal{H}_{X\leftarrow\mathsf{Get}(\mathcal{H}(c),X)}(b)=\mathcal{N}_{\Pi_X\leftarrow\mathsf{Get}(\mathcal{N}(c),\Pi_X)}(b)\big]$$
  App. F.1 describes it as a proportion.
- IOI instead uses the MSE between the causal-model logit-difference and the LM's logit-difference.
- Examples where the model is wrong on the base or any counterfactual are filtered out.
- **Feature selection with DBM (Eq. 8):** a mask $\mathbf{m}\in[0,1]^{|\Pi|}$ trained with cross-entropy against the high-level counterfactual output, with temperature annealed from 1.0 to 0.01. The paper uses two names for DBM: "Desiderata-Based" (§4.2) and "Differential Binary" (App. F.2).
- **DAS:** learns $k$ orthogonal columns of $Q$, with $\mathcal{F}(\mathbf{h})=Q^\top\mathbf{h}$, trained with cross-entropy (pyvene).
- **SAE interventions** keep the base input's reconstruction error.
- **Search:** brute force over layers × a few hand-picked token positions. For each method they report the mean over layers and counterfactual sets, and the best layer.

**Assumptions stated or implied:**
- The logit difference is an adequate $m$.
- Single-edge effects, estimated independently, are used to rank edges.
- The high-level causal model exists in the network (App. B).
- Counterfactual pairs are fixed.

## Experimental setup

**Models:**
- Llama-3.1 8B, Gemma-2 2B, Qwen-2.5 0.5B, GPT-2 Small (117M).
- An InterpBench IOI model: 6 layers, 4 heads, $d_{model}=64$, $d_{head}=16$, trained with SIIT (three-loss variant) for 70 h on one H100 (App. E). The abstract's "five models" counts this one.

**Tasks and splits** (Table 5: train / val / public test / private test):

| Task | Train | Val | Public test | Private test | Notes |
|---|---|---|---|---|---|
| IOI | 10000 | 10000 | 1000 | 1000 | 40k generated; 43 templates, 166 names, 319 objects, 247 places; splits have disjoint attributes |
| Arithmetic + | 34400 | 4920 | 1000 | 1000 | about 75k instances overall; 6 templates |
| Arithmetic − | 17400 | 2484 | 1000 | 1000 | |
| MCQA (colour) | 110 | 50 | 50 | 50 | 260 instances |
| ARC-Easy | 2251 | 570 | 1188 | 1188 | |
| ARC-Challenge | 1119 | 299 | 586 | 586 | |
| RAVEL (causal track only) | 100000 | 16000 | 1000 | – | city: country / continent / language |

- **Counterfactuals:**
  - IOI: 8 per instance. The circuit track uses ABC; the causal track uses the IO↔S1, IO↔S2 and combined flips.
  - Arithmetic: 7. The circuit track mainly uses random operands.
  - MCQA: 9.
  - ARC: answer position, symbol, random letter, and position + random letter.
- **Task performance** (Table 1, 0-shot greedy) is high for Llama and Gemma on MCQA and ARC-E. GPT-2 fails on everything except IOI and arithmetic(+); its arithmetic(+) is 0.92 in Table 1. Counterfactual accuracies are in Tables 12–13.
- **Coverage gaps:** Gemma and Qwen are not evaluated on the arithmetic circuit track because they tokenize digits separately (fn. 9).
- **Baselines (circuit track):** Random (scores uniform in $[-1,1]$, **3 seeds**), EActP, EAP (mean / CF / OA), EAP-IG-inputs, EAP-IG-activations, NAP, NAP-IG, IFR, UGS.
  - EActP, OA and UGS were run only on GPT-2, Qwen and InterpBench.
  - Methods taking more than 1 week were excluded.
  - UGS does not fit on an 80 GB GPU for the larger models (App. D.3).
- **Baselines (causal track):** Full Vector, DBM (neurons), DBM+PCA, DBM+SAE (GemmaScope / LlamaScope), DAS.
  - DAS dimension: 16 for $X_{Order}$ and $X_{Carry}$; 32 for $S_{Tok}$ and $S_{Pos}$; half the residual stream for $O_{Answer}$; 1/8 for RAVEL.
  - lr 0.01 (1.0 for IOI); no regularization. Epochs and batch sizes are listed per task (App. F.4).
- **Metrics:** CPR, CMD, InterpBench AUROC; IIA; MSE for IOI.
  - The leaderboard averages sigmoid(score) across columns (App. C.6).
- **Seeds:** only the Random baseline reports multiple seeds. **No seeds, confidence intervals or error bars are reported for any method.**
- **Compute:** not reported overall. Known: the InterpBench training (70 h on one H100), the 80 GB GPU limit for UGS, and the 1-week runtime cutoff.

## Main results

**Circuit track, CMD** (Table 2, public test; lower is better):
- **Random:** 0.68–0.75 on the LMs. On InterpBench, Random's AUROC is 0.44.
- **EAP-IG-inputs (CF):**
  - IOI: GPT-2 0.03, Qwen 0.02, Gemma 0.04, Llama 0.01.
  - Arithmetic (Llama): 0.00.
  - MCQA: Qwen 0.08, Gemma 0.06, Llama 0.14.
  - ARC-E: Gemma 0.04, Llama 0.11.
  - ARC-C (Llama): 0.22.
  - InterpBench AUROC: 0.71.
- **EAP-IG-activations (CF):** InterpBench AUROC 0.81, the best on InterpBench in Table 2. It degrades on ARC-E and ARC-C for Llama (0.30 and 0.37).
- **EActP (CF), exact patching:**
  - GPT-2 IOI: 0.02.
  - Qwen IOI: 0.49 and Qwen MCQA: 0.36, both much worse than attribution methods.
  - InterpBench AUROC: 0.28, below Random's 0.44.
- **UGS:** GPT-2 IOI 0.03, Qwen 0.03, InterpBench 0.74.
- **Weaker methods:**
  - NAP and NAP-IG: CMD 0.18–0.69.
  - IFR: 0.22–0.83.
  - CF ablations beat mean and OA, which score similarly to each other. Example, EAP on GPT-2 IOI: CF 0.03, mean 0.29, OA 0.30.

**Circuit track, CPR** (Table 14; higher is better; values above 1 are possible):
- Random: about 0.25–0.32.
- EAP-IG-inputs:
  - IOI: GPT-2 1.85, Qwen 1.63, Gemma 3.20, Llama 2.08.
  - Arithmetic: Llama 0.99.
  - MCQA: Qwen 1.16, Gemma 1.64, Llama 1.05.
  - ARC-E: Gemma 1.53, Llama 1.04.
  - ARC-C: Llama 0.98.
- EActP on GPT-2 IOI: 2.30, the highest in that column.
- EAP and UGS are less competitive on CPR than on CMD.

**Circuit track, private test set:** Tables 15–16 report the private test set. The ranking is broadly the same, but some cells shift. For example, EAP-IG-inputs on ARC-C Llama has CPR 0.98 on the public set (Table 14) and 0.31 on the private set (Table 16).

**Circuit track, arithmetic by operator** (Table 17, Llama): EAP-IG-inputs CPR 0.96 / 1.03 and CMD 0.00 / 0.00 for + / −.

**Causal variable track** (Table 3; IIA ×100, mean over layers, best layer in parentheses):

| Task (model) | Variable | DAS | DBM (neurons) | DBM+PCA | DBM+SAE | Full Vector |
|---|---|---|---|---|---|---|
| MCQA (Gemma) | $O_{Answer}$ | 95 (97) | 84 (99) | 57 (96) | 73 (90) | 61 (100) |
| MCQA (Gemma) | $X_{Order}$ | 77 (93) | 63 (84) | – | – | – |
| MCQA (Qwen) | $O_{Answer}$ | 86 | 46 | 22 | – (not run) | – |
| ARC-E (Llama) | $O_{Answer}$ | 88 (99) | 85 (100) | 84 (100) | 74 (94) | 68 (100) |
| ARC-E (Llama) | $X_{Order}$ | 74 (84) | 69 | 72 | 55 | 47 |
| Arithmetic (Gemma) | $X_{Carry}$ | 31 (35) | 33 (43) | – | – | 29 (35) |
| Arithmetic (Llama) | $X_{Carry}$ | 54 (65) | 47 (58) | – | – | 35 (45) |
| RAVEL (Gemma) | $A_{Cont}$ | 75 (85) | 66 | 63 | 64 | 48 |
| RAVEL (Gemma) | $A_{Country}$ | 57 (67) | – | – | – | – |
| RAVEL (Gemma) | $A_{Lang}$ | 62 (70) | – | – | – | – |
| RAVEL (Llama) | $A_{Cont}$ | 75 | – | – | – | – |
| RAVEL (Llama) | $A_{Country}$ | 58 | – | – | – | – |
| RAVEL (Llama) | $A_{Lang}$ | 63 | – | – | – | – |

"–" means not transcribed in these notes, unless marked "not run". "Best layer" values are given only where noted.

- **Arithmetic:** the authors call it chance-level for Gemma, with "faint signs" for Llama. App. F.5.2 adds that the apparent mid-layer carry signal with carry-only counterfactuals is likely the tens output digit; with random counterfactuals the carry signal is a "total failure".
- **IOI** (Table 3f, GPT-2, MSE; lower is better):

| Method | $S_{Pos}$ | $S_{Tok}$ |
|---|---|---|
| DAS | 2.20 | 2.08 |
| DBM | 2.22 | 2.35 |
| PCA | 2.24 | 2.33 |
| Full Vector | 2.45 | 2.82 |

  - Brute-force head alignment (Table 18): position → heads 7.3, 7.9, 8.6 (MSE 2.45); token → head 8.10 (MSE 2.82).
  - Fitted linear model: $0.048 + 2.005\,\text{PositionSignal} + 0.768\,\text{TokenSignal}$. Wang et al. reported $2.31\,\text{Pos} + 0.99\,\text{Tok}$ (App. F.5.4).
- RAVEL task accuracy: Llama 66.5%, Gemma 70.5% (F.5.3).

## Hypotheses and claims

| Claim | Evidence | Status (as reported by authors) |
|---|---|---|
| MIB differentiates methods meaningfully | Large gaps between Random and the best methods (Tables 2, 3, 14) | Supported |
| Attribution and mask-optimization methods are best for circuit localization; EAP-IG-inputs is best on average | Tables 2, 14–16 | Supported (others such as EAP-IG-act., EAP and UGS are "competitive") |
| Exact activation patching (EActP) should be the strongest, since it computes exact IEs | Best only on GPT-2 IOI; worse on Qwen and InterpBench (AUROC 0.28 < Random 0.44) | **Falsified / negative result.** Authors suggest fewer examples, or the independence assumption on edge effects |
| Considering many edges jointly (UGS) fixes the independence problem | UGS is not the top performer | Not supported (inconclusive) |
| CF ablations beat mean and OA ablations for finding circuits | Table 2 (e.g., EAP GPT-2 IOI 0.03 vs 0.29 / 0.30) | Supported. Authors note it is "expected" because the evaluation also uses CF ablations |
| Node-level circuits underperform edge-level circuits | NAP and NAP-IG CMD are much higher | Supported (explained through the size accounting) |
| The non-causal IFR beats random but is worse than attribution | Tables 2 and 14 | Supported "in most cases" |
| DAS (supervised) gives the best causal-variable features | Table 3, all tasks | Supported ("skyline") |
| SAE features are better units than neurons | DBM+SAE ≤ DBM on neurons; SAE is the worst except Full Vector | **Falsified** |
| PCA features are better units than neurons | DBM+PCA ≤ DBM; very poor on MCQA, attributed to about 100 examples | Falsified |
| Non-basis-aligned directions are better units than neurons | DAS > DBM | Supported |
| LMs encode a "carry-the-one" variable linearly | Chance-level for Gemma, faint for Llama, failure with random counterfactuals | **Not supported / inconclusive**: possibly absent or non-linear ("onion") |
| MCQA and ARC use an ordering ID, then dereference it | DAS separates $X_{Order}$ from $O_{Answer}$ in many layers | Supported |
| RAVEL attributes can be disentangled | DAS > Full Vector; Full Vector fails; Llama weaker; $A_{Country}$ hardest | Supported (partially) |
| IOI S-inhibition position and token signals are separable | Brute-force head alignment and DAS MSE | Supported (modest MSE differences) |
| There has been "real progress" in MI | Spread between methods | Claimed. This is interpretive: no comparison over time is made |
| Baseline hyperparameters are near-optimal | No exhaustive hyperparameter search was done (§4.7) | Not tested |
| Circuits for Gemma and Qwen on arithmetic | Excluded because of digit tokenization | Not tested |
| IOI causal-variable track on models other than GPT-2 | Left for submissions | Not tested |

## Limitations stated by the authors
- The tracks separate featurization from localization, although the two influence each other. DAS outputs are not directly usable for circuits (App. B).
- Completeness cannot be computed without a ground truth, so only InterpBench gets AUROC. Complement faithfulness is a poor completeness signal (App. B).
- The causal-variable metric scores a single variable, not the whole high-level model, and it assumes the high-level model exists in the LM, possibly not in the exact form used (App. B).
- LLMs only; no other modalities (App. B).
- No choice of $m$ is perfect, and the metric and counterfactual define the task (fn. 4, fn. 6).
- CPR and CMD are useful mainly for relative comparison, not as absolute measures (fn. 7).
- EActP may be hurt by using fewer examples; single-edge IEs can misjudge joint ablations (§3.3).
- EActP and OA are intractable in runtime and UGS in memory for large models; a 1-week cutoff was applied (fn. 10, App. D.3).
- No exhaustive hyperparameter search; MCQA is a low-data regime (§4.7).
- GPT-2 is weak on most tasks and may use different mechanisms (§2.3).

## Limitations we identify
- **No uncertainty quantification.** All method scores are single runs. There are no seeds, confidence intervals or tests; only Random has 3 seeds. Rankings separated by 0.01–0.03 CMD (e.g., EAP-IG-inputs vs EAP-IG-activations vs UGS) are not shown to be significant. Public vs private differences are sometimes large (EAP-IG-inputs ARC-C Llama CPR 0.98 → 0.31; Tables 14 vs 16), which suggests sizable variance. This is the most important gap for any claim of "explicit guarantees".
- **Circularity in the ablation result.** Circuits found with CF ablations are evaluated with CF ablations. Their advantage over mean and OA ablations is confounded with matching the evaluation protocol; the authors acknowledge this as "expected". Zero ablation is never tested, and no method is evaluated under a non-CF evaluation protocol.
- **Unbounded metric.** $f$ is a ratio with $m(\mathcal{N})-m(\varnothing)$ in the denominator. When that gap is small, $f$ can explode; CPR values of 2–3.2 occur. CPR therefore rewards overshoot, and CMD penalizes overshoot through $|1-f|$. The sigmoid normalization in the leaderboard is a heuristic.
- **Trapezoid weighting** (my reading, not verified against code). If the trapezoid is computed on linear $k$, the interval $[0.5,1]$ dominates the area. Then the very sparse regime ($k\le0.01$), which matters most for "concise" circuits, contributes almost nothing. Whether $k$ is log-scaled could not be checked in the text.
- **Exact patching losing to approximations** (InterpBench AUROC 0.28 < Random) is a red flag. It may reflect the evaluation (joint ablation of many edges vs single-edge ranking), sample size, or the InterpBench model itself. The paper does not resolve it with an experiment such as EActP with more samples.
- **Only first-order (single-edge) scores are benchmarked.** The paper itself names the independence assumption as a weakness. No method that estimates **pairwise or higher-order interactions** between edges is tested, and there is no measurement of how much the joint-ablation error comes from interactions.
- **Intervention budget is not a metric.** Methods are compared by faithfulness and sparsity; cost is only qualitative (big-O, a 1-week cutoff). No faithfulness-vs-number-of-forward-passes curve exists.
- **Ground truth is limited** to one small SIIT-trained IOI model. Its "ground-truth circuit" is a training target, not guaranteed to be the circuit the model actually uses.
- **The causal track depends on hand-picked token positions and a "best layer".** The best-layer numbers involve selection over many layers with no multiple-comparison correction. Full Vector reaching 100 at the last layer is trivial, as the authors note for $O_{Answer}$.
- **Filtering to correctly answered examples** biases toward easy cases. In MCQA (n≈50 test, about 100 for training), single-run IIA differences are noisy.
- **Internal inconsistencies:**
  - DBM gets two different expansions.
  - The carry variable is defined as $X_1+Y_1$ "greater than 10" in §4.4, but "exceeds 9" in Fig. 9.
  - Faith is written as a sum, not a mean.
  - Table 17's Random row (0.25, 0.25, 0.75, 0.75) looks column-swapped relative to its headers.
  - Table 15 has a UGS cell that appears shifted.
  
  These are minor but matter for exact reproduction.
- **Coverage gaps:** EActP, OA and UGS are run on only 2–3 settings, so the "best method" claims for large models exclude the exact and mask baselines.

## Code and reproducibility
- **Repo:** https://github.com/aaronmueller/MIB (Apache-2.0, per the GitHub API; last push 2025-08-15). It is a landing repo with git submodules `MIB-circuit-track` and `MIB-causal-variable-track`; I did not inspect the submodules' contents or completeness.
- **Data and leaderboard:** HuggingFace mib-bench (train, validation and public test released; private test held server-side).
- **Libraries:** the causal track uses pyvene (F.3). The circuit-track implementation library is not stated in the text (not verified).
- **What reproduction needs:**
  - HF access to Llama-3.1 8B, Gemma-2 2B and Qwen-2.5 0.5B (Llama and Gemma are licence-gated), plus GPT-2.
  - GemmaScope and LlamaScope SAEs.
  - GPU memory beyond 80 GB for UGS on larger models.
  - Up to about a week per run for EActP or OA on larger models.
  - About 70 h on an H100 to retrain the InterpBench model, unless it is released (release not verified).
  - Exact numbers on the private test set require leaderboard submission.
  - **CPU-feasible subset:** GPT-2 Small IOI with EAP, EAP-IG-inputs (Z=5) and Random, and possibly the InterpBench model if released (6 layers, $d_{model}=64$).

## Relevance to NDL-H001
NDL-H001 v2 is: "recover relevant neural interactions with a reduced number of interventions, with explicit guarantees on recovery errors, and detect when the available evidence is insufficient."

**What MIB already covers:**
- A standardized, citable **evaluation harness**: fixed counterfactual pairs, CPR/CMD, InterpBench AUROC against a known circuit, IIA, and a private test set. This lets us benchmark any NDL method against EAP, EAP-IG, EActP and UGS.
- Asymptotic **cost classes**: EActP $O(n)$; EAP $O(1)$; EAP-IG-inputs $O(Z)$; EAP-IG-activations $O(Z\cdot L)$.
- **Empirical evidence that single-edge attribution misses joint effects:** EActP loses to approximations, and the authors cite the independence assumption. This directly motivates interaction recovery.
- A **negative-result culture:** the carry-the-one failure, and SAEs no better than neurons. These are examples of "insufficient evidence" outcomes, though detected only informally.

**What it does not cover:**
- **Interactions:** every circuit baseline scores edges (or neurons) one at a time. There is no estimation of pairwise or higher-order (Walsh–Hadamard / Möbius) interaction terms, and no SPEX-like sparse transform.
- **Intervention budget as an axis:** there are no faithfulness-vs-number-of-interventions curves.
- **Guarantees:** no confidence intervals, no finite-sample bounds on recovery error, no certification (CIF-style).
- **Insufficiency detection:** no criterion for "the evidence cannot distinguish circuits". Variance across seeds and samples is never measured.

**Possible counterexamples and threats to H001 suggested by MIB:**
1. The relevance ranking depends on the counterfactual and on $m$ (fn. 4, fn. 6). A guarantee on recovery error is only relative to a fixed (counterfactual, metric) pair and may not transfer.
2. CF-vs-mean ablation changes results drastically. A "recovered interaction" may be an artefact of the ablation baseline.
3. Ground truth is weak: the InterpBench circuit is a training target. "Recovery error" needs a fully synthetic ground truth with known interaction terms.

**CPU-scale experiments a small lab could run:**
1. **Interaction share of the joint-ablation error (GPT-2 Small IOI, CPU).** Compute EAP and EAP-IG scores. Then, for the top-$K$ edges ($K\approx 10$–$20$), measure exact $f$ on all subsets, or on random subsets. Fit the Möbius expansion $f(S)=\sum_T c_T$ up to order 2, and report how much of $f(\mathcal{C}_k)$ the first-order terms miss. This directly tests MIB's §3.3 independence hypothesis.
2. **Budget curves.** Re-run MIB CMD and CPR on GPT-2 IOI while varying the number of examples used by EActP (the authors' suspected cause of its failure). Plot CMD and InterpBench AUROC against forward passes, with ≥5 seeds and bootstrap CIs.
3. **Variance audit.** Bootstrap the public test set (1000 IOI pairs) to get CIs on CMD for EAP vs EAP-IG-inputs vs EAP-IG-activations on GPT-2. This checks whether MIB's rankings are statistically distinguishable, a cheap test of "insufficient evidence".
4. **Synthetic ground truth with planted interactions.** Use a tiny MLP or transformer (in the spirit of InterpBench, but CPU-sized) with planted AND/XOR interactions between components: $f(a,b)=c_0+c_Aa+c_Bb+c_{AB}ab$ with $c_{AB}\neq0$, as in the NDL INV-01 toy. Score it with MIB's CPR/CMD/AUROC protocol. EAP-style first-order scores should be provably misled on XOR-type planted circuits, which would be a concrete counterexample to first-order localization.
5. **Insufficiency flag.** Using the causal-track arithmetic carry failure as a known-negative case (Llama 8B is too big for CPU, so use GPT-2 or a toy adder), test whether a proposed sequential test correctly abstains ("evidence insufficient") instead of reporting a spurious alignment.

---
I did not read the figures (only their captions), the code in the repo's submodules, or a ~3.3k-character stretch of App. C.3–C.4 (MCQA/ARC example tables) that was cut when I extracted the text. Whether the CPR/CMD trapezoid uses linear or log-scaled $k$ is unconfirmed; check it in the circuit-track code before building on that critique.
