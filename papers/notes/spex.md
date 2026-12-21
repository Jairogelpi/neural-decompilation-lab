# SPEX: Scaling Feature Interaction Explanations for LLMs

- **Citation:** Justin Singh Kang, Landon Butler, Abhineet Agarwal, Yigit Efe Erginbas, Ramtin Pedarsani, Kannan Ramchandran, Bin Yu. The affiliations are UC Berkeley (EECS and Statistics) and UC Santa Barbara (ECE), and the paper notes equal contribution. arXiv:2502.13870 [cs.LG], submitted 19 Feb 2025. **Version read: v1**, which is the only version on the arXiv abstract page as of 2026-12-21. The HTML build uses the ICML template ("Keywords: Machine Learning, ICML"). The repo README links SPEX to OpenReview `pRlKbAwczl`. **Not verified:** whether and where it was accepted, because OpenReview returned a bot challenge, which I did not try to get past. URLs: https://arxiv.org/abs/2502.13870 and https://arxiv.org/html/2502.13870v1
- **What was read:** The full v1 HTML from end to end: abstract, §1–8, Limitations, Future Work, Impact Statement, references, Appendix A (A.1–A.5, Algorithms 1–4, Lemma A.1), Appendix B (B.1–B.5.2, Tables 2–3) and Appendix C (eqs. 26–58).
  - **Figures could not be read as images.** Figs. 1–10 came through only as captions. Any number that appears only in a plot (runtime curves in Fig. 4a, removal curves in Fig. 6, Recovery@10 curves in Fig. 7a, the *b* = 4/6/8 sweeps in Fig. 9) is **not verified** below.
  - **Follow-up not read in full.** ProxySPEX is not referenced in the SPEX paper itself. It is referenced in the repo README, and arXiv lists it as *ProxySPEX: Inference-Efficient Interpretability via Sparse Feature Interactions in LLMs*, arXiv:2505.17495 (v2, first posted 2025-05-23), with code in `shapiq`. I read only its title and arXiv metadata, so nothing about its content is claimed here.

## Problem

The task is post-hoc, model-agnostic attribution of **interactions** among the *n* input features of one input **x** (words, sentences, documents or image patches). Marginal methods (SHAP, LIME, Banzhaf) scale to large *n* but miss interactions. Interaction indices (Faith-Shap, Faith-Banzhaf, Shapley-Taylor) enumerate all $O(n^d)$ subsets up to order *d*. The paper says SHAP-IQ benchmarks go up to about 20 features. The paper's central question is whether interaction attribution can be done for large *n* at reasonable cost. The target scale is $n \approx 1000$.

## Method

**Value function.** Let $\mathbf{m}\in\mathbb{F}_2^n$ be a mask, where $m_i=0$ means feature *i* is masked. Then $f(\mathbf{m}) = f(\mathbf{x}_S)\in\mathbb{R}$, with $S=\{i: m_i=1\}$ as written in §3.

- §3 says masked features are replaced by `[MASK]`. Appendix B instead says `[UNK]` was used for Sentiment, HotpotQA, DROP and Trolley. That is an internal inconsistency in the paper.
- For classification, the output is the positive-class logit (DistilBERT).
- For generation, the output is the negative log-perplexity of producing the original output (Llama).
- For Trolley, the output is $\log p(\text{True}) - \log p(\text{False})$ (GPT-4o mini).
- For VQA, the output is the log-probability of the original caption. Masked patches are Gaussian-blurred.

**Boolean Fourier (Walsh–Hadamard) transform** (eqs. 1 and 15):
$$f(\mathbf{m})=\sum_{\mathbf{k}\in\mathbb{F}_2^n}(-1)^{\langle\mathbf{m},\mathbf{k}\rangle}F(\mathbf{k}),\qquad F(\mathbf{k})=\frac{1}{2^n}\sum_{\mathbf{m}}(-1)^{\langle\mathbf{k},\mathbf{m}\rangle}f(\mathbf{m}).$$

**Assumptions.**
- $f$ is **sparse**: $F(\mathbf{k})\approx 0$ for most $\mathbf{k}$.
- $f$ is **low degree**: the large $F(\mathbf{k})$ have small $|\mathbf{k}|$.
- The paper supports these by citing prior work and its own measurements in Appendix B. It gives no formal noise model.

**Goal** (eq. 2): find a small set $\mathcal{K}$ and coefficients $\hat F$ so that $\hat f(\mathbf{m})=\sum_{\mathbf{k}\in\mathcal{K}}(-1)^{\langle\mathbf{m},\mathbf{k}\rangle}\hat F(\mathbf{k})$.

**Baseline formulation** (eqs. 3 and 10): LASSO over all $|\mathbf{k}|\le d$. A.2 says this direct Fourier-basis LASSO "typically outperforms" Faith-Banzhaf/Faith-Shap, which regress in the AND/Möbius basis. It is suggested for small *n*.

**Two structural properties.**
- **Aliasing** (eq. 4): $u(\boldsymbol\ell)=f(\mathbf{M}^\top\boldsymbol\ell)\iff U(\mathbf{j})=\sum_{\mathbf{M}\mathbf{k}=\mathbf{j}}F(\mathbf{k})$, with $\mathbf{M}\in\mathbb{F}_2^{b\times n}$ uniform random. A bin with a single dominant coefficient is called a "singleton".
- **Shift** (eq. 5): $f(\mathbf{m}+\mathbf{p})\iff(-1)^{\langle\mathbf{p},\mathbf{k}\rangle}F(\mathbf{k})$.

**Sampling** (Algorithm 1, eqs. 14 and 16–17).
- Draw $C=3$ random matrices $\mathbf{M}_c$.
- Take shifts $\mathbf{p}_0=\mathbf{0},\mathbf{p}_1..\mathbf{p}_p$ from the rows of the parity matrix $\mathbf{P}$ of a systematic, shortened binary BCH code with dimension $\ge n$ and correction capability $t$, built with the `galois` package.
- Query $u_{c,i}(\boldsymbol\ell)=f(\mathbf{M}_c^\top\boldsymbol\ell+\mathbf{p}_i)$ for all $\boldsymbol\ell\in\mathbb{F}_2^b$, then take a fast WHT of each. This gives
$$\mathbf{U}_c(\mathbf{j})=\sum_{\mathbf{k}:\mathbf{M}_c\mathbf{k}=\mathbf{j}}(-1)^{\mathbf{P}\mathbf{k}}F(\mathbf{k}).$$
- $(-1)^{\mathbf{P}\mathbf{k}}$ is called the "signature" of $\mathbf{k}$. The number of unique queries is at most $C(p+1)2^b$, about $C2^b t\log n$, with $p\approx t\log n$ (eqs. 11–12). All queries are non-adaptive and can run in parallel.

**Decoding.**
- In a bin, the ratio $\mathbf{U}_c(\mathbf{j})/U_{c,0}(\mathbf{j}) = A(\mathbf{j})(-1)^{\mathbf{P}\mathbf{k}^*}+\mathbf{w}(\mathbf{j})$ (eqs. 19–20) is a noisy signature.
- **Hard decoding** (Algorithm 2) thresholds the signs and runs Berlekamp–Massey followed by Chien search.
- **Lemma A.1:** if $|\mathbf{n}|+|\mathbf{k}^*|\le t$ (bit errors plus degree), $\mathbf{k}^*$ is recovered. This is the paper's **only formal result**.
- **Soft decoding** (Algorithm 3, Chase decoder, cost $\propto 2^{d_\text{chase}}$) treats the ratios as LLRs. The paper presents this as a heuristic and says the noise distribution is not known in practice.
- Each decoded $\mathbf{k}$ is checked against $\mathbf{M}_c\mathbf{k}=\mathbf{j}$.

**Message passing / peeling** (Algorithm 4).
- Accept $\mathbf{k}$ if $\text{corr}=\langle(-1)^{\mathbf{P}\mathbf{k}},\mathbf{U}_c(\mathbf{j})\rangle/\|\mathbf{U}_c(\mathbf{j})\|^2>\gamma$, with $\gamma=0.9$.
- Estimate $\mu=\langle(-1)^{\mathbf{P}\mathbf{k}},\mathbf{U}_c(\mathbf{j})\rangle/p$ (eqs. 23–24).
- Update $\hat F(\mathbf{k})$, subtract $\mu(-1)^{\mathbf{P}\mathbf{k}}$ from every bin $\mathbf{M}_c\mathbf{k}$, and repeat until no bin can be decoded.
- §5.2 calls the update at the variable node an "average". Line 25 of Algorithm 4 writes a sum. Another minor inconsistency.

**Turning the result into standard indices** (Table 1, App. C):
- $I^{BII}(S)=(-2)^{|S|}F(S)$
- $I^{M}(S)=(-2)^{|S|}\sum_{T\supseteq S}F(T)$
- $\mathrm{SV}(i)=-2\sum_{R\ni i,|R|\text{ odd}}F(R)/|R|$ (eq. 46). Table 1 drops the factor −2.
- Faith-Banzhaf is the Möbius transform of $f$ truncated to degree ℓ (eq. 49).
- Closed forms are also given for SII, FSII and STII (eqs. 45, 52, 58).

**Rationale for Fourier over Möbius.** Because the transform is orthonormal, small noise in $f$ stays small in $F$. The authors say their earlier Möbius-based algorithm (Kang et al., 2024) failed because the Möbius basis is not orthogonal and amplifies noise.

**Cost** (A.5).
- Building the masks costs $O(Cpn2^b)$ and the FFTs cost $O(Cpb2^b)$.
- Overall decoding is $O(2^b(nt\log n+nb))$ (eq. 25).
- With $2^b=O(s)$, $s=O(d\log n)$ and $t=O(d)$, this becomes $O(sdn\log n)$. The intro states $\tilde O(sdn)$.
- Interaction indices, by contrast, cost $\Omega(n^d)$.

**Hyperparameters.** $C=3$ (taken from Li et al., 2014), $t=5$ ("approximate bound on the maximum degree"), $b=8$ by default, $\gamma=0.9$. A.1 says the theoretical analysis is "defer[red] … to future work".

## Experimental setup

**Tasks and data (B.2).**
- **Sentiment:** 152 IMDb reviews plus 8 SST reviews. They are binned by word count into 8 groups from 8–15 up to 1024–2047, 20 per group. Features are words. Model: a fine-tuned DistilBERT (`lyrisha/distilbert-base-finetuned-sentiment`).
- **HotpotQA:** 100 examples, binned by sentence count into 8–15, 16–32, 32–64 and 64–127. Features are sentences. Model: Llama-3.2-3B-Instruct, 8-bit.
- **DROP:** 100 examples. Features are words. Same model as HotpotQA. B.2.3 gives the groups as 8–15 … 512–1024, but Table 3 reports only 32–63 through 512–1023. B.2.3 also cites DROP wrongly as Yang et al. 2018.
- **Case studies:** a modified trolley problem (GPT-4o mini `gpt-4o-mini-2024-07-18`, plus Llama-3.2-3B in B.5.2), and VQA on one dog-and-basketball image with a 6×8 patch grid (LLaVA-NeXT-Mistral-7B).

**Intervention / ablation type.** Inputs are replaced by a token (`[UNK]`; §3 says `[MASK]`), and image patches are Gaussian-blurred. There is no mean ablation and no resample ablation. Only input-level masking is used; no internal components are touched.

**Baselines (B.3).**
- Marginal: LIME, KernelSHAP, Banzhaf (CV ridge).
- Interaction: Faith-Banzhaf orders 2–4 (CV ridge), Faith-Shap orders 2–4 (SHAP-IQ), Shapley-Taylor orders 2–4 (SVARM-IQ in SHAP-IQ).
- The ℓ1 methods use 5-fold CV. Baselines get the same number of training masks as SPEX.

**Metrics.**
- **Faithfulness** $R^2=1-\|\hat f-f\|^2/\|f-\bar f\|^2$ (eq. 7), on 10,000 uniformly random test masks per sample, averaged across samples.
- **Top-r removal** $\mathrm{Rem}(r)$ (eq. 8): mask the *r* features that the surrogate predicts change the output most.
- **Recovery@r** against HotpotQA's human supporting-fact labels (eq. 9), with *r* = 10.

**Sample budgets** (Table 2, *C* = 3, *t* = 5):

| *b* | n 8–11 | 12–36 | 37–92 | 93–215 | 216–466 | 467–973 | 974–1992 |
|---|---|---|---|---|---|---|---|
| 4 | 1,008 | 1,344 | 1,728 | 1,968 | 2,208 | 2,448 | 2,688 |
| 6 | 4,032 | 5,376 | 6,912 | 7,872 | 8,832 | 9,792 | 10,752 |
| 8 | 16,128 | 21,504 | 27,648 | 31,488 | 35,328 | 39,168 | 43,008 |

**Seeds, error bars, compute.**
- No seeds and no variance or confidence intervals are reported in the text. Whether the figures have error bars is not verified.
- Compute: "Nvidia L40S GPUs and A100 GPUs". There are no GPU-hour totals. Shapley-Taylor could not finish within 30 minutes on DROP and HotpotQA. Wall-clock runtimes are only in Fig. 4a (not verified).

## Main results

**Faithfulness R² at *b* = 8 (Table 3).** The column order was checked against the HTML table header. Empty means the method could not be run.

| Dataset | n | SPEX | LIME | Banzhaf | FB-2/3/4 | SHAP | FS-2/3/4 | STI-2/3/4 | Avg. recovered sparsity |
|---|---|---|---|---|---|---|---|---|---|
| Sentiment | 8–15 | 1.00 | 0.83 | 0.84 | 0.96/0.99/1.00 | 0.62 | 0.93/0.98/1.00 | 0.72/0.81/0.92 | 369.9 |
| Sentiment | 16–31 | 0.97 | 0.75 | 0.75 | 0.93/0.98/– | 0.20 | 0.89/0.95/– | 0.46/−710.85/– | 208.7 |
| Sentiment | 32–63 | 0.93 | 0.67 | 0.68 | 0.90 | −0.25 | 0.82 | −0.30 | 149.7 |
| Sentiment | 64–127 | 0.87 | 0.66 | 0.66 | – | −1.17 | – | – | 118.4 |
| Sentiment | 1024–2047 | 0.71 | 0.59 | 0.59 | – | −17.31 | – | – | 81.7 |
| DROP | 32–63 | 0.58 | 0.29 | 0.29 | 0.53 | −0.07 | 0.17 | N/A | 77.1 |
| DROP | 64–127 | 0.51 | 0.30 | 0.30 | – | 0.02 | – | – | 56.3 |
| DROP | 512–1023 | 0.55 | 0.46 | 0.48 | – | −0.23 | – | – | 36.3 |
| HotpotQA | 8–15 | 0.87 | 0.38 | 0.38 | 0.63/0.77/0.84 | −1.09 | −19.14/−2.33/0.73 | N/A | 108.3 |
| HotpotQA | 16–31 | 0.67 | 0.39 | 0.49 | 0.66/0.72/– | 0.23 | −2.28/0.40/– | N/A | 96.4 |
| HotpotQA | 32–63 | 0.57 | 0.44 | 0.45 | 0.59 | 0.13 | 0.32 | N/A | 79.4 |
| HotpotQA | 64–127 | 0.63 | 0.53 | 0.53 | – | −0.31 | – | – | 73.0 |

Further Table 3 rows:
- Sentiment 128–255: 0.82 / 0.63 / 0.63 / SHAP −3.94; 256–511: 0.76 / 0.62 / 0.62 / −6.77; 512–1013: 0.73 / 0.61 / 0.61 / −4.78.
- DROP 128–255: 0.67 / 0.43 / 0.43 / 0.14; 256–511: 0.48 / 0.43 / 0.44 / −5.29.

Two sparsity notes:
- The "sparsity ratio" falls from 3.7×10⁻¹ to 3.78×10⁻³⁰² of all $2^n$ coefficients. §6.2 paraphrases this as "∼10⁻¹⁰⁰ percent".
- For Sentiment at *n* ≥ 128, the recovered sparsity is below *n*.

**What the numbers show.**
- SPEX ties or nearly ties the best feasible Faith-Banzhaf. At HotpotQA 32–63, FB-2 is 0.59 against SPEX's 0.57, so it is slightly ahead there.
- SPEX beats marginal methods at every large *n*. The gap over LIME/Banzhaf is between about 0.09 R² (DROP 512–1023) and 0.29 (DROP 32–63). The abstract's "up to 20%" is the authors' summary; I could not tie it to one specific cell.
- Absolute R² is modest on the generative tasks (0.48–0.67 on DROP and HotpotQA for *n* ≥ 16).
- **Runtime (Fig. 4a):** interaction-index runtimes "explode" with *n* and SPEX's does not. Numbers not verified.
- **Budget sweep (Fig. 9, B.5.1):** with *b* = 4, which needs 16× fewer samples than *b* = 8, SPEX "often" beats linear and second-order models. Third- and fourth-order models underfit. Numbers not verified.
- **Removal (Fig. 6, §6.3):** competitive with second-order methods on Sentiment. Better than all methods on DROP and HotpotQA for *n* ∈ [32,63]. Better than marginal methods at large *n*. Numbers not verified.
- **Recovery@10 on HotpotQA (Fig. 7a, §6.4):** highest of SPEX, FB-3 and FS-3 at every sample size, and near its maximum with few samples. Numbers not verified. Fig. 7b shows one *n* = 128 example where the top third-order interaction is exactly the three labelled sentences. That is a single anecdote.

**Case studies.**
- GPT-4o mini answers the modified trolley problem wrongly 92.1% of the time. SPEX surfaces a negative fourth-order interaction among {trolley, trolley, pulling, lever}.
- Llama-3.2-3B scores 11.8% over 1,000 runs. SPEX flags a third-order interaction "you haven't yet" in the final sentence. **Removing that sentence raises accuracy to 20.8%** (B.5.2). This is the only case where a SPEX-derived hypothesis was checked by an intervention.
- VQA shows a positive dog×ball interaction and negative (redundant) interactions among dog patches. This is qualitative only.

## Hypotheses and claims

| Claim | Evidence | Status as reported by the authors |
|---|---|---|
| LLM value functions are sparse and low degree in the Fourier basis | Cited prior work; recovered sparsity in Table 3; R² up to 1.00 on small-*n* Sentiment | Supported (indirect: high R² of a sparse surrogate; a sparse truth is never established) |
| SPEX scales to about 1000 features with no blow-up | Table 3 rows up to 1024–2047; Fig. 4a | Supported |
| Cost $\tilde O(sdn)$ against $\Omega(n^d)$ | A.5 derivation under $2^b=O(s)$, $s=O(d\log n)$, $t=O(d)$ | Derived informally, not proven; empirical runtime only in Fig. 4a |
| About 20% more faithful than marginal methods at large *n* | Table 3, Fig. 4 | Supported (the size of the gap varies by dataset) |
| As faithful as the best feasible interaction indices | Table 3 against Faith-Banzhaf | Supported, with FB sometimes slightly ahead (HotpotQA 32–63) |
| Fourier basis is more noise-robust than Möbius | Argument from orthonormality; earlier Möbius method failed "in practice" | Asserted. No experiment in this paper compares the two |
| Fourier-basis LASSO beats Faith-* regressions | A.2: "we observe … typically outperforms" | Asserted, no table |
| SPEX beats marginal methods at top-r removal | Fig. 6 | Supported (figure only) |
| Interactions match human labels (HotpotQA) | Fig. 7a, Recovery@10 | Supported (figure only, against third-order baselines) |
| Lemma A.1: exact recovery if errors + degree ≤ *t* | Proof by BCH distance | Proven (hard decoding, one singleton bin only) |
| Recovery guarantees for the full algorithm | None | **Not tested / deferred** ("defer theoretical analysis to future work") |
| The original sparse WHT algorithm (Li et al., 2014) works here | A.1 | **Falsified (negative result):** it "fails for all problems we consider" |
| Shapley-Taylor works at moderate *n* | B.5.1 | **Negative:** no finish within 30 min on DROP and HotpotQA; R² −710.85 for STI-3 on Sentiment 16–31 |
| SHAP is faithful | Table 3 | **Negative:** R² falls to −17.31; the authors note SHAP aims at efficiency, not faithfulness |
| Higher-order indices fit at low budget | Fig. 9 | **Negative:** third- and fourth-order models underfit at *b* = 4 |
| A SPEX-found interaction explains a model error | Removing the final sentence takes Llama from 11.8% to 20.8% | Supported, single example |
| The models "understand" the dog–ball composition | VQA interactions | Qualitative interpretation, not tested |

## Limitations stated by the authors

- SPEX depends on sparsity. Without an underlying sparse structure it "can fail".
- The sample count may still be too high when inference is expensive or slow.
- Reading interactions is slow by hand, and visualizations depend on the modality.
- Sampling is non-adaptive. Adaptive designs are left to future work.
- The method uses no internal model structure. Combining it with internals, or linking it to sparse attention, is left to future work.
- Theoretical analysis is deferred (A.1).
- The soft decoder (Chase) is simple. The noise in eq. 20 is not known in practice.
- A refined version should pick between direct LASSO and full SPEX (A.2).
- Impact statement: "it's crucial to avoid over-interpretation of results".

## Limitations we identify

- **No end-to-end recovery guarantee.**
  - Lemma A.1 covers one noiseless singleton bin.
  - There is no bound on false positives or false negatives in $\mathcal{K}$, and no error bound on $\hat F$.
  - There is no analysis of how peeling errors propagate, and no calibration of γ = 0.9.
  - The complexity derivation assumes $s=O(d\log n)$ without justification.
- **No ground truth.**
  - All real-model evaluation is surrogate R² or proxies (removal, human labels). Nothing tests whether SPEX recovers *known* interactions; there is no synthetic function with planted coefficients and no exhaustive $2^n$ check at small *n*.
  - So "sparsity" is inferred from a sparse model fitting reasonably well. On DROP and HotpotQA, R² ≈ 0.5–0.6 leaves 40–50% of the variance unexplained.
- **The metric favours SPEX.** R² is measured on *uniform* random masks, which is exactly the measure the Fourier/Banzhaf basis is orthonormal under. Shapley-kernel methods are scored outside their weighting, and KernelSHAP is not designed for faithfulness. Reporting R² under other mask distributions (low masking rates, near the full input) would be fairer.
- **Masking validity.** Replacing with `[UNK]` or blurring produces off-distribution inputs, and there is no comparison with other ablation types. The `[MASK]`/`[UNK]` inconsistency should be resolved from the code.
- **Statistics.**
  - No seeds, no variance across random $\mathbf{M}_c$, no CIs.
  - Each *n* group has only about 20–25 examples (HotpotQA and DROP have 100 split across groups).
  - Results are reported mainly as best-of-baselines in the figures.
- **Missing baselines.**
  - Direct Fourier LASSO (A.2) is not shown as a baseline.
  - Other sparse-WHT methods (e.g. Amrollahi et al., 2019) are not compared.
  - Faith-Banzhaf restricted to a pre-screened feature subset, or hierarchical grouping, is not compared.
  - Möbius against Fourier robustness is argued, not measured.
- **Untested regimes.**
  - Dense or high-degree functions, with degree above *t* = 5.
  - Many small coefficients, the "long tail".
  - Noisy, stochastic value functions: sampled generation, API nondeterminism. GPT-4o mini outputs came from API logprobs, and their noise is not characterized.
  - Correlated features, and sensitivity to *C*, *t* and γ.
- **No insufficiency signal is reported.**
  - The algorithm produces natural diagnostics: undecodable bins (multitons) and residual bin energy after peeling. Neither is reported or calibrated.
  - The user gets a surrogate with no warning when the sparse model is inadequate, other than R² measured on extra held-out queries.
- **Small inconsistencies.**
  - Table 1's SV formula lacks the −2 factor that eq. 46 has.
  - "Average" in §5.2 against "sum" in Algorithm 4.
  - The DROP citation error and the group-list mismatch.
  - The intro says $\tilde O(sdn)$ and the appendix says $O(sdn\log n)$.
- **Basis-dependence of "interaction".** Fourier/XOR interactions differ from AND/Möbius interactions. A function that is sparse in one basis can be dense in the other (see the toy example below), so claims of "recovering the interaction" depend on the basis chosen.

## Code and reproducibility

- **Repo:** https://github.com/basics-lab/spectral-explain, MIT license, created 2024-11-06, last push 2026-06-29. Top level: `src`, `experiments`, `data`, `results`, `tests`, `pyproject.toml`.
  - Installable with `pip install spectralexplain`; `pip install -e .[dev]` adds the extras for experiments.
  - The API is `spex.Explainer(value_function, features, algorithm="spex"|"proxyspex", max_order)`, with output in fourier/mobius/bii/sii/fbii/fsii/stii.
  - The README tells users to prefer the implementations in **shapiq** (https://github.com/mmschlk/shapiq), which "receives much more frequent maintenance".
  - An optional `ExactSolver` needs a Gurobi license.
  - The paper's code is forked from Erginbas et al. (2023). It depends on `galois` for BCH.
- **Completeness:** The repo has experiment and data folders. I did **not verify** whether the exact 160/100/100 example IDs, configs or plotting scripts are present, and I did not run it.
- **What reproduction needs.**
  - Sentiment (DistilBERT) is CPU-feasible: about 16k–43k forward passes per example at *b* = 8, and fewer at *b* = 4.
  - HotpotQA and DROP need Llama-3.2-3B in 8-bit on a GPU, with about 20k–40k generations per example and a HF token.
  - VQA needs LLaVA-NeXT-Mistral-7B.
  - Trolley needs a paid OpenAI API and depends on a dated model snapshot, so it is not exactly reproducible.

## Relevance to NDL-H001

**What SPEX already covers.**
- Recovering a sparse set of *interactions*, of any order up to about *t*, from *non-adaptive* binary interventions.
- The query count is $\approx C2^b t\log n$, i.e. logarithmic in *n* for fixed sparsity. That is the "reduced number of interventions" half of H001.
- The value function is generic ($f:\{0,1\}^n\to\mathbb{R}$). The same machinery applies directly to ablating **internal components** (neurons, heads, SAE latents) instead of input tokens, although the paper never does this.
- A Fourier-to-Möbius conversion (eq. 26) links back to the $c_0+c_Aa+c_Bb+c_{AB}ab$ (Möbius/AND) parameterization used in INV-01.

**What it does not cover.**
- **No explicit recovery-error guarantees** beyond Lemma A.1, and no false-discovery control.
- **No mechanism to detect insufficient evidence**: no abstention, no certificate, no CI.
- No adaptive sampling.
- No internal-component experiments, and no mean or resample ablations.

**Toy check tied to INV-01.** I computed this myself; it is not from the paper. Take the INV-01 table: f(0,0)=0, f(1,0)=10, f(0,1)=10, f(1,1)=10, an OR gate.
- In the Möbius basis: $c_0=0,\ c_A=10,\ c_B=10,\ c_{AB}=-10$.
- In SPEX's Fourier convention (eq. 1, with *m* = 1 meaning enabled): $F(\emptyset)=7.5$, $F(A)=F(B)=F(AB)=-2.5$. All four coefficients are nonzero.
- The eq. 26 check holds: $I^M(\{A,B\})=4\cdot(-2.5)=-10$, $I^M(\{A\})=-2(-2.5-2.5)=10$, $I^M(\emptyset)=0$.
- Takeaway: an OR over *k* units is Möbius-sparse ($2^k-1$ terms plus a constant of 0) but has all $2^k$ Fourier coefficients nonzero. A wide OR/AND of *k* > *t* units is a **natural counterexample** to SPEX's degree-*t* assumption.

**Experiments a small lab could run (CPU-scale).**
1. **Planted ground truth.** Build $f$ on *n* = 64–1024 with *s* planted Fourier coefficients (vary *s*, degree *d* ≤ / > *t*, coefficient decay, Gaussian noise σ). Measure exact-support recovery, coefficient error, false positives and false negatives as functions of queries. Compare with Fourier LASSO, Faith-Banzhaf-2 and random-mask Banzhaf. This fills the paper's missing ground-truth evaluation.
2. **Breaking cases.**
   - Wide AND/OR gates over *k* = 6–10 units: dense in Fourier, degree above *t*.
   - Majority functions.
   - Many equal small coefficients.
   - Two strong coefficients colliding in one bin.
   Record whether SPEX fails *silently*, i.e. reports a confident sparse $\hat f$ while R² is low.
3. **Insufficiency detector.** Log the fraction of undecodable bins, the residual $\sum\|\mathbf{U}_c(\mathbf{j})\|^2$ after peeling, and agreement across independent $\mathbf{M}_c$ draws or bootstrap repeats. Test whether these predict held-out R² and support errors. This would directly prototype the "detect when evidence is insufficient" part of H001.
4. **Internal components on a toy model.** Take a trained small MLP or 1–2-layer transformer on a synthetic task with known circuits, and treat *n* = 64–512 neurons or heads as features. Compare zero, mean and resample ablation as the "mask", and check whether the recovered interactions are stable across ablation types.
5. **Guarantees layer.**
   - Wrap SPEX's output with held-out verification queries: estimate R² or each coefficient on fresh random masks, with a concentration bound (Hoeffding or empirical Bernstein) for bounded $f$.
   - Under adaptive follow-up queries, use anytime-valid confidence sequences. This is the bridge to the CIF-style certification also on our reading list.
   - Use **ProxySPEX** (arXiv 2505.17495, not read here) as the inference-efficient comparison once its full text has been read.
