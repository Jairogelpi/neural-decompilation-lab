# MechRL: Reinforcement Learning Agents Perform Circuit Discovery for Mechanistic Interpretability

- **Citation:** Barsat Khadka (School of Computing Sciences and Engineering, The University of Southern Mississippi). arXiv:2605.26343 [cs.LG]. v1 was submitted on 25 May 2026 and v2 was revised on 28 Jun 2026. It is a preprint and no venue is listed. URLs: https://arxiv.org/abs/2605.26343, https://arxiv.org/html/2605.26343v2, https://arxiv.org/html/2605.26343v1
- **What was read:** I read the full v2 HTML end to end: abstract, §1–7, references and Appendix A.1–A.3. Figure images were not inspected; only their captions and the text that describes them. Values plotted only in Fig. 2, 3, 4a–c and 5 are therefore **not verified** unless the text or Tables 3–4 state them. I also read the full v1 HTML to compare versions.
  - **Version differences:** v1 is essentially a different paper (see the last section). It was a head-level, zero-ablation RL agent trained on induction and IOI, with a contrastive reward and docstring as the single held-out task.
  - **NeurIPS 2026 version:** I found no mention of NeurIPS or any other venue in the v2 text or on the abstract page. Any NeurIPS version and its differences are **not verified**.

## Problem
Automated circuit discovery methods (ACDC, EAP, EAP-IG, learned edge masks) run from scratch for every behaviour. The author's phrase is that discovery is "automated, but not amortised." The paper asks whether circuit discovery can be learned as one procedure that is trained once across behaviours and transfers to behaviours never seen in training. The setting is edge-level circuits in GPT-2 small. Only step 3 of the workflow is automated: pruning to a sparse faithful subgraph. Choosing the behaviour, building the dataset and metric, and interpreting the circuit stay manual.

## Method
**Computation graph.** The edge-level graph of Hanna et al. (2024) has 158 nodes: 144 attention heads, 12 MLPs, the token input and the logits. A head's Q, K and V count as separate inputs, giving about 32,000 edges.

**Prefilter.** For each behaviour, edges are ranked by EAP-IG attribution (5 integration steps) using the behaviour's own metric. The top \(K=3000\) edges, spanning \(M\) parent components, become the candidate set. Multiple choice uses a KL-attribution prefilter instead (Table 3, †). \(K=3000\) is described as the smallest \(K\) whose ceiling reaches 0.9 for every behaviour (Fig. 4a).

**Patching / ablation type.** Edges outside the circuit are overwritten with their activations from the corrupted run (interchange/resample-style patching with paired corrupted inputs). The model is run on the clean input. This is not zero or mean ablation.

**Faithfulness** (Eq. 1). KL is measured between the full model and the patched circuit, using next-token distributions at the prediction position:
\[
f = 1-\frac{\mathrm{KL}}{\mathrm{KL}_{\text{cut}}},
\]
where \(\mathrm{KL}_{\text{cut}}\) is the KL with every edge cut. So \(f=1\) means a perfect match and \(f=0\) means the empty circuit. \(f\) is not clamped, so it can be negative.

**MDP** \((\mathcal S,\mathcal A,T,r,\gamma)\), with objective \(\max_\theta \mathbb E_{\pi_\theta}[\sum_t \gamma^t r_t]\) (Eq. 2), optimised with PPO.
- **State:** \(s_t=(X^e,X^n,m_t,g_t)\).
  - \(X^e\in\mathbb R^{K\times16}\) holds per-edge features: signed EAP-IG score, normalised rank, parent and child layer, layer distance, parent and child type one-hots, and a QKV one-hot.
  - \(X^n\in\mathbb R^{M\times7}\) holds per-node features: layer, type one-hot, out-degree, summed |score|.
  - \(m_t\in\{0,1\}^K\) is the mask of edges still present.
  - \(g_t\in\mathbb R^6\) holds step fraction, \(f_t\), fraction of edges kept, \(f_t-f_{t-1}\), ceiling \(c_i\), and headroom \(f_t-\tau\).
  - All features are normalised within each behaviour (Table 1, App. A.3).
- **Actions:** stop; a batch cut of \(N\in\{1,3,10,30\}\) edges; or a node cut (remove all remaining out-edges of one component). Cuts are permanent.
- **Transition:** deterministic. Each action costs one forward pass, including a batch cut of 30 edges. An episode ends on stop or after 150 steps.

**Reward.** Potential-based shaping (Eqs. 3–4):
\[
\Phi(f,k)=w\Big(1-\frac{k}{K}\Big)-\lambda\max(0,\tau-f),\qquad r_t=\Phi(f_{t+1},k_{t+1})-\Phi(f_t,k_t).
\]
- Cutting an already-removed edge costs \(-0.01\). Stopping gives 0.
- The target is set per behaviour: \(\tau_i=c_i-\delta\), where \(c_i\) is the faithfulness of the full candidate set.
- Values: \(w=1\), \(\lambda=5\), and \(\delta=0\), so \(\tau_i=c_i\) (App. A.2). §3.2 instead says \(\delta\) is "a small margin". This is an internal inconsistency.

**Policy.** One network shares policy and value. It handles a variable \(K\) and \(M\) through per-edge and per-node MLP embeddings (\(H=128\)), with mean- and max-pooled context (Eq. 5).
- Four heads: action type, edge, node and value.
- A batch cut is sampled one edge at a time, re-scoring after each pick. The log-probability is \(\log p_{\text{type}}(N)+\sum_l \log p_{\text{edge}}(e_l\mid e_{1:l-1})\) (Eq. 6). The stated reason is to avoid removing two edges that only matter together.

**Training.**
- Multi-task PPO with GAE over 12 behaviours. Each episode samples one behaviour, and PCGrad combines the per-behaviour gradients.
- 1200 iterations × 512 transitions, γ=0.99, λ_GAE=0.95, clip 0.2, entropy 0.01, value coefficient 0.5, gradient clip 0.5, 4 epochs × 4 minibatches, Adam 2.5e-4 annealed linearly to 0.

**Deployment and cost** (Fig. 5 caption, §5.3).
- **Deployment:** best-of-16, stated as 17 rollouts × ~150 steps ≈ 2.5k forward passes per behaviour. Why it is 17 rollouts for best-of-16 is not explained.
- **Warm-start:** 80 iterations on one held-out behaviour, about 40k passes.
- **Training:** about \(6\times10^5\) passes, consistent with 1200×512.
- **Not counted:** the EAP-IG prefilter cost (forward plus backward passes, 5 integration steps) and the evaluation of \(c_i\) are not included in these pass counts.

## Experimental setup
- **Model:** GPT-2 small, frozen.
- **Training behaviours (12):** four variants each of IOI, greater-than and docstring. Variants change the sentence frame or function signature (App. A.1).
- **Held-out behaviours (7):** gendered pronoun, subject–verb agreement, acronyms, simple syllogism, opposite syllogism, country–capital (no published sparse circuit) and multiple choice (Table 2).
- **Data:** 20 clean/corrupted pairs per behaviour. The paper does not say whether separate pairs are used for prefiltering, training and evaluation: **not verified**.
- **Per-behaviour metric:** logit diff, prob diff (greater-than) or KL (multiple choice). It is used for the prefilter and the validity controls. \(f\) (KL) is used for the reward and for all reported faithfulness.
- **Ceilings \(c_i\):** IOI 0.93–0.99, greater-than 0.95–0.98, docstring 0.85–0.92; held-out between 0.92 and 1.00 (Table 2).
- **Metrics:** faithfulness \(f\), minimality \(|C|\) (edges), cost (forward passes), compared at matched \(f\ge0.9\).
- **Validity battery (§4.1):**
  - Ground-truth component recovery against published circuits.
  - Necessity: \(f\) of the full model with the circuit knocked out, where ≈0 is desired.
  - Specificity: \(f\) of a random same-size subgraph, where ≈0 is desired. The pool the random edges are drawn from and the number of draws are **not stated**.
- **Baselines (§5.3):** ACDC with a threshold sweep τ ∈ {0.001, 0.003, 0.01}, taking the smallest circuit that reaches f ≥ 0.9; EAP-IG greedy with logit-difference and KL attribution; a from-scratch RL policy (200 iterations vs 80 for warm-start); and top-|C|-by-score at matched size (§5.2). "Same computation graph" is stated, but whether ACDC ran on the full 32k-edge graph or on the 3000-edge candidate set is **not verified**. §5.3 contains an unrendered citation key, "conmy2023automated".
- **Seeds and variance:** no number of seeds, no error bars and no confidence intervals are reported anywhere in v2.
- **Compute:** v2 only acknowledges MCSR. No GPU type or wall-clock time is given. v1 reported a single L40S, with about 2.5 h at K=1 and about 6 h at K=5 for its older head-level setup.

## Main results
**Zero-shot transfer** (Table 3), reported as zero-shot f / |C| → warm-start f / |C|, then necessity, specificity and component recovery (all three for the zero-shot circuit).

| Behaviour | Zero-shot f / \|C\| | Warm-start f / \|C\| | Necessity | Specificity | Components |
|---|---|---|---|---|---|
| Gendered pronoun | 0.997 / 628 | 0.995 / 390 | 0.00 | 0.00 | 7/7 |
| Subject–verb | 0.920 / 480 | 0.937 / 440 | 0.00 | 0.00 | 11/12 |
| Acronyms | 0.956 / 491 | 0.957 / 445 | 0.00 | 0.00 | 7/8 |
| Simple syllogism | 0.826 / 1175 | 0.920 / 290 | 0.04 | 0.00 | 5/5 |
| Opposite syllogism | 0.847 / 779 | 0.943 / 700 | −0.05 | 0.00 | 9/9 |
| Country–capital | 0.843 / 753 | 0.892 / 650 | 0.00 | 0.00 | — |
| Multiple choice† | 0.874 / 819 | 0.933 / 700 | −0.01 | 0.00 | 3/3 |

- Four of the seven zero-shot circuits are below f = 0.9.
- **Note:** gendered pronoun goes from 0.997 zero-shot to 0.995 warm-start, a small drop. The text says warm-start is "at least as faithful" on all seven.

**Warm-start vs from-scratch** (§5.1, Fig. 3). After 200 iterations, from-scratch circuits are 1.3–3.3× larger (median 1.65×) at comparable or lower f on 6 of 7 behaviours. On the seventh it is no smaller and less faithful. Both reach the f target within a few tens of iterations.

**Beyond the prefilter** (§5.2, Fig. 4b–c).
- At matched size, the agent's circuit is at least as faithful as the top-|C|-by-score circuit on 9 of 10 behaviours. Subject–verb is the zero-shot exception, which warm-start fixes.
- "Discordant" edges (kept by the agent but ranked below the top-|C| cutoff) make up 30–50% of each circuit, against 63–85% expected for a random subset.
- Deleting the discordant edges lowers f on 9 of 10 behaviours; simple syllogism is the exception. The magnitudes are only in Fig. 4c: **not verified**.

**Comparison with per-behaviour search** (Table 4, at f ≥ 0.9; Policy = trained policy for IOI, greater-than and docstring, warm-started policy for the held-out seven):

| Behaviour | ACDC \|C\| | ACDC f | ACDC passes | EAP-IG ld | EAP-IG kl | Policy \|C\| | Policy f | Policy passes |
|---|---|---|---|---|---|---|---|---|
| IOI | 211 | 0.90 | 11918 | 1000 (.91) | 1500 (.91) | 1123 | 0.96 | 2528 |
| Greater-than | 84 | 0.94 | 4383 | 100 (.93) | 100 (.92) | 464 | 0.98 | 2529 |
| Docstring | 502 | 0.94 | 19940 | 2000 (.90) | 3000 (.87)† | 725 | 0.89 | 2448 |
| Gendered pronoun | 67 | 0.94 | 4155 | 100 (.98) | 100 (.98) | 390 | 0.99 | 2422 |
| Subject–verb | 163 | 0.91 | 6590 | 700 (.92) | 700 (.92) | 440 | 0.94 | 2539 |
| Acronyms | 103 | 0.94 | 3401 | 100 (.91) | 100 (.90) | 445 | 0.96 | 2427 |
| Simple syllogism | 108 | 0.93 | 7682 | 3000 (.90)† | 3000 (.87)† | 290 | 0.92 | 2446 |
| Opposite syllogism | 155 | 0.92 | 9782 | 2000 (.90) | 3000 (.95) | 700 | 0.94 | 2494 |
| Country–capital | 113∗ | 0.72 | 5171 | 3000 (.89)† | 3000 (.92) | 650 | 0.89 | 2364 |
| Multiple choice | 217 | 0.94 | 9599 | 2000 (.91) | 2000 (.91) | 700 | 0.93 | 2551 |

(∗ ACDC never reaches 0.9, best shown; † EAP-IG greedy never reaches 0.9 within K = 3000.)

- ACDC is smaller on 9 of 10 behaviours. EAP-IG greedy is treated as forward-pass-free. The policy sits in the dominated interior of the cost–minimality plane (Fig. 5b).
- The policy's docstring (0.89) and country–capital (0.89) rows are below the 0.9 match criterion, though Table 4 lists them as matched.
- Held-out policy passes in Table 4 count only deployment. The roughly 40k warm-start passes behind those circuits are not included.

## Hypotheses and claims
| Claim | Evidence | Status as reported |
|---|---|---|
| Circuit discovery is a learnable, transferable procedure | One frozen policy gives circuits for 7 held-out behaviours (Table 3) | Supported |
| The frozen policy recovers faithful circuits zero-shot | f is 0.826–0.997; 4/7 are below 0.9 (Table 3) | Supported by the authors. Partial by their own 0.9 criterion |
| Warm-start (80 iterations) reliably improves transferred circuits | f up on all non-saturated behaviours, \|C\| down (Fig. 2, Table 3) | Supported. Size gain is "modest" except for simple syllogism |
| What transfers is a general pruning skill, not memorised circuits | Warm-start vs from-scratch: 1.3–3.3× smaller (Fig. 3) | Supported ("most direct evidence") |
| The policy improves on its prefilter ranking | ≥ top-\|C\| f on 9/10 (Fig. 4b) | Supported. Subject–verb zero-shot is a negative case |
| The policy keeps causally needed edges that attribution undervalues | 30–50% discordant; deleting them lowers f on 9/10 (Fig. 4c) | Supported. Simple syllogism is a negative case |
| The circuits are genuine, not reward hacking | Component recovery 7/7 … 11/12; necessity ≈ 0; specificity = 0 (Table 3) | Supported |
| The policy matches per-behaviour search on size and cost | Table 4, Fig. 5 | **Falsified** (stated as a negative result): ACDC smaller on 9/10, EAP-IG cheaper |
| Total compute is saved | Training ≈ 6×10⁵ passes | Explicitly **not claimed** |
| ACDC always finds a faithful circuit | Country–capital best is 0.72 | Negative result for the baseline |
| Attribution-greedy failure is a property of the proxy, not of the scoring target | ld → kl moves which behaviours fail (Table 4) | Supported (authors' reading) |
| Method applies to diffuse circuits (induction) | Needed about 16k candidate edges; induction excluded | **Not tested / negative**: excluded |
| Scaling to larger models | — | Not tested |

## Limitations stated by the authors
- **Prefilter dependence.** EAP-IG top-K does part of the discovery, and the ceiling \(c_i\) caps the faithfulness the agent can reach.
- **Diffuse behaviours.** Induction needs about 16k candidate edges, which is intractable, so it was excluded. K = 3000 is a compromise.
- **Circuit size.** Circuits are larger than ACDC's, because the agent is trained for amortised transfer rather than minimality.
- **Single model.** Only GPT-2 small is validated, and the action space makes scaling a separate challenge.
- **No compute saving.** Total compute is not reduced; training costs about 6×10⁵ passes.
- **Future work.** A learned world model predicting the effect of edits on faithfulness, so the agent could plan over the full graph without a prefilter.

## Limitations we identify
- **"Zero-shot" is not search-free.** Each held-out behaviour still needs a hand-built dataset with corrupted pairs, a gradient-based EAP-IG prefilter, the ceiling \(c_i\) and the target \(\tau_i=c_i\). It also needs best-of-16 rollouts, about 2.5k real forward passes in which the reward signal is visible. Choosing the "most faithful" rollout is per-behaviour search. The prefilter's cost is left out of every cost comparison.
- **The validity controls are weak relative to circuit size.**
  - Circuits have 290–1175 edges inside a 3000-edge pool built by attribution. Recovering 3–12 canonical heads is likely at the base rate. There is no control for component recall of the top-K pool itself or of a random same-size subset of the pool. The 3000-edge candidate set probably already contains every canonical component.
  - Specificity uses a random subgraph without saying what it is drawn from. If drawn from the full 32k graph, f ≈ 0 is nearly guaranteed.
  - Necessity ≈ 0 means the knocked-out model behaves like the empty circuit. With \(f\) normalised by \(\mathrm{KL}_{\text{cut}}\), knocking out a large share of the important edges gives this easily.
- **The discordant-edge test has no size-matched control.** Deleting 30–50% of a circuit's edges would likely lower f whichever edges they were. The fair comparison is to delete the same number of concordant or random in-circuit edges.
- **No statistics.**
  - No seeds, variance or CIs.
  - Only 20 prompt pairs per behaviour, with no stated held-out prompts. Circuits may overfit the 20 prompts that both the prefilter and the reward use.
  - Best-of-16 selection on the same data inflates f, a winner's-curse effect.
- **Inconsistencies in the text.**
  - δ is described as a small margin in §3.2 but set to 0 in App. A.2.
  - Table 4 calls f = 0.89 rows "matched f ≥ 0.9".
  - Warm-start is said to be "at least as faithful", but gendered pronoun drops slightly.
  - There is an unrendered citation key in §5.3.
  - "17 rollouts" for best-of-16 is unexplained.
- **The baseline setup is ambiguous or uneven.**
  - The ACDC graph (full or candidate set) is not stated.
  - The ACDC sweep has only 3 thresholds.
  - The from-scratch RL gets 200 iterations against a policy pretrained on about 6×10⁵ passes.
  - Missing comparisons: edge-mask learning (Bhaskar et al., 2024), which the paper cites; EAP-IG plus a cheap greedy refinement inside the candidate set; random-policy pruning.
- **Interactions are handled only implicitly.** The batch-cut re-scoring targets edges "that only matter together" (§3.3), but there is no evaluation of whether redundant or AND/OR structure is recovered. Irreversible cuts plus a hinge at \(\tau\) favour greedy-style failure on redundant circuits. v1 explicitly found that single-unit ablation misses Name-Mover/Backup redundancy.
- **No guarantee or uncertainty notion.** The stopping rule is learned, faithfulness is a point estimate over 20 pairs, and there is no detection of insufficient evidence beyond the a-priori ceiling \(c_i\).
- **Ground truth is thin.** The gendered-pronoun reference is a hackathon report, and the multiple-choice reference circuit has only 3 components.

## Code and reproducibility
- **v2 links no code.** The only "GitHub" text in the v2 HTML is the arXiv "Report GitHub Issue" widget.
- **v1 repo:** v1 links https://github.com/BarsatKhadka/causality-RL. Checked via the GitHub API on 2026-12-21:
  - No license is declared (`license: null`).
  - Last push was 2026-05-25, the v1 submission date. The repo holds folders "phase 1"–"phase 6", `cleanrl`, SLURM logs and `preprint_plan.md`.
  - The file tree has no files matching eap, edge, acdc, pcgrad or prefilter. The v2 edge-level pipeline therefore appears **absent**. Repo contents were not read in detail.
- **What reproducing v2 needs:**
  - GPT-2 small; an EAP-IG implementation on the Hanna et al. (2024) edge graph; ACDC.
  - The 19 behaviour generators. App. A.1 describes the templates only for IOI, greater-than and docstring, so the held-out behaviours would come from the cited papers.
  - PPO with PCGrad, and about 6×10⁵ forward passes plus warm-starts. GPU is implied but unspecified.
  - Seeds, the exact prompts, and rollout and selection details are unspecified.

## Relevance to NDL-H001
**Already covered by this work:**
- It frames "number of interventions" as a first-class cost (forward passes per circuit) and reports it against ACDC, EAP-IG and the policy. This matches the "reduced number of interventions" axis.
- Batch interventions (one forward pass for up to 30 edges) and amortisation across tasks are both ways to cut intervention counts.
- It gives direct empirical evidence that attribution proxies misrank edges on diffuse behaviours. Some low-attribution edges are load-bearing.
- It gives a practical ceiling notion \(c_i\) (the best achievable within a candidate set).

**Not covered:**
- No explicit guarantees on recovery error: no bounds, no confidence intervals, no false-inclusion or false-exclusion rates.
- No detection of when evidence is insufficient. The policy always returns a circuit, and failures appear only as f below target after the fact.
- No explicit recovery of interactions, meaning higher-order or non-additive effects between edges such as AND, OR/redundancy or XOR.
- No statistical treatment of the 20-prompt sample, and no adaptive-sampling validity. Best-of-16 is adaptive selection without correction.
- Not usable at CPU scale as published: training costs about 6×10⁵ GPT-2 passes.

**Possible counterexamples:**
- **Redundancy (OR), like the INV-01 didactic table** f(0,0)=0, f(1,0)=f(0,1)=f(1,1)=10, i.e. \(c_{AB}=-10\). Each edge alone is unnecessary once the other is present. Irreversible pruning plus a faithfulness hinge can cut either one and keep the other, so it returns an arbitrary member of the pair and reports no ambiguity. There is no signal that the evidence cannot identify which edge is "the" circuit.
- **AND / XOR interactions with zero marginal attribution.** The EAP-IG prefilter, which is gradient-linear, can exclude such edges before the agent acts. They are then unrecoverable, and the ceiling \(c_i\) hides the loss only if it stays high.

**CPU-scale experiments a small lab could run:**
1. **Synthetic planted-circuit benchmark.** Build small MLP or attention-only toy models, or pure Boolean "intervention functions", with known sparse Walsh–Hadamard/Möbius coefficients: additive, AND, OR-redundant, XOR. Compare top-K attribution, greedy pruning (ACDC-style), random pruning and a sparse-Fourier recovery approach (SPEX-like). Measure exact support recovery and interventions used, for example on the didactic f(a,b) example extended to n = 20–200 components.
2. **Prefilter blind-spot test.** For planted interactions with zero first-order effect, measure how often an attribution top-K pool excludes them as a function of K. This directly tests the MechRL design assumption.
3. **Uncertainty on faithfulness.** Bootstrap or concentration bounds on \(f\) over the 20 prompt pairs, plus held-out prompts and corrected best-of-k selection. Report when a circuit's lower confidence bound falls below \(\tau\), as an "insufficient evidence" flag.
4. **Fairer controls, reusable for any circuit method.** Component recall of a random same-size subset of the candidate pool, and size-matched deletion of in-circuit edges for the discordant-edge claim.
5. **Optional GPT-2-small CPU check.** IOI or greater-than with about 20 pairs: count ACDC versus EAP-IG plus greedy-refinement forward passes inside a 3000-edge pool. Deterministic, a few thousand passes, likely feasible on CPU, though not verified.

**Version note (v1 vs v2):** v1 ("RL over 144 heads") used zero-ablation and a contrastive reward: task logit-diff drop minus the wikitext-2 cross-entropy increase. It trained a 290→256→256 MLP PPO policy on induction and IOI, with docstring as the only held-out task.
- It reported reaching the per-episode oracle within noise (e.g. IOI 2.976 vs oracle 2.948), and 96% of the oracle on docstring with best-of-5.
- It found no Name Movers among IOI picks and attributed that to redundancy.
- v2 replaced this with an edge-level, resample-patching, KL-faithfulness formulation. It dropped induction (found to be diffuse) and moved docstring into training. v1's claims should not be cited as v2 results.

I did not view the figure images, so values that appear only in plots are marked "not verified". I did not read the code inside the v1 repo. Whether a NeurIPS 2026 version exists, and how it differs, is still open.
