# What Can Activation Patching Actually Establish? Reachable-State Geometry and the Limits of Mechanistic Evidence

- **Citation:** Ankush Kadu (corresponding author), Ananth Kalyanasundaram, Aswanth Krishnan, all at QpiAI, India. arXiv:2611.39166 [cs.LG], v1, submitted 28 Nov 2026. I checked the ID against the arXiv abstract page and the arXiv API: the title matches and v1 is the only version. The arXiv comments say it was "Accepted as a poster at the NeurIPS 2026 Workshop TAE (Trust-AI-Eval)", with 30 pages, 5 figures and 7 tables. The repo README says the workshop version contained errors and that the arXiv version corrects them, listing 57 corrections in `CORRECTIONS_LEDGER.md`. So the arXiv text is a **corrected post-acceptance version**, not the accepted one. URLs: https://arxiv.org/abs/2611.39166, https://arxiv.org/pdf/2611.39166v1, code at https://github.com/Ankush-kadu/activation-patching-reachable-state-geometry
- **What was read:** the full text of the arXiv v1 PDF, all 30 pages, extracted with PyMuPDF. That covers §1–7, the references and Appendices A–O. Figures were read only through their captions and the text extracted from them; I did not inspect the plots visually. I did not use the HTML version. From the repo I read only `README.md` and `docs/REPRODUCTION_DETAILS.md`, the first ~3,000 characters of `CORRECTIONS_LEDGER.md` (entries C01–C08 of 57), and the file listing. I did not read the preregistration document (`prereg/`), the analysis scripts or the rest of the corrections ledger, and I did not run any code.

## Problem
Circuit explanations reuse single-site patching effects, for example "patching head X moves the logit difference by +0.5". That reuse assumes the effect *transports*: X would still contribute +0.5 after an upstream head changes. The paper asks two questions:
1. Which candidate mechanisms can a given intervention family distinguish, as decided only from the internal states it reaches and before any readout is scored?
2. Does a specific head's effect actually carry over?

The authors frame it as an experimental-design problem. The analyst chooses the replacement at site A, but the network decides where B lands, so the design points must be read off the recorded states (§1, related work).

## Method

**Setup and definitions (§2).** A chart maps the outputs of $k$ sites to a state $z\in Z$, and the readout $y$ is a logit difference. An intervention family $Q$ has the reachable set $R_Q=\{z(q):q\in Q\}$. A mechanism hypothesis is a function $f:Z\to\mathbb{R}$, taken from a linear class $F$.

**Definition 1 (blind space; resolving preorder).** Restrict each hypothesis to the reachable set:
$$\mathrm{Res}_Q:F\to\mathbb{R}^{R_Q},\quad f\mapsto f|_{R_Q},\qquad N(Q,F)=\ker(\mathrm{Res}_Q|_F),$$
$$Q_1\succeq_F Q_2 \iff N(Q_1,F)\subseteq N(Q_2,F).$$
- Pooling evidence shrinks the blind space: $N(Q_1\cup Q_2,F)=N(Q_1,F)\cap N(Q_2,F)$.
- Interventions interpolate a site's output: $o_\text{clean}+\alpha(o_\text{donor}-o_\text{clean})$, with $\alpha=1$ meaning the raw donor and values outside $[0,1]$ extrapolating.

**Reachable sets of the three families on a two-site edge**, where $b=e(a)$ is where B lands when A is patched:
- Single-site (recompute) $S$: $\{(a,e(a))\}\cup\{(a_0,b)\}$.
- Clamping: $\{(a,b_0)\}\cup\{(a_0,b)\}$.
- Joint patching sets both outputs at once.

**Blind generators on an affine edge.** For $e(a)=ma+c$:
- Recompute generator: $g_R=(a-a_0)(b-ma-c)$. It vanishes on both single-site arms.
- Clamped generator: $g_C=(a-a_0)(b-b_0)$, with $g_C-g_R=m(a-a_0)^2$.
- Adding $\lambda g_R$ to any hypothesis leaves every single-site prediction unchanged. It does change B's effect, by $\lambda(a-a_0)(b-b_0)$.

**Polynomial results (§3, App. B).** Take $F=P_{\le d}$. Then $N(Q,P_{\le d})=I(R_Q)\cap P_{\le d}$, and the onset is $d^*(Q)=\min\{d:N\neq0\}$.
- **Theorem 2 (operator-slice).** Suppose the pinned branch $\{(a_0,b):b\in B_0\}$ has $B_0$ infinite, and the recompute branch $\Gamma=\{(a,e(a))\}$ is an infinite subset of $V(P)$, with $P$ irreducible and not a multiple of $a-a_0$. Then $I(A_0\cup\Gamma)=((a-a_0)P)$ and $d^*=1+\deg P$.
- Affine edges give $d^*=2$.
- Normalisation edges $e(a)=\beta+\omega a/\sqrt{\kappa a^2+\epsilon}$ give an irreducible quartic $P=(b-\beta)^2(\kappa a^2+\epsilon)-\omega^2a^2$, so $d^*=5$ (RMSNorm and LayerNorm slices).
- Lemma 6: a sigmoid edge satisfies no polynomial relation. Two-key softmax and gated linear-attention slices therefore have $d^*=\infty$.
- **Proposition 5.** Recompute and clamped designs have the same Hilbert profile, $H(d)=2d+1$. Yet for $m\ne0$ and $d\ge2$ each misses directions the other sees, and $N_R\cap N_C=h\cdot P_{\le d-3}$ with $h=(a-a_0)(b-ma-c)(b-b_0)$. Counting constraints therefore does not rank designs.
- **Proposition 3 (k polynomial arms).** $\mathrm{rank}(\mathrm{Res}_Q|_{P_{\le d}})\le 1+d\sum_i\eta_i$, so $\dim N\ge\binom{d+k}{k}-(1+d\sum_i\eta_i)$. Here $\eta_i$ must include composed downstream degrees. On a chain example the composed bound is 76, the exact rank 59, and the naive bound 41.
  - Affine arms attain $1+kd$. At $d=3$ the blind fraction is 30.0% for $k=2$, 50.0% for 3, 62.9% for 4 and 71.4% for 5.
  - A product grid with at least $d+1$ values per axis resolves the full class; for $d=3$, four values per axis are enough.

**Weak identification in trained models (§4).** With feature map $\varphi$ and state weighting $\mu_Q$:
- Energy of a hypothesis difference: $E_Q(h)=\mathbb{E}_{\mu_Q}[h^2]=\theta^\top G_Q\theta$, where $G_Q=\mathbb{E}_{\mu_Q}[\varphi\varphi^\top]$.
- Held-out ratio $r(h)=E_J(h)/E_S(h)$: the direction is fixed on one half of the rows and scored on the other.
- $g_R$ is estimated without readouts: $a_0$ comes from the B-patched arm, and $(m,c)$ from a least-squares fit of $b$ on $a$ along the A-patched arm.

**Search for weakly constrained directions (§6).** On training rows, solve the covariant generalised eigenproblem
$$(G_S+\lambda G_\text{ref})w=\nu(G_J+\lambda G_\text{ref})w,\quad G_\text{ref}=\tfrac12(G_S+G_J),\ \lambda=10^{-6},$$
then score each eigenvector on held-out rows.
- Null: the "same-family envelope", built by splitting $S$ into halves and taking leave-one-capture-out 2.5th/97.5th percentiles.
- The spectrum is invariant under a basis change $\varphi\mapsto L\varphi$ (App. K).

**Four-point transport contrast (§5).** This test needs no chart. Let $Y(u,v)$ be the readout with A set to $u$ and B forced to $v$, where 0 means the clean output.
$$\Delta_B(v)=Y(0,v)-Y(0,0),\quad Y(u,v)-Y(u,0)=\Delta_B(v)+\mathrm{TC}(u,v),$$
$$\mathrm{TC}(u,v)=Y(u,v)-Y(u,0)-Y(0,v)+Y(0,0).$$
- TC is zero at every tested $(u,v)$ exactly when B's effect transports.
- Single-site patching observes $Y(u,v_\text{rec}(u))$, so it reaches neither the joint corner nor the clamped corner.
- Numerical floor: re-execute the rows in reverse order with batch size 7 instead of 16.

**Assumptions.**
- One scalar coordinate per site, a chart choice.
- A linear hypothesis class, polynomial of total degree ≤3 in the experiments.
- The exact theorems hold only on idealised two-site slices or polynomial arms, in stated coordinates (Remark 4).
- Output replacement by interpolation toward donors.

**Cost.**
- The geometry audit needs only the recorded states plus Gram and eigen computations on 10- or 20-dimensional classes, which is CPU-cheap.
- TC needs "two extra readouts per tested state" (Conclusion).
- Per capture: 448 single-site rows, 256 joint rows and a clamped arm.
- Only state recording and corner execution need GPU time (App. D).

## Experimental setup

**Models:**
- GPT-2 small.
- Qwen3-8B.
- Qwen3.5-9B-Base.

**Tasks** (five; citations only): IOI (Wang et al.), induction (Olsson et al.), capital (Meng et al.), greater-than (Hanna et al.), agreement (Finlayson et al.). Prompt construction details are not given in the text I read: **not verified**.

**Geometry study (§4, §6):**
- 185 screened two-site captures across 10 model × task cells and 38 (cell, prompt) groups (Table 5).
- Sites are attention-block outputs, each projected on the unembedding difference of the task's two answer tokens and then whitened.
- GPT-2 layer pairs appear in repo filenames as 5–7, 5–10, 6–9 and 7–9; Qwen3.5 pairs as 19–23, 5–7 and 7–11. These come from the repo listing only and were not verified against the paper.

**Single-site family $S$:** 32 donors × 7 coefficients, α ∈ {−0.5, −1/6, 1/6, 0.5, 5/6, 7/6, 1.5}, on each arm, giving 448 rows.

**Joint family $J$:** 256 rows in a fixed sparse pairing, row $16i+j$ pairs donors $2i,2j$ with coefficient indices $(i+j)\bmod 7$ and $(3i+j)\bmod 7$. It is not a full product grid. The "unmatched" variant uses raw donors at α=1.

**Analysis protocol:**
- Class: cubic polynomials, 10 dimensions for 2 sites and 20 for 3 sites (App. I).
- Split: S 224/224, J 128/128.
- Screen: exclude captures with sd(Y_joint) < 0.15. This is the only use of readouts in §4/§6.

**Ablation type:** donor replacement or interpolation, a resample-style intervention with extrapolation outside [0,1]. No zero or mean ablation is used.

**IOI transport (§5):**
- S-Inhibition heads 7.3, 7.9, 8.6, 8.10 × Name Movers 9.6, 9.9, 10.0, giving 12 published pairs.
- Controls: heads 0.5, 1.2, 2.9, 3.4 × the same Name Movers.
- Exploratory run: 3 base prompts; 31/36 published and 28/36 control captures survived the screen and errors.
- Each capture: single-site arms, clamped arm and 256 joint states.
- The working-model chart is weight-derived. $a$ is the leading singular direction of $W_O^{SI}W_Q^{NM}$; $b$ is the Name Mover's direct effect on the logit difference (App. L).

**Preregistered replication (App. O):**
- 8 unused IOI templates × 3 prompts = 24 prompts.
- 576 captures (12 published + 12 control pairs per prompt).
- GPT-2 small in float32, with validity gates V1–V5.

**Baselines:**
- $g_C$, the classical one-at-a-time interaction.
- 200 random Gaussian directions per capture.
- The same-family envelope.
- Control heads.
- Predicting TC = 0.
- An additive-only refit.

**Metrics:** the held-out J/S energy ratio; escape counts; RMS of TC in logits and as a percentage of the B-arm swing or of the typical effect; held-out R²; Wald-envelope coverage.

**Seeds:** a seed selects the prompt and donors. Three seeds per layer triple in App. I; ten donor partitions for the R² values.

**Precision:** the support-matched and IOI query-chart captures are float32. Some unmatched captures (GPT-2 IOI, Qwen3.5-9B) are bfloat16.

**Compute:** hardware and GPU-hours are not reported (**not verified**). The paper says verification needs only a CPU and re-collecting captures needs a GPU.

## Main results

**Exact results (§3, App. B; Fig. 2 left):**
- $d^*$ = 2 for affine, 5 for RMSNorm and LayerNorm, ∞ for softmax and gated slices.
- The SVD residual numerically reaches precision at the proved onset for the affine and RMSNorm slices. The softmax residual keeps decreasing, and numerics cannot certify that no relation exists.
- Blind fractions at d=3: 30.0%, 50.0%, 62.9% and 71.4% for k = 2–5.

**Trained models (§4; Table 5):**
- Both S and J have full numerical rank in the cubic class in all 185 captures, so neither is exactly blind.
- $r(g_R)>10$ in 171/185 captures; $r(g_C)>10$ in 144/185.
- Overlap: both 143, $g_R$ only 28, $g_C$ only 1, neither 13 (App. E).
- $g_R$ beats its own capture's 95th random-direction percentile in 180/185. Cell medians of that percentile range from 7.02 to 11.4.
- Cell medians of $r(g_R)$ range from 22.4 (Qwen3.5-9B induction) to 3972 (Qwen3.5-9B capital); GPT-2 IOI is 244.
- Spearman between $r(g_R)$ and edge strength: −0.869.
- The median $r(g_R)$ is 874 on weak edges and 38.7 on strong edges, where 93/107 strong-edge captures exceed 10×.
- On strong edges the median $r(g_R)/r(g_C)$ is 2.29.

**Robustness (App. H, I, J):**
- Donor-index holdout: $g_R$ exceeds 10× in 173/185. However, in 72/185 captures a held-out donor's patch-A trajectory duplicates a training donor's.
- Prompt groups: 28/38 for $g_R$ and 17/38 for $g_C$; bootstrap 2.5th percentile 87.4%.
- Unmatched joint family: 79/82 captures above 10× (Table 4).
- Three sites (App. I, 12 GPT-2 captures): full rank. The median minimum held-out $\log_{10}(E_S/E_J)$ is −7.7 at degree 3 and −3.87 at degree 2. Minima escape the envelope in 12/12 captures; maxima in 0/12.
- Synthetic check: the least-energy direction's projection residual onto span{g, ag, bg} is 6.92×10⁻⁷ with no noise and ≤0.0185 up to noise 10⁻¹, against a random 1st percentile of ≥0.439.

**Pitfalls (§6, App. E, F; Table 3, Fig. 4):**
- Pitfall 1: reverse escapes fall from 105/185 with the unmatched grid to 44/185 with the interior protocol, 22/185 with the symmetric protocol and 9/185 with the matched grid. Reverse escapes are associated with stronger edges (matched Spearman 0.284).
- Pitfall 2: with the chart fitted on the scored capture, recompute-weak escapes occur in 103/170 and clamped-weak escapes in all retained captures. Holding out donors leaves 75/170. With the chart from another seed, 26/120. In the unembedding chart the median absolute whitened slope is 0.0359; in the selected chart the median |m| is 1.07.

**Transport (§5, Table 1):**
- Exploratory run: median RMS TC is 0.00709 logits, which is 0.427% of the B-arm swing and 2.62% of the typical effect.
- The median within-capture maximum |TC| is 17.4% of the typical effect, with a maximum of about 0.30 logits. The IQR of the RMS is 0.00472–0.0133.
- The median swing is 1.65 logits, never below 0.67, and is a median 6.47× the typical effect (0.322 logits).
- Replication: H1abs passed (Vt < 0.10 logits in 8/8 templates; median 0.0128). H1rel passed (V_rel < 1% in 8/8; range 0.519–0.882%).
- Per-capture relative RMS: 90th percentile 1.85%, maximum 6.86%.
- Floor: published captures cleared 10× their float32 floor in 281/281; controls in only 111/268. Median control RMS was 2.33×10⁻⁴ against 0.012 for published captures. H2 is floor-limited.

**Single-site working model (§5; Table 6, Fig. 5, App. L):**
- Held-out RMS error predicting TC is 7.45 logits, against 0.010 for predicting zero.
- Full-cubic held-out R² on joint readouts is −439; an additive-only refit reaches 0.70.
- Wald coverage of |TC| at all 256 states: 12/31 captures (single-site) and 1/31 (joint).
- The pooled-covariance test rejects γ=0 in 26/31 published and 0/28 control captures. Under five alternative covariances, controls reject in 8–16 of 28.
- Design gap: median 2.68×10⁴, or 5977 when each family is standardised separately. The median single-site width is 72.1× the executed RMS.
- In the replication: the single-site prediction is worse than zero in 281/281; pooled tests reject in 223/281 published and 0/268 control captures, while controls reject in 69–142/268 under alternative covariances.

## Hypotheses and claims

The status labels are the authors' own (Table 2, App. A). The first two columns paraphrase the claim and the evidence behind it.

| Claim | Evidence | Status (authors) |
|---|---|---|
| The operator on the edge fixes the single-site onset $d^*$: 2 affine, 5 RMSNorm and LayerNorm, ∞ softmax and gated | Theorem 2, Lemma 6, irreducibility proof; Fig. 2 numerics | supported (proved, on analysed slices in stated coordinates) |
| For affine designs at fixed d≥2, the unresolved fraction grows with k | Proposition 3; 30.0% to 71.4% | supported (proved) |
| Recompute and clamped designs have equal Hilbert profiles but incomparable blind spaces | Proposition 5 | supported (proved) |
| Trained-model S and J are exactly blind in the cubic class | Full numerical rank in all 185 captures | falsified (no exact blindness; the issue is weak evidence) |
| The readout-free named direction $g_R$ is S-weak (r>10) | 171/185; 180/185 beat random 95th percentile | supported, post hoc |
| $g_R$ beats the classical $g_C$ | 171 vs 144 of 185; advantage grows with edge strength | supported, post hoc (descriptive) |
| Unmatched ranges inflate reverse escapes | 105/185 → 9/185 when matched | supported, post hoc |
| Selecting the chart on the scored states inflates the apparent recompute/clamped gap | 103/170 vs 26/120 cross-seed (unpaired cohorts) | "consistent with", post hoc; true gap size inconclusive |
| Single-site evidence alone does not determine TC | Algebraic identity | supported (exact) |
| Executed TC is small on the tested IOI grids | Median 2.62% of the typical effect | exploratory |
| Smallness replicates on fresh templates | H1abs 8/8, H1rel 8/8 | supported (replicated; margins set after the exploratory analysis) |
| The IOI edge's TC exceeds that of control heads (H2) | Controls resolved in only 111/268 | inconclusive (floor-limited); the transport section stays exploratory |
| A single-site cubic predicts TC well, with calibrated intervals | Error 7.45 vs 0.010; R² −439; coverage 12/31 | falsified (exploratory) |
| Single-site rejection of γ=0 is a specific detection of non-additivity | 26/31 vs 0/28 pooled, but controls 8–16/28 under alternative covariances | not supported: covariance-sensitive (exploratory) |
| A circuit frozen under one family degrades reciprocally under the other | Registered gate (faithfulness ≥0.85, drop ≥0.25 both ways) | falsified (failed, App. G) |
| Lens-style charts have distinctive weak subspaces beyond compression controls | 12 GPT-2 IOI captures; effect not specific to the attention-output unembedding | falsified (failed, App. G) |
| A workshop-version claim about a contribution "roughly half again its reported size" | Corrections ledger C07 | withdrawn (repo `CORRECTIONS_LEDGER.md`, not the paper body) |
| Worst-case spectral or certification bounds | Matrix Bernstein plus Davis–Kahan are vacuous (eigengaps ≈0.003) | not tested / no certification claimed (App. K) |

## Limitations stated by the authors
- The blind space depends on the class and the chart by construction, so the framework gives "no context-free answer". Full rank in a chart does not show the coordinates capture the algorithm (§7).
- The geometry results use one coordinate per site, and a chart can itself discard an interaction.
- The exact theorems cover only idealised two-site slices and polynomial arms. They say nothing about whether full transformers have exactly blind mechanisms (Remark 4).
- §4 is a post hoc re-analysis of 185 screened captures that share prompts and tasks, so no population claim is made. The joint design is sparse, and the named direction has not been validated on fresh captures.
- The readout screen makes the sample readout-conditioned.
- Escape counts are descriptive and p-values nominal. The envelope's 2.5% rate is not established, since half-sizes differ and prompts are shared.
- Donor holdout is not a disjoint-content validation (72/185 duplicates). The cross-seed chart control shares prompts in 10/120 captures and uses unpaired cohorts.
- The chart-selection variance ratio is controlled by the regulariser: at most 16 donor directions in 768 dimensions.
- Transport covers only GPT-2 small, the published head pairs, output replacement with the Name Mover forced, and the tested grid. It does not test the query pathway and does not contradict path-patching findings.
- The control comparison is floor-limited and confounded with depth: controls sit in layers 0–3, published heads in 7–8.
- The replication margins were set after the exploratory analysis. One template (T7) shares the phrase "went to" with an inspected template.
- No certification: held-out energies are not certificates, because test rows are a deterministic complement on a fixed grid.
- Mixed precision: some unmatched captures are bfloat16.
- The order of registration versus results for the support-matching comparison cannot be verified (App. E). The chart-selection experiment has no dated preregistration (App. F).
- Two registered hypotheses failed (App. G).
- LLMs assisted with code, protocol, algebra checks, review and writing (App. N).

## Limitations we identify
- **Results depend on the chart.** Every geometry result lives in one projection per site. A 1-D projection on the unembedding difference makes edges nearly flat (slope 0.0359), which is exactly the regime where $g_R\approx g_C$. The paper therefore says little about interactions in directions orthogonal to the answer-token readout, which is the case where recompute and clamp differ most.
- **Weak identification is measured with energy ratios that are scale-free.** A large $r$ does not imply a behaviourally relevant gap; the authors note this. There is no calibrated link from energy ratio to recovery error in logits. For our purposes, "ten times less visible" is not an error guarantee.
- **The transport test is pairwise and exhaustive per state.** It checks additivity at the executed corners for one edge. There is no scheme for choosing which pairs or higher-order sets to test among many sites, so it scales as (pairs × states × 2 extra passes). Higher-order (≥3-way) transport is not executed; App. I is geometry only.
- **The headline transport result is "small on average"**, but per-state maxima reach 17.4% of the typical effect, about 0.30 logits. Using RMS as the aggregation unit could hide localised strong interactions, and no criterion on the maximum was registered.
- **Positive and negative results cannot be told apart for controls.** Published TCs were well above the floor while control TCs mostly sat at it. Small TC alone therefore cannot distinguish "no interaction" from "interaction below numerical resolution" at weak edges. This matters for any method claiming to detect insufficient evidence.
- **Missing baselines:**
  - Sparse Fourier or Walsh–Hadamard interaction recovery (SPEX-style) on the same sites.
  - Full factorial or random-mask designs at matched intervention budgets.
  - Mean or zero ablation.
  - Path patching as an alternative estimator of the same transport question.
  - Attribution-patching approximations to TC.
- **Untested regimes:**
  - MLP sites, residual-stream sites and SAE features (the SAE arm was omitted).
  - Models other than GPT-2 for the transport test; Qwen is used only in the geometry study.
  - Non-IOI circuits for TC.
  - Interventions on the query pathway, the mechanism Wang et al. actually claim.
- **Sample sizes and dependence.** The transport results rest on 12 head pairs, with heads shared across pairs. The head-level statistics (e.g. p = 0.0143) are acknowledged as descriptive, but n is very small.
- **Pipeline errors in the workshop version.** The corrections ledger lists 57 corrections from the workshop version, including procedural leakage (C01: the edge was fitted on rows that included the held-out half) and a code error (C05: only two of four contrast terms were evaluated). The claim ledger is a strength, but the volume of corrections suggests the pipeline is error-prone. The ledger was **not independently verified** by us.
- **Theory gap.** The theorems are about exact blindness, while the empirical regime is ill-conditioning. There is no theorem connecting finite-sample energy or eigengaps to identifiability error; the authors' own bounds are vacuous.

## Code and reproducibility
- **Repo:** https://github.com/Ankush-kadu/activation-patching-reachable-state-geometry. License MIT, according to the GitHub API. Created 2026-11-01, last pushed 2026-11-28.
- **Completeness, as claimed in the README and REPRODUCTION_DETAILS:**
  - Analysis scripts (`e0/*.py`) and intervention captures (`e0/*.npz`, JSON artifacts).
  - The preregistration with frozen hashes, the 576 replication captures, and `MANIFEST.sha256`.
  - A claim ledger (`ledger_paperA.py --verify`) that re-derives every number from hashed artifacts, plus `claims_paperA.json/.tex`.
  - The corrections ledger, the manuscript sources, and pytest tests (`e0/test_attribution_adequacy.py`, `e0/test_heldout_semantics.py`).
- None of this was run by us. The README notes "arXiv: link added after posting", so it may lag the arXiv version.
- **Verification:** CPU only, Python 3.13 plus `requirements.txt`; `pdflatex`/`bibtex` to rebuild the paper.
- **Re-collection:** needs a GPU and GPT-2 small for the replication (`e0/replicate_transport.py --mode pilot|fresh`). The Qwen3-8B and Qwen3.5-9B captures need GPU memory for 8–9B models; the paper gives no hardware details (**not verified**).
- **CPU-feasible for a small lab:**
  - Ledger verification.
  - Re-analysis of the stored captures.
  - Plausibly re-collecting the GPT-2 small IOI transport captures on CPU (124M parameters; about 700 forward passes per capture). This is an estimate and untested.

## Relevance to NDL-H001
NDL-H001 v2: recover relevant neural interactions with a reduced number of interventions, with explicit guarantees on recovery errors, and detect when the available evidence is insufficient.

**What it already covers:**
- **Detecting insufficient evidence before scoring.** This is the closest match. $N(Q,F)$ and the Gram energy $G_Q$ tell you, from recorded states alone, which interaction directions a design cannot or barely can constrain. That is a principled design audit (checklist items 1–3).
- **A sharp negative result on reduced interventions.** Single-site designs leave 30–71% of a cubic class unresolved at k = 2–5 on affine edges. Any "reduced intervention" scheme must include off-arm (joint or clamped) states; four values per axis resolve the degree-3 class for 2 sites.
- **A direct, model-free estimator of pairwise interaction**, TC, with a re-execution numerical floor as a resolution criterion. The float32-floor gate is a concrete "evidence insufficient" rule.
- **Our INV-01 lesson is the binary case of TC.** On Boolean masks, $f(a,b)=c_0+c_Aa+c_Bb+c_{AB}ab$, and TC with $u,v$ = "disabled" gives $f(1,1)-f(1,0)-f(0,1)+f(0,0)=c_{AB}$. For the lesson's table that is $10-10-10+0=-10$. In mask coordinates, single-site knockouts reach only $k+1$ of $2^k$ vertices. That is the paper's blindness on a Boolean design, and it connects the paper to Walsh–Hadamard and SPEX-style recovery.

**What it does not cover:**
- **No recovery-error guarantees.** The authors explicitly make no certification claim, and their spectral bounds are vacuous. The CIF line (Asiaee 2026, which the paper cites) is the candidate for anytime-valid guarantees.
- **No sparse or efficient search over many components.** The work is pairwise or three-site, with per-state exhaustive corner execution and no compressed sensing. Sparse transforms like SPEX are not discussed or compared (SPEX is not cited).
- No higher-order interaction estimation beyond geometry, and no adaptive design. Tigas et al. are cited as the "constructive counterpart" but not used.
- No link from energy ratio to error in logits.

**Possible counterexamples and tensions for H001:**
- **Normalisation edges.** If a reduced design is built from single-site-like arms through RMSNorm or LayerNorm, polynomial blindness only starts at degree 5. A method that certifies "all interactions up to degree 4 recovered" could still be fooled by degree-≥5 terms the design is exactly blind to.
- **Softmax and gated edges.** These have $d^*=\infty$ yet are badly ill-conditioned in trained models. "Identifiable" is not the same as "recoverable with bounded error at finite budget", so guarantees must be stated in energy or conditioning terms, not rank.
- **The float32 floor.** True interactions near the numerical floor (controls: median RMS 2.33×10⁻⁴ against a floor of ~2.8×10⁻⁵) make "no interaction" and "insufficient evidence" indistinguishable without a floor gate.
- **Chart choice.** Selecting the chart on the scored states manufactures apparent complementarity. Any H001 pipeline that learns its basis or features must fit it on disjoint prompts and donors.

**Experiments a small lab could run (CPU-scale):**
1. **Toy-network onset check.** Build two- and three-site MLPs with affine, LayerNorm and softmax edges. Verify $d^*$ = 2, 5, ∞ and the Proposition 3 fractions. Then measure how the blind space and energy behave under random Boolean-mask designs (Walsh–Hadamard / SPEX sampling) versus single-site designs at an equal intervention budget.
2. **Planted-interaction recovery curves.** On toy models with known sparse Walsh coefficients, compare TC-based pairwise estimation, full $2^k$ factorial, and sparse-Fourier recovery. Plot error against number of interventions, and test whether the Gram energy predicts which planted terms fail.
3. **Evidence-insufficiency gate.** Combine the paper's re-execution floor with a sequential or anytime-valid test (CIF-style) on TC. Check its false "transports" rate on planted interactions near the floor.
4. **Reproduce TC on GPT-2 small IOI on CPU.** Use the released prompts and heads, add max-|TC| criteria, and compare against Boolean mask or mean ablation in place of interpolation.
5. **CPU-only audit of the released captures** (`ledger_paperA.py --verify`). Recompute $r(g_R)$ with chart and donor splits fully disjoint in content, which the authors did not achieve.

---
I verified the arXiv ID, the metadata and the full PDF text, and read the repo README and reproduction doc. I did not view the figures, read the preregistration or most of the corrections ledger, or run any repo code; anything I couldn't check is marked "not verified".
