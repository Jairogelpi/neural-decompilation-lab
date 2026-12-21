"""INV-01.04 benchmark library (see DESIGN.md and its addenda).

Planted spectra, estimators of the omitted energy E_{>2}, the two-point certified decision,
and the metrics. Pure NumPy plus scikit-learn for LASSO; CPU only.
"""
import math
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

DELTA, ETA, T_ENERGY = 0.05, 0.003, 0.03
C_CLIP = 0.5                       # bet clipping constant c of Appendix A
TUNING_SEEDS = range(0, 100)
EVAL_SEED_START = 1000             # evaluation seeds are >= 1000; tests use 500-999


class Infeasible(ValueError):
    """A configuration the design marks as not runnable (e.g. l1 > 1)."""


def n2(n):
    return 1 + n + n * (n - 1) // 2


def rng_for(seed, *key):
    """Independent stream per (seed, block, config, ...): SeedSequence spawn keys."""
    return np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=tuple(int(k) for k in key)))


# ---------------------------------------------------------------- planted spectra

@dataclass
class Planted:
    n: int
    supports: list                 # tuples of component indices (sorted)
    coefs: np.ndarray
    bound: float                   # certified max|v| (l1 norm)
    meta: dict = field(default_factory=dict)

    def __call__(self, X):
        X = np.asarray(X)
        v = np.zeros(len(X))
        for S, c in zip(self.supports, self.coefs):
            if len(S) == 0:
                v += c
            elif len(S) == 1:
                v += c * (1.0 - 2.0 * X[:, S[0]])
            else:
                v += c * (1.0 - 2.0 * (X[:, list(S)].sum(1) & 1))
        return v

    def level_energy(self):
        w = np.zeros(self.n + 1)
        for S, c in zip(self.supports, self.coefs):
            w[len(S)] += c * c
        return w

    @property
    def tail(self):
        return float(self.level_energy()[3:].sum())

    def low_order(self):
        """{S: θ_S} for planted |S| ≤ 2 (all other order ≤ 2 coefficients are 0)."""
        return {S: float(c) for S, c in zip(self.supports, self.coefs) if len(S) <= 2}


def _draw_sets(rng, n, k, count, taken):
    if count > math.comb(n, k) - sum(1 for s in taken if len(s) == k):
        raise Infeasible(f"cannot draw {count} distinct sets of size {k} from n={n}")
    out = []
    while len(out) < count:
        S = tuple(sorted(rng.choice(n, k, replace=False).tolist()))
        if S not in taken:
            taken.add(S); out.append(S)
    return out


def _finish(n, groups, rng, meta):
    supports, coefs = [], []
    for sets, amp in groups:
        signs = rng.choice([-1.0, 1.0], len(sets))
        supports += sets; coefs += list(amp * signs)
    coefs = np.array(coefs)
    l1 = float(np.abs(coefs).sum())
    if l1 > 1 + 1e-12:
        raise Infeasible(f"l1 = {l1:.3f} > 1")
    return Planted(n, supports, coefs, l1, meta)


def mode_e(n, rng, s2=5, s3=2, e_tail=0.006, dense=0.0, s1=6, T=T_ENERGY, k_dense=50):
    """Fixed total energy T. Omitted energy e_tail = order-3 part + dense part (orders 4-6)."""
    e3 = e_tail - dense
    if e3 < -1e-15 or (e3 > 0 and s3 == 0):
        raise Infeasible("omitted energy needs s3 > 0")
    rest = T - e_tail
    e1, e2 = (rest / 2, rest / 2) if s2 > 0 else (rest, 0.0)
    taken = set()
    groups = [(_draw_sets(rng, n, 1, s1, taken), math.sqrt(e1 / s1))]
    if s2:
        groups.append((_draw_sets(rng, n, 2, s2, taken), math.sqrt(e2 / s2)))
    if e3 > 0:
        groups.append((_draw_sets(rng, n, 3, s3, taken), math.sqrt(e3 / s3)))
    if dense > 0:
        avail = sum(math.comb(n, k) for k in (4, 5, 6))
        if avail < k_dense:
            raise Infeasible(f"only {avail} sets of order 4-6 for n={n}")
        sets = []
        while len(sets) < k_dense:
            sets += _draw_sets(rng, n, int(rng.integers(4, 7)), 1, taken)
        groups.append((sets, math.sqrt(dense / k_dense)))
    return _finish(n, groups, rng, dict(mode="E", s1=s1, s2=s2, s3=s3, e_tail=e_tail, dense=dense, T=T))


def mode_a(n, rng, s2=3, s1=4, s3=2, e3=0.006, amp=0.08, n_threshold=0):
    """Fixed amplitude |θ| = amp for planted order ≤ 2 terms; n_threshold extra pairs at |θ| = δ (P5)."""
    taken = set()
    groups = [(_draw_sets(rng, n, 1, s1, taken), amp)]
    if s2:
        groups.append((_draw_sets(rng, n, 2, s2, taken), amp))
    if n_threshold:
        groups.append((_draw_sets(rng, n, 2, n_threshold, taken), DELTA))
    if s3:
        groups.append((_draw_sets(rng, n, 3, s3, taken), math.sqrt(e3 / s3)))
    return _finish(n, groups, rng, dict(mode="A", s1=s1, s2=s2, s3=s3, e3=e3, amp=amp, n_threshold=n_threshold))


def masks(rng, m, n):
    """Uniform masks, one raw 64-bit draw per 64 components: the sequence does not depend on chunking."""
    w = (n + 63) // 64
    raw = rng.bit_generator.random_raw(m * w).astype("<u8")
    bits = np.unpackbits(raw.view(np.uint8), bitorder="little").reshape(m, w * 64)
    return bits[:, :n].astype(np.int8)


def correlated(rng, X, rho):
    """Each bit flipped independently with probability (1 − ρ)/2 (one float draw per bit: chunk-invariant
    as long as rng is used only for flips)."""
    return X ^ (rng.random(X.shape) < (1 - rho) / 2).astype(np.int8)


def chunk_size(n):
    return int(max(1000, min(100_000, 16_000_000 // max(n, 1))))   # ≤ 128 MB of float64 signs


class Counter:
    """Counts evaluations and (optionally) unique masks of one estimate."""

    def __init__(self, f, track_unique=False):
        self.f, self.evals, self._packed = f, 0, [] if track_unique else None

    def __call__(self, X):
        self.evals += len(X)
        if self._packed is not None:
            self._packed.append(np.packbits(X, axis=1))
        return self.f(X)

    @property
    def unique(self):
        if self._packed is None:
            return None
        P = np.concatenate(self._packed)
        return int(len(np.unique(P.view(np.dtype((np.void, P.shape[1]))))))


# ---------------------------------------------------------------- U-statistic via the Gram identity

class GramU:
    """Streaming sums A_S = Σ_i v_i χ_S(x_i) for |S| ≤ 2. Memory O(n²), time O(m n²).

    Σ_{i≠j} v_i v_j K₂(x_i ⊕ x_j) = Σ_{|S|≤2} A_S² − N₂ Σ v_i²  (Addendum 1, A1.5).
    """

    def __init__(self, n):
        self.n, self.m, self.s0, self.sv2 = n, 0, 0.0, 0.0
        self.a1, self.G = np.zeros(n), np.zeros((n, n))

    def update(self, X, v):
        S = 1.0 - 2.0 * X
        self.m += len(v); self.s0 += float(v.sum()); self.sv2 += float(v @ v)
        self.a1 += S.T @ v
        self.G += (S * v[:, None]).T @ S

    def sum_a2(self):
        g2 = float((self.G ** 2).sum() - (np.diag(self.G) ** 2).sum()) / 2
        return self.s0 ** 2 + float(self.a1 @ self.a1) + g2

    def tail(self):
        m = self.m
        w_low = (self.sum_a2() - n2(self.n) * self.sv2) / (m * (m - 1))
        return self.sv2 / m - w_low

    def theta_hat(self):
        """Plain Monte Carlo estimates θ̂_S = A_S / m: (θ̂_∅, θ̂_i, θ̂_ij matrix upper triangle)."""
        return self.s0 / self.m, self.a1 / self.m, self.G / self.m


def tail_direct(X, v):
    """Reference O(m² n) U-statistic (used only in tests)."""
    X = np.asarray(X, dtype=np.int64); n = X.shape[1]
    h = X @ (1 - X).T + (1 - X) @ X.T
    s = n - 2.0 * h
    K = 1 + s + (s ** 2 - n) / 2
    k = v[:, None] * v[None, :] * K
    m = len(v)
    return float(np.mean(v ** 2) - (k.sum() - np.trace(k)) / (m * (m - 1)))


def ustat_curve(f, n, budgets, rng):
    """U-statistic at nested budgets from one mask sequence; also returns final Gram state."""
    g, out, done = GramU(n), [], 0
    cs = chunk_size(n)
    for M in budgets:
        while done < M:
            c = min(cs, M - done)
            X = masks(rng, c, n); g.update(X, f(X)); done += c
        out.append(g.tail())
    return out, g


# ---------------------------------------------------------------- chosen-query estimators

def stab_sums(f, n, rho, pairs, rng):
    """(Σ f(x)f(y), Σ f(x)² + f(y)², pairs) over ρ-correlated pairs (2 evaluations each).

    Base masks and flips come from two child streams, so the pairs do not depend on chunking.
    """
    rx, rf = rng.spawn(2)
    sxy = sq = 0.0
    cs, done = chunk_size(n), 0
    while done < pairs:
        c = min(cs, pairs - done)
        X = masks(rx, c, n); Y = correlated(rf, X, rho)
        fx, fy = f(X), f(Y)
        sxy += float(fx @ fy); sq += float(fx @ fx + fy @ fy); done += c
    return sxy, sq, pairs


def poly_tail(nodes, gvals, ev2):
    """Interpolate g(ρ) = Σ ρ^k W_k at the nodes; Ê_{>2} = Ê[v²] − p(0) − p'(0) − p''(0)/2.

    With nodes (−ρ, 0, ρ) this is exactly the finite-difference estimator.
    """
    p = np.polynomial.Polynomial.fit(nodes, gvals, len(nodes) - 1).convert()
    c = np.pad(p.coef, (0, 3))
    return float(ev2 - c[0] - c[1] - c[2])


def cheb_nodes(D, r):
    return r * np.cos((2 * np.arange(D + 1) + 1) * np.pi / (2 * (D + 1)))


def chosen_query_tail(f, n, nodes, M, rng):
    """Spread M evaluations over the nodes (M / (2·len) pairs each); E[v²] from the same evaluations."""
    pairs = max(1, M // (2 * len(nodes)))
    g, sq = [], 0.0
    for r, rr in zip(nodes, rng.spawn(len(nodes))):
        sxy, s2, p = stab_sums(f, n, float(r), pairs, rr)
        g.append(sxy / p); sq += s2
    ev2 = sq / (2 * pairs * len(nodes))
    return poly_tail(np.asarray(nodes, float), g, ev2), 2 * pairs * len(nodes)


def stability_bound(f, n, rho, M, rng):
    """Plug-in estimate of the population bound E_{>2} ≤ (E[v²] − Stab_ρ)/(1 − ρ³) (ρ > 0).

    The population inequality holds; this noisy estimate of its right-hand side can fall below E_{>2}.
    """
    pairs = max(1, M // 2)
    sxy, sq, p = stab_sums(f, n, rho, pairs, rng)
    return (sq / (2 * p) - sxy / p) / (1 - rho ** 3), 2 * pairs


# ---------------------------------------------------------------- sparse order ≤ 2 fits

def design(X):
    """Order ≤ 2 Walsh features without the constant: [χ_i, χ_i χ_j (i<j)]."""
    S = 1.0 - 2.0 * X
    i, j = np.triu_indices(X.shape[1], 1)
    return np.hstack([S, S[:, i] * S[:, j]])


def dense_design_ok(M, n, cap_bytes=2 * 1024 ** 3):
    return M * (n2(n) - 1) * 8 <= cap_bytes


LASSO_MAX_ITER, LASSO_TOL = 20_000, 1e-6


def lasso_fit(X, v, alphas):
    """LASSO path over the whole grid (same call in tuning and evaluation), centred features and response.

    Returns ([(alpha, intercept, coefs)], diagnostics). intercept = v̄ − Φ̄·coefs.
    diagnostics: number of ConvergenceWarnings and iterations per alpha.
    """
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import lasso_path
    Phi = design(X)
    pm, mu = Phi.mean(0), float(v.mean())
    Phi -= pm
    a_sorted = np.sort(np.asarray(alphas, float))[::-1]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        alphas_out, coefs, _, n_iter = lasso_path(Phi, v - mu, alphas=a_sorted, max_iter=LASSO_MAX_ITER,
                                                  tol=LASSO_TOL, return_n_iter=True)
    fits = [(float(a), float(mu - pm @ coefs[:, k]), coefs[:, k]) for k, a in enumerate(alphas_out)]
    diag = dict(convergence_warnings=sum(issubclass(w.category, ConvergenceWarning) for w in caught),
                n_iter={f"{a:g}": int(i) for a, i in zip(alphas_out, n_iter)})
    return fits, diag


def ols_fit(X, v, chunk=20_000):
    """OLS on [1, order ≤ 2 Walsh features] by chunked normal equations (memory O(N₂²))."""
    p = n2(X.shape[1])
    A, rhs = np.zeros((p, p)), np.zeros(p)
    for k in range(0, len(v), chunk):
        Phi = np.hstack([np.ones((len(v[k:k + chunk]), 1)), design(X[k:k + chunk])])
        A += Phi.T @ Phi; rhs += Phi.T @ v[k:k + chunk]
    beta = np.linalg.solve(A, rhs)
    return float(beta[0]), beta[1:]


def fit_tail(ev2, intercept, coefs):
    return float(ev2 - intercept ** 2 - coefs @ coefs)


def low_order_vector(n, low):
    """Truth vector aligned with design() columns, plus θ_∅."""
    vec = np.zeros(n2(n) - 1)
    i, j = np.triu_indices(n, 1)
    pos = {(k,): k for k in range(n)}
    pos.update({(int(a), int(b)): n + t for t, (a, b) in enumerate(zip(i, j))})
    for S, c in low.items():
        if len(S):
            vec[pos[S]] = c
    return low.get((), 0.0), vec


# ---------------------------------------------------------------- certified two-point decision

class TwoPointCert:
    """Three-way labels for all N₂ order ≤ 2 coefficients (Addendum 1, A1.2).

    y = (vχ_S + 1)/2 ∈ [0, 1], d± = (1 ± δ)/2, level α' = α/N₂. Log-capitals of K⁺ and K⁻ at d± with
    WSR predictable bets λ_i (no dependence on m) clipped at c/m and c/(1−m). Labels:
    relevant ⇔ ½K⁺(d₊) ≥ 1/α' or ½K⁻(d₋) ≥ 1/α'; negligible ⇔ ½K⁻(d₊) ≥ 1/α' and ½K⁺(d₋) ≥ 1/α'
    (each crossing kept once reached: running intersection).
    """

    REL, NEG = 1, 2

    def __init__(self, n, alpha, delta=DELTA, c=C_CLIP):
        self.n, self.N = n, n2(n)
        self.alpha_p = alpha / self.N
        self.L = math.log(2 / self.alpha_p)
        self.dp, self.dm = (1 + delta) / 2, (1 - delta) / 2
        self.c, self.t = c, 0
        self.S = np.zeros(self.N); self.Q = np.zeros(self.N)
        self.logK = {k: np.zeros(self.N) for k in ("p_dp", "p_dm", "m_dp", "m_dm")}
        self.crossed = {k: np.full(self.N, -1) for k in self.logK}
        self.label = np.zeros(self.N, dtype=np.int8)
        self.when = np.full(self.N, -1)
        self.conflict = np.zeros(self.N, dtype=bool)
        self.ii, self.jj = np.triu_indices(n, 1)

    def chis(self, X):
        S = 1.0 - 2.0 * X
        return np.hstack([np.ones((len(X), 1)), S, S[:, self.ii] * S[:, self.jj]])   # (c, N₂)

    def update(self, X, v):
        if np.abs(v).max() > 1 + 1e-12:
            raise AssertionError("v outside [-1, 1]")
        Y = (v[:, None] * self.chis(X) + 1) / 2
        assert Y.min() >= -1e-12 and Y.max() <= 1 + 1e-12
        c_len = len(Y)
        i = self.t + np.arange(1, c_len + 1)[:, None]                     # 1-based step index
        csum = self.S + np.cumsum(Y, 0)
        mu_prev = (0.5 + np.vstack([self.S[None], csum[:-1]])) / i       # μ_{i−1}, uses y_1..y_{i−1}
        dev2 = (Y - mu_prev) ** 2
        qsum = self.Q + np.cumsum(dev2, 0)
        q_prev = np.vstack([self.Q[None], qsum[:-1]])
        s2_prev = (0.25 + q_prev) / i                                     # σ̂²_{i−1}
        lam = np.sqrt(2 * math.log(2 / self.alpha_p) / (s2_prev * i * np.log(i + 1)))
        steps = {"p_dp": (+1, self.dp), "p_dm": (+1, self.dm), "m_dp": (-1, self.dp), "m_dm": (-1, self.dm)}
        traj = {}
        for k, (sgn, d) in steps.items():
            cap = self.c / d if sgn > 0 else self.c / (1 - d)
            traj[k] = self.logK[k] + np.cumsum(np.log1p(sgn * np.minimum(lam, cap) * (Y - d)), 0)
        # Lemma 1 at the two points: K⁺ non-increasing, K⁻ non-decreasing in m (d₋ < d₊)
        assert np.all(traj["p_dm"] >= traj["p_dp"] - 1e-9) and np.all(traj["m_dp"] >= traj["m_dm"] - 1e-9)
        for k, tr in traj.items():
            hit = tr >= self.L
            first = np.where(hit.any(0), hit.argmax(0) + self.t + 1, -1)
            new = (self.crossed[k] < 0) & (first > 0)
            self.crossed[k][new] = first[new]
            self.logK[k] = tr[-1]
        self.S, self.Q, self.t = csum[-1], qsum[-1], self.t + c_len
        rel_t = _min_pos(self.crossed["p_dp"], self.crossed["m_dm"])
        neg_t = np.where((self.crossed["m_dp"] > 0) & (self.crossed["p_dm"] > 0),
                         np.maximum(self.crossed["m_dp"], self.crossed["p_dm"]), -1)
        both = (rel_t > 0) & (neg_t > 0)
        self.conflict |= both
        lab = np.where(rel_t > 0, np.where(both & (neg_t < rel_t), self.NEG, self.REL), np.where(neg_t > 0, self.NEG, 0))
        when = np.where(lab == self.REL, rel_t, np.where(lab == self.NEG, neg_t, -1))
        undecided = self.label == 0
        self.label[undecided] = lab[undecided]; self.when[undecided] = when[undecided]

    def truth_vector(self, low):
        th = np.zeros(self.N)
        th[0] = low.get((), 0.0)
        for S, c in low.items():
            if len(S) == 1:
                th[1 + S[0]] = c
            elif len(S) == 2:
                a, b = S
                th[1 + self.n + _pair_index(self.n, a, b)] = c
        return th


def _min_pos(a, b):
    return np.where((a > 0) & (b > 0), np.minimum(a, b), np.maximum(a, b))


def _pair_index(n, a, b):
    """Position of (a, b), a < b, in np.triu_indices(n, 1) order."""
    return a * n - a * (a + 1) // 2 + (b - a - 1)


def certify(f, n, alpha, M_max, rng, low, gap=0.03, chunk=2000):
    """Run the certified decision until every target coefficient is labelled or M_max evaluations.

    Completion is checked once per chunk, so cert.t (evaluations executed) can exceed the exact completion
    instant max(cert.when[target]); both are reported (cert_times).
    """
    cert = TwoPointCert(n, alpha)
    th = cert.truth_vector(low)
    target = np.abs(np.abs(th) - DELTA) >= gap - 1e-12
    while cert.t < M_max:
        c = min(chunk, M_max - cert.t)
        X = masks(rng, c, n); cert.update(X, f(X))
        if np.all(cert.label[target] > 0):
            break
    return cert, th, target


def cert_times(cert, target):
    """(M_cert_exact, M_cert_executed): first step at which every target coefficient is labelled
    (None if never), and evaluations actually consumed."""
    done = bool(np.all(cert.label[target] > 0))
    return (int(cert.when[target].max()) if done and target.any() else (0 if done else None)), int(cert.t)


def label_errors(labels, th, delta=DELTA):
    """Wrong labels: relevant with |θ| ≤ δ, negligible with |θ| ≥ δ (at |θ| = δ only abstention is right)."""
    wrong_rel = (labels == TwoPointCert.REL) & (np.abs(th) <= delta)
    wrong_neg = (labels == TwoPointCert.NEG) & (np.abs(th) >= delta)
    return wrong_rel | wrong_neg


def labels_at(cert, M):
    return np.where((cert.when > 0) & (cert.when <= M), cert.label, 0)


def threshold_labels(theta_hat, delta=DELTA):
    """Uncertified: relevant if |θ̂| > δ, otherwise negligible (never abstains)."""
    return np.where(np.abs(theta_hat) > delta, TwoPointCert.REL, TwoPointCert.NEG)


def theta_hat_vector(g):
    t0, t1, G = g.theta_hat()
    i, j = np.triu_indices(g.n, 1)
    return np.concatenate([[t0], t1, G[i, j]])


# ---------------------------------------------------------------- Q4 batch test (approximate)

def batch_lower_bounds(f, n, M, rng, alphas=(0.05, 0.01), batches=20):
    """One-sided batch-t lower bounds of E_{>2} at each α from the same M masks (consecutive batches of
    one stream). Approximate fixed-sample reference (Addendum 1, A1.3)."""
    from scipy.stats import t as student_t
    b = M // batches
    vals = []
    for _ in range(batches):
        g = GramU(n)
        X = masks(rng, b, n); g.update(X, f(X)); vals.append(g.tail())
    vals = np.array(vals)
    se = vals.std(ddof=1) / math.sqrt(batches)
    return {a: float(vals.mean() - student_t.ppf(1 - a, batches - 1) * se) for a in alphas}, b * batches


# ---------------------------------------------------------------- control C

def control_ladder(seed, n_hidden=12, n_inputs=4, width2=16):
    """W_k (k ≥ 2) and Möbius max |c_S| by order, logit vs probability, for the three ladder models."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from ndl import walsh as w
    rng = rng_for(seed, 9)
    M = w.masks(n_hidden).astype(float)
    xin = rng.normal(size=(n_inputs, 3))
    W1 = rng.normal(size=(3, n_hidden)); h = np.tanh(xin @ W1)              # (inputs, hidden)
    v_out = rng.normal(size=n_hidden)
    W2 = rng.normal(size=(n_hidden, width2)) / math.sqrt(n_hidden); u = rng.normal(size=width2)
    sig = lambda z: 1 / (1 + np.exp(-z))
    models = {
        "additive_linear": lambda e: (M * h[e]) @ v_out,
        "additive_sigmoid": lambda e: (M * h[e]) @ v_out,                  # same logit; probability = σ(logit)
        "mlp2": lambda e: np.tanh((M * h[e]) @ W2) @ u,
    }
    out = {}
    for name, logit in models.items():
        for metric in ("logit", "prob"):
            if name == "additive_linear" and metric == "prob":
                continue
            Wk, mob = np.zeros(n_hidden + 1), np.zeros(n_hidden + 1)
            for e in range(n_inputs):
                z = logit(e); t = z if metric == "logit" else sig(z)
                Wk += w.level_weights(w.fwht(t)) / n_inputs
                k = w.popcount(np.arange(2 ** n_hidden))
                c = np.abs(w.mobius(t))
                mob = np.maximum(mob, [c[k == j].max() for j in range(n_hidden + 1)])
            out[f"{name}/{metric}"] = {"W_k": Wk.tolist(), "mobius_max": mob.tolist(), "energy_above_1": float(Wk[2:].sum())}
    return out


def gate_sparsity(k):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from ndl import walsh as w
    x = w.masks(k)
    res = {}
    for name, t in (("AND", x.all(1).astype(float)), ("OR", x.any(1).astype(float))):
        res[name] = {"walsh_nonzero": int((np.abs(w.fwht(t)) > 1e-12).sum()),
                     "mobius_nonzero": int((np.abs(w.mobius(t)) > 1e-12).sum()),
                     "walsh_l1": float(np.abs(w.fwht(t)).sum())}
    return res


# ---------------------------------------------------------------- metrics

def rmse_curve(est, truth):
    """est: (R, K) estimates at K budgets; truth: (R,). Aggregate RMSE per budget."""
    est = np.asarray(est, float); truth = np.asarray(truth, float)[:, None]
    return np.sqrt(np.mean((est - truth) ** 2, axis=0))


def m_eps(budgets, rmse, eps):
    """Budget at which the aggregate RMSE curve falls below ε and stays below (last down-crossing).

    Log–log interpolation inside the crossing segment. Returns (M_ε, censored); if RMSE(M_max) > ε,
    returns (M_max, True). If the curve is below ε already at the first budget, returns (M_1, False).
    """
    b, r = np.log(np.asarray(budgets, float)), np.asarray(rmse, float)
    if r[-1] > eps:
        return float(budgets[-1]), True
    above = np.flatnonzero(r > eps)
    if len(above) == 0:
        return float(budgets[0]), False
    k = above[-1]                                    # last budget above ε; segment k → k+1 crosses
    if r[k + 1] <= 0:                                # log of 0: interpolate linearly in RMSE instead
        t = (r[k] - eps) / (r[k] - r[k + 1])
        return float(math.exp(b[k] + t * (b[k + 1] - b[k]))), False
    lr = np.log(r)
    t = (lr[k] - math.log(eps)) / (lr[k] - lr[k + 1])
    return float(math.exp(b[k] + t * (b[k + 1] - b[k]))), False


def wilson(k, n, conf=0.95):
    from scipy.stats import norm
    if n == 0:
        return 0.0, 1.0
    z = norm.ppf(1 - (1 - conf) / 2)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def coverage_verdict(k, n, alpha, n_cells):
    """A1.4: conservative if U < α (95 % Wilson); violation if L > α at 1 − 0.05/C; else inconclusive."""
    _, U = wilson(k, n, 0.95)
    L, _ = wilson(k, n, 1 - 0.05 / max(1, n_cells))
    return "conservative" if U < alpha else "violation" if L > alpha else "inconclusive"


def km_median(times, censored):
    """Kaplan–Meier median of times with right censoring; inf if survival never drops to ≤ 0.5."""
    t = np.asarray(times, float); c = np.asarray(censored, bool)
    order = np.lexsort((c, t)); t, c = t[order], c[order]
    s, at_risk = 1.0, len(t)
    for ti in np.unique(t):
        here = t == ti
        d = int((here & ~c).sum())
        if d:
            s *= 1 - d / at_risk
            if s <= 0.5:
                return float(ti)
        at_risk -= int(here.sum())
    return math.inf


def paired_bootstrap(a, b, stat=np.mean, B=2000, seed=0, conf=0.95):
    """CI of stat(a) − stat(b) resampling paired repetitions."""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (B, len(a)))
    d = np.array([stat(a[i]) - stat(b[i]) for i in idx])
    return tuple(np.quantile(d, [(1 - conf) / 2, 1 - (1 - conf) / 2]).tolist())
