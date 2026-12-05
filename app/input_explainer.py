"""Input-specific SHAP and LIME for the frozen HYBRID-1 ensemble.

Everything here explains ONE processed input vector x (the user's own input) and
the class the ensemble predicted for it. Nothing is read from the pre-computed
research explanations of training samples.

Model function
    f(x') = canonical ensemble probability, (P_LR + P_ET + P_XGB) / 3, computed
    by the research canonical adapter (notebook 13, cell 4). The adapter file is
    executed only from its verified bytes, exactly as the LIME production run did.
    The adapter gives the same ensemble as the app's prediction; the app checks
    the two agree for x before it explains anything.

Interpretable features
    The m genes that are mutated in x. Genes that are not mutated are never
    changed. Removing a mutation means setting that gene from 1 to 0. Both
    methods therefore answer the same question: how does the predicted-class
    probability change when the input's own mutations are removed?

SHAP (baseline Shapley values, reference = no mutated genes)
    v(S) = f(x restricted to the genes in S). phi_i is the Shapley value of gene
    i in this m-player game, for every class. Efficiency holds exactly:
    sum_i phi_i = f(x) - f(empty profile). Non-mutated genes equal the reference
    and get exactly zero (Shapley dummy property).
      m <= EXACT_MAX_M: exact, by enumerating all 2^m subsets.
      larger m: Monte Carlo permutation sampling with antithetic pairs; every
      sampled permutation telescopes, so efficiency still holds exactly, but each
      phi_i is an estimate and is reported with its standard error.
    This is NOT the research SHAP estimator (cpe2 / TreeExplainer with 20-row
    training backgrounds). The research values use a different baseline and are
    not numerically comparable.

LIME (research protocol LIME-S2-PILOT-v6, S2 removal-only)
    Parameters are read from the pinned v6 pre-registered config. Masks,
    distances, kernel, surrogate and every diagnostic follow the research core
    functions (core SHA 4e3394ef...). The LimeBase fit (feature_selection="none",
    Ridge alpha=1, kernel weights) is computed with the same normal equations on
    a sparse "removed" matrix, which keeps memory bounded. Tests check that this
    reproduces the published research coefficients.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_XAI_DIR = PROJECT_ROOT / "artifacts" / "input_xai"
CONFIG_PATH = INPUT_XAI_DIR / "lime_S2_v6_preregistered_config.json"
ADAPTER_PATH = INPUT_XAI_DIR / "canonical_adapter_source.py"

CONFIG_SHA256 = "e34f8f22bbe8e0e79f7e433b07c49d0fa62f01f693cc0501dd0ddb556c62a9ab"
ADAPTER_FILE_SHA256 = "f5eeba500de05cf47341375570c2e1384f136d684dce0e8dfc1d7f6f547faaf4"
ADAPTER_BODY_SHA256 = "f18a8b1d9d84f44432cae3f9160e3bf4e7a18e59e1764197395b82700e383a5d"
XGB_USED_COUNT = 1967
N_FEATURES = 18506
N_CLASSES = 10

# ---- Resource limits (explicit, see README) ----
MAX_EXPLAINED_GENES = 1000      # LIME v6 excludes m > 1000; SHAP uses the same bound
EXACT_MAX_M = 14                # exact Shapley up to 2^14 = 16,384 evaluations
SHAP_MIN_PAIRS = 10             # fewer antithetic pairs than this => SHAP unavailable
SHAP_MAX_PAIRS = 100            # at most 200 permutations
SHAP_NNZ_BUDGET = 30_000_000    # total stored mutations across all evaluated rows
SHAP_BLOCK_ROWS = 6_000         # rows per Monte Carlo block
SHAP_TIME_LIMIT_S = 40.0
LIME_TIME_LIMIT_S = 90.0
BATCH_NNZ = 1_500_000           # rows per model call are bounded by stored entries
BATCH_ROWS = 20_000
SEED_BASE_SHAP = 7_300_000      # seed = base + input fingerprint (mod 1e6)


class ExplanationUnavailable(Exception):
    """Raised when an explanation cannot be produced safely for this input."""


class ExplanationIntegrityError(Exception):
    """Raised when a pinned file or a model check fails."""


# --------------------------------------------------------------------------
# Pinned research files
# --------------------------------------------------------------------------

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_lime_config(path: Path = CONFIG_PATH) -> dict:
    data = Path(path).read_bytes()
    if _sha256_bytes(data) != CONFIG_SHA256:
        raise ExplanationIntegrityError("LIME v6 config SHA-256 mismatch.")
    cfg = json.loads(data)
    if cfg.get("protocol_id") != "LIME-S2-PILOT-v6":
        raise ExplanationIntegrityError("Unexpected LIME protocol id.")
    return cfg


def _cfg_number(text, pattern, name):
    m = re.search(pattern, text)
    if not m:
        raise ExplanationIntegrityError(f"Cannot parse {name} from the LIME config.")
    return float(m.group(1))


def lime_params(cfg: dict) -> dict:
    """All LIME parameters come from the pinned config, as in the research run."""
    sam, th = cfg["sampling"], cfg["thresholds"]
    reg = re.search(r"Ridge\(alpha=([0-9.]+), fit_intercept=True\)", cfg["surrogate"]["regressor"])
    if not reg:
        raise ExplanationIntegrityError("Unexpected surrogate regressor in config.")
    params = dict(
        r_max=float(sam["r_max"]),
        sigma=float(cfg["distance_kernel"]["sigma_primary"]),
        alpha=float(reg.group(1)),
        k_cap=int(_cfg_number(th["D6_stability"]["k"], r"min\((\d+),", "top-k cap")),
        sign_tol=_cfg_number(th["D6_stability"]["sign_definition"], r"beta > ([0-9.e-]+)", "sign tol"),
        flat_var=_cfg_number(th["D7_fidelity"]["flat_output_rule"], r"< ([0-9.e-]+)", "flat variance"),
        local_agreement_max=float(th["D7_fidelity"]["local_agreement_abs_g1_minus_fx_le"]),
        burden_ratio=_cfg_number(cfg["burden_separation"]["dominance_flag"], r">= ([0-9.]+) \*", "burden"),
        median_retained_min=float(th["D2_locality"]["median_retained_fraction_per_sample_min"]),
        n_heldout=1000,
        rep_step=int(_cfg_number(cfg["seeds"]["rule"], r"\+ (\d+)\*rep", "rep step")),
        half_offset=int(_cfg_number(cfg["seeds"]["half_N_rep"], r"\+ (\d+) \+ i", "half offset")),
        heldout_offset=int(_cfg_number(cfg["seeds"]["heldout"], r"\+ (\d+) \+ i", "heldout offset")),
        seed_base=int(cfg["seeds"]["base"]),
    )
    # Fixed values recorded in the research report (lime216B full216 report).
    expected = dict(r_max=0.5, sigma=0.25, alpha=1.0, k_cap=10, sign_tol=1e-12,
                    flat_var=1e-4, burden_ratio=0.8, rep_step=1000, half_offset=5000,
                    heldout_offset=9000, seed_base=20261201)
    for key, value in expected.items():
        if not math.isclose(float(params[key]), float(value), rel_tol=0, abs_tol=1e-15):
            raise ExplanationIntegrityError(f"LIME parameter {key} differs from the research run.")
    return params


def lime_n_rows(m: int) -> int:
    """v6 N_rule: N = min(max(2000, 20*m), 20000)."""
    return int(min(max(2000, 20 * m), 20000))


# --------------------------------------------------------------------------
# Canonical ensemble function
# --------------------------------------------------------------------------

class CanonicalEnsemble:
    """Wraps the verified research adapter around the app's cached frozen models."""

    def __init__(self, models: dict, feature_names: list[str]):
        if len(feature_names) != N_FEATURES:
            raise ExplanationIntegrityError("Feature list must have 18,506 genes.")
        data = ADAPTER_PATH.read_bytes()
        if _sha256_bytes(data) != ADAPTER_FILE_SHA256:
            raise ExplanationIntegrityError("Canonical adapter file SHA-256 mismatch.")
        lines = data.splitlines(True)
        if _sha256_bytes(b"".join(lines[3:])) != ADAPTER_BODY_SHA256:
            raise ExplanationIntegrityError("Canonical adapter body SHA-256 mismatch.")
        collapsed = json.loads(lines[1].decode().split("=", 1)[1].strip())

        xgb = models["xgboost"]
        trees = xgb.get_booster().trees_to_dataframe()
        used = sorted({int(f[1:]) for f in trees.loc[trees.Feature != "Leaf", "Feature"].unique()})
        if len(used) != XGB_USED_COUNT:
            raise ExplanationIntegrityError("XGBoost used-gene count differs from the research adapter.")

        ns = dict(np=np, sp=sp, lr=models["logistic_regression"], et=models["extra_trees"],
                  xgb=xgb, FEATURE_NAMES=list(feature_names), XGB_USED=np.asarray(used),
                  COLLAPSED_XGB_DOCUMENTED=collapsed)
        exec(compile(data, str(ADAPTER_PATH), "exec"), ns)
        self._predict = ns["canonical_predict_proba"]
        self.n_evaluations = 0

    def predict(self, X) -> np.ndarray:
        """Ensemble probabilities for CSR rows, evaluated in bounded batches."""
        X = sp.csr_matrix(X)
        out = np.empty((X.shape[0], N_CLASSES), dtype=np.float64)
        start = 0
        nnz_per_row = np.diff(X.indptr)
        while start < X.shape[0]:
            # grow the batch until the stored-entry or row bound is reached
            cum = np.cumsum(nnz_per_row[start:start + BATCH_ROWS])
            fit = int(np.searchsorted(cum, BATCH_NNZ, side="right"))
            stop = start + max(1, fit)
            out[start:stop] = self._predict(X[start:stop])
            start = stop
        self.n_evaluations += X.shape[0]
        return out


def rows_from_masks(keep_masks: np.ndarray, genes: np.ndarray) -> sp.csr_matrix:
    """x' rows: row r keeps genes[j] where keep_masks[r, j] == 1. Never adds a gene."""
    keep_masks = np.asarray(keep_masks, dtype=bool)
    counts = keep_masks.sum(1)
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    cols = np.broadcast_to(genes, keep_masks.shape)[keep_masks].astype(np.int32)
    data = np.ones(len(cols), dtype=np.float32)
    return sp.csr_matrix((data, cols, indptr), shape=(keep_masks.shape[0], N_FEATURES))


def input_fingerprint(gene_indices) -> str:
    """SHA-256 of the sorted mutated-gene indices of the processed vector."""
    genes = np.asarray(sorted(int(g) for g in gene_indices), dtype=np.int64)
    return hashlib.sha256(genes.tobytes()).hexdigest()


# --------------------------------------------------------------------------
# SHAP: baseline Shapley values, reference = empty mutation profile
# --------------------------------------------------------------------------

def _exact_shapley(ens: CanonicalEnsemble, genes: np.ndarray) -> dict:
    m = len(genes)
    codes = np.arange(2 ** m, dtype=np.int64)
    masks = ((codes[:, None] >> np.arange(m)) & 1).astype(bool)
    values = ens.predict(rows_from_masks(masks, genes))          # (2^m, 10)
    sizes = masks.sum(1)
    fact = [math.factorial(i) for i in range(m + 1)]
    weight = np.array([fact[s] * fact[m - s - 1] / fact[m] if s < m else 0.0 for s in range(m + 1)])
    phi = np.zeros((m, N_CLASSES))
    for i in range(m):
        without = ~masks[:, i]
        w = weight[sizes[without]]
        delta = values[codes[without] | (1 << i)] - values[without]
        phi[i] = (w[:, None] * delta).sum(0)
    return dict(phi=phi, se=np.zeros_like(phi), f_empty=values[0], f_full=values[-1],
                method="exact", n_permutations=None, n_evaluations=int(len(codes)))


def _prefix_rows(perm_genes: np.ndarray) -> sp.csr_matrix:
    """Rows for prefixes of length 1..m-1 of one permutation."""
    m = len(perm_genes)
    lengths = np.arange(1, m)
    indptr = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    cols = np.concatenate([perm_genes[:k] for k in lengths]).astype(np.int32) if m > 1 else np.array([], np.int32)
    return sp.csr_matrix((np.ones(len(cols), np.float32), cols, indptr), shape=(m - 1, N_FEATURES))


def _mc_shapley(ens: CanonicalEnsemble, genes: np.ndarray, seed: int) -> dict:
    """Antithetic permutation sampling. Permutations are evaluated in blocks so
    each model call has thousands of rows; the estimate does not depend on the
    block size."""
    m = len(genes)
    rng = np.random.default_rng(seed)
    ends = ens.predict(sp.csr_matrix(
        (np.ones(m, np.float32), genes.astype(np.int32), [0, 0, m]), shape=(2, N_FEATURES)))
    f_empty, f_full = ends[0], ends[1]
    nnz_per_pair = m * (m - 1)                         # two permutations of m(m-1)/2 entries
    max_pairs = int(min(SHAP_MAX_PAIRS, SHAP_NNZ_BUDGET // max(nnz_per_pair, 1)))
    if max_pairs < SHAP_MIN_PAIRS:
        raise ExplanationUnavailable(
            f"SHAP would exceed the memory budget for {m} mutated genes.")
    block = max(1, min(max_pairs, SHAP_BLOCK_ROWS // (2 * (m - 1))))
    t0 = time.monotonic()
    pair_estimates = []
    while len(pair_estimates) < max_pairs:
        n_block = min(block, max_pairs - len(pair_estimates))
        orders = [rng.permutation(m) for _ in range(n_block)]
        perms = [p for o in orders for p in (o, o[::-1])]
        mids = ens.predict(sp.vstack([_prefix_rows(genes[p]) for p in perms], format="csr"))
        mids = mids.reshape(len(perms), m - 1, N_CLASSES)
        for b in range(n_block):
            est = np.zeros((m, N_CLASSES))
            for h in (0, 1):
                perm = perms[2 * b + h]
                chain = np.vstack([f_empty, mids[2 * b + h], f_full])
                est[perm] += np.diff(chain, axis=0)
            pair_estimates.append(est / 2.0)
        if time.monotonic() - t0 > SHAP_TIME_LIMIT_S:
            break
    n_pairs = len(pair_estimates)
    if n_pairs < SHAP_MIN_PAIRS:
        raise ExplanationUnavailable(
            f"SHAP stopped at the {SHAP_TIME_LIMIT_S:.0f} s limit after {n_pairs} permutation pairs "
            f"(minimum {SHAP_MIN_PAIRS}).")
    stack = np.stack(pair_estimates)                   # (pairs, m, 10)
    phi = stack.mean(0)
    se = stack.std(0, ddof=1) / math.sqrt(n_pairs)
    half = n_pairs // 2
    return dict(phi=phi, se=se, f_empty=f_empty, f_full=f_full, method="monte_carlo",
                n_permutations=2 * n_pairs, n_evaluations=int(2 + 2 * n_pairs * (m - 1)),
                split_half=(stack[:half].mean(0), stack[half:].mean(0)))


def explain_shap(ens: CanonicalEnsemble, gene_indices, predicted_index: int,
                 seed: int | None = None) -> dict:
    """seed: Monte Carlo seed override (tests). Default: derived from the input
    fingerprint, so a repeated input gives identical values."""
    genes = np.asarray(sorted(int(g) for g in gene_indices), dtype=np.int64)
    m = len(genes)
    if m == 0:
        raise ExplanationUnavailable("No mutated genes: there is nothing to explain.")
    if m > MAX_EXPLAINED_GENES:
        raise ExplanationUnavailable(
            f"{m} mutated genes exceeds the explanation limit of {MAX_EXPLAINED_GENES}.")
    t0 = time.monotonic()
    fp = input_fingerprint(genes)
    if m <= EXACT_MAX_M:
        res = _exact_shapley(ens, genes)
    else:
        if seed is None:
            seed = SEED_BASE_SHAP + int(fp[:12], 16) % 1_000_000
        res = _mc_shapley(ens, genes, seed)
    c = int(predicted_index)
    additivity = float(np.max(np.abs(res["phi"].sum(0) - (res["f_full"] - res["f_empty"]))))
    if additivity > 1e-9:
        raise ExplanationIntegrityError(f"SHAP efficiency check failed ({additivity:.2e}).")
    k = min(10, m)
    out = dict(
        method=res["method"], genes=genes, fingerprint=fp, m=m, predicted_index=c,
        phi=res["phi"], se=res["se"], phi_c=res["phi"][:, c], se_c=res["se"][:, c],
        f_empty=res["f_empty"], f_full=res["f_full"], baseline_c=float(res["f_empty"][c]),
        fx_c=float(res["f_full"][c]), additivity_max_abs=additivity,
        n_permutations=res["n_permutations"], n_evaluations=res["n_evaluations"], seed=seed,
        seconds=time.monotonic() - t0,
    )
    if res["method"] == "monte_carlo":
        a, b = res["split_half"]
        top_a = set(np.argsort(-np.abs(a[:, c]), kind="stable")[:k])
        top_b = set(np.argsort(-np.abs(b[:, c]), kind="stable")[:k])
        out["split_half_topk_jaccard"] = len(top_a & top_b) / len(top_a | top_b)
        lo, hi = out["phi_c"] - 1.96 * out["se_c"], out["phi_c"] + 1.96 * out["se_c"]
        out["sign_uncertain"] = (lo < 0) & (hi > 0)
    else:
        out["split_half_topk_jaccard"] = None
        out["sign_uncertain"] = np.zeros(m, dtype=bool)
    return out


# --------------------------------------------------------------------------
# LIME: research protocol LIME-S2-PILOT-v6 (S2 removal-only)
# Functions below follow the research core (core SHA 4e3394ef...) line by line.
# --------------------------------------------------------------------------

def standard_masks(m, n_rows, k_max, r_max, rng, include_fixed=True):
    S = np.ones((n_rows, m), dtype=np.uint8)
    start = 0
    if include_fixed:
        assert n_rows >= m + 1
        for j in range(m):
            S[1 + j, j] = 0
        start = m + 1
    for row in range(start, n_rows):
        r = rng.uniform(0, r_max)
        k = min(k_max, max(1, math.floor(r * m + 0.5)))
        S[row, rng.choice(m, k, replace=False)] = 0
    return S


def exhaustive_masks(m, k_max):
    rows = []
    for k in range(k_max + 1):
        for comb in itertools.combinations(range(m), k):
            s = np.ones(m, dtype=np.uint8)
            s[list(comb)] = 0
            rows.append(s)
    return np.vstack(rows)


def distances(S):
    m = S.shape[1]
    return (m - S.sum(1).astype(np.float64)) / m


def kernel(d, sigma):
    return np.exp(-(d ** 2) / sigma ** 2)


def weighted_r2(f, g, w):
    fbar = np.sum(w * f) / np.sum(w)
    ss_tot = np.sum(w * (f - fbar) ** 2)
    ss_res = np.sum(w * (f - g) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def weighted_var(f, w):
    fbar = np.sum(w * f) / np.sum(w)
    return float(np.sum(w * (f - fbar) ** 2) / np.sum(w))


def topk(beta, k):
    order = sorted(range(len(beta)), key=lambda j: (-abs(beta[j]), j))
    return order[:k]


def jaccard(a, b):
    a, b = set(a), set(b)
    u = a | b
    return len(a & b) / len(u) if u else 1.0


def sign_t(x, tol):
    return 1 if x > tol else (-1 if x < -tol else 0)


def sign_agreement(Ta, Tb, beta_a, beta_b, tol):
    inter = sorted(set(Ta) & set(Tb))
    if not inter:
        return 0.0
    return sum(sign_t(beta_a[g], tol) == sign_t(beta_b[g], tol) for g in inter) / len(inter)


def ridge_surrogate(S, f, sigma, alpha):
    """LimeBase.explain_instance_with_data(feature_selection='none') with
    Ridge(alpha, fit_intercept=True), sample_weight = kernel(d).

    Weighted ridge with an unpenalised intercept, solved by its normal equations
    on the sparse matrix of REMOVED genes (R = 1 - S). With beta_S = -beta_R the
    objective is identical, so the solution equals the fit on S.
    Returns (intercept, beta, weighted in-sample R^2, local prediction g(row 0)).
    """
    S = np.asarray(S)
    m = S.shape[1]
    assert S[0].all(), "row 0 must be the unperturbed input"
    f = np.asarray(f, dtype=np.float64)
    w = kernel(distances(S), sigma)
    R = sp.csr_matrix(1 - S, dtype=np.float64)
    sw = w.sum()
    rbar = np.asarray(R.T @ w).ravel() / sw
    ybar = float(w @ f) / sw
    RtWR = (R.T @ R.multiply(w[:, None])).toarray()
    gram = RtWR - sw * np.outer(rbar, rbar)
    rhs = np.asarray(R.T @ (w * f)).ravel() - sw * rbar * ybar
    beta_r = np.linalg.solve(gram + alpha * np.eye(m), rhs)
    intercept_r = ybar - rbar @ beta_r
    beta = -beta_r                                  # coefficients on "gene kept"
    intercept = intercept_r + beta_r.sum()
    g = intercept + S @ beta
    score = weighted_r2(f, g, w)
    return float(intercept), beta, float(score), float(intercept + beta.sum())


def _burden_fit(S, f, sigma, S_eval):
    """Burden-only surrogate g_B = a + b * (number removed), same weights
    (sklearn LinearRegression with sample_weight)."""
    m = S.shape[1]
    w = kernel(distances(S), sigma)
    n = (m - S.sum(1)).astype(float)
    sw = w.sum()
    nbar, ybar = (w @ n) / sw, (w @ f) / sw
    var = w @ ((n - nbar) ** 2)
    b = (w @ ((n - nbar) * (f - ybar))) / var if var > 0 else 0.0
    a = ybar - b * nbar
    return a + b * (m - S_eval.sum(1)).astype(float)


def _lime_seed(params, offset, fingerprint):
    return params["seed_base"] + offset + int(fingerprint[:12], 16) % 1_000_000


def explain_lime(ens: CanonicalEnsemble, gene_indices, predicted_index: int,
                 params: dict, fx_vector: np.ndarray | None = None,
                 seeds: dict | None = None) -> dict:
    """seeds: optional {rep0, rep1, rep2, half, heldout} -> int. Default: derived
    from the input fingerprint. Tests pass the research seeds to reproduce the
    published coefficients through this exact code path."""
    genes = np.asarray(sorted(int(g) for g in gene_indices), dtype=np.int64)
    m = len(genes)
    if m == 0:
        raise ExplanationUnavailable("No mutated genes: removal-based LIME is not defined (v6 m = 0).")
    if m > MAX_EXPLAINED_GENES:
        raise ExplanationUnavailable(
            f"{m} mutated genes: LIME protocol v6 excludes inputs with more than "
            f"{MAX_EXPLAINED_GENES} mutated genes.")
    t0 = time.monotonic()
    c = int(predicted_index)
    fp = input_fingerprint(genes)
    k = min(params["k_cap"], m // 2)
    k_max = m // 2
    sigma, alpha = params["sigma"], params["alpha"]

    def evaluate(S):
        if time.monotonic() - t0 > LIME_TIME_LIMIT_S:
            raise ExplanationUnavailable(f"LIME stopped at the {LIME_TIME_LIMIT_S:.0f} s limit.")
        probs = ens.predict(rows_from_masks(S, genes))
        return probs

    out = dict(genes=genes, fingerprint=fp, m=m, predicted_index=c, k=k)

    if m <= 9:
        # v6 exhaustive mode: every mask with 0..floor(m/2) removals; flagged low information.
        S = exhaustive_masks(m, k_max)
        probs = evaluate(S)
        f = probs[:, c]
        b0, beta, score, local = ridge_surrogate(S, f, sigma, alpha)
        # leave-one-mask-out weighted R^2 (reported, not a decision metric in v6)
        lomo = np.full(len(S), np.nan)
        for i in range(1, len(S)):
            keep = np.ones(len(S), bool)
            keep[i] = False
            bi, betai, _, _ = ridge_surrogate(S[keep], f[keep], sigma, alpha)
            lomo[i] = bi + S[i] @ betai
        w = kernel(distances(S), sigma)
        sel = ~np.isnan(lomo)
        lomo_r2 = weighted_r2(f[sel], lomo[sel], w[sel]) if sel.sum() >= 2 else float("nan")
        out.update(
            mode="exhaustive", n_masks=int(len(S)), intercept=b0, beta=beta,
            insample_R2=score, lomo_R2=lomo_r2, local_prediction=local,
            fx_c=float(probs[0, c]), local_agreement=abs(local - float(probs[0, c])),
            weighted_var_f=weighted_var(f, w),
            topk=topk(beta, k), eligible=False,
            flags=["exhaustive mode (m <= 9): low information; v6 reports it separately "
                   "and excludes it from its stability and fidelity decisions"],
            n_evaluations=int(len(S)),
        )
    else:
        N = lime_n_rows(m)
        N_half = max(1000, N // 2)
        if seeds is None:
            seeds = {r: _lime_seed(params, off, fp) for r, off in
                     (("rep0", 0), ("rep1", params["rep_step"]), ("rep2", 2 * params["rep_step"]),
                      ("half", params["half_offset"]), ("heldout", params["heldout_offset"]))}
        rng = lambda run: np.random.default_rng(int(seeds[run]))
        runs = {
            "rep0": standard_masks(m, N, k_max, params["r_max"], rng("rep0")),
            "rep1": standard_masks(m, N, k_max, params["r_max"], rng("rep1")),
            "rep2": standard_masks(m, N, k_max, params["r_max"], rng("rep2")),
            "half": standard_masks(m, N_half, k_max, params["r_max"], rng("half")),
            "heldout": standard_masks(m, params["n_heldout"], k_max, params["r_max"],
                                      rng("heldout"), include_fixed=False),
        }
        f_runs, row0 = {}, {}
        for name, S in runs.items():
            probs = evaluate(S)
            f_runs[name] = probs[:, c]
            row0[name] = probs[0]
        fx = float(row0["rep0"][c])
        fits = {r: ridge_surrogate(runs[r], f_runs[r], sigma, alpha) for r in ("rep0", "rep1", "rep2", "half")}
        b0, beta0, score0, local0 = fits["rep0"]
        T = {r: topk(fits[r][1], k) for r in fits}
        pairs = [("rep0", "rep1"), ("rep0", "rep2"), ("rep1", "rep2")]
        jac = [jaccard(T[a], T[b]) for a, b in pairs]
        sgn = [sign_agreement(T[a], T[b], fits[a][1], fits[b][1], params["sign_tol"]) for a, b in pairs]
        H, fH = runs["heldout"], f_runs["heldout"]
        wH = kernel(distances(H), sigma)
        heldout_r2 = weighted_r2(fH, b0 + H @ beta0, wH)
        var_h = weighted_var(fH, wH)
        flat = bool(var_h < params["flat_var"])
        burden_r2 = weighted_r2(fH, _burden_fit(runs["rep0"], f_runs["rep0"], sigma, H), wH)
        burden_dom = None if flat else bool(burden_r2 >= params["burden_ratio"] * heldout_r2)
        local_agreement = abs(local0 - fx)
        retained = {r: float(np.median(runs[r].sum(1) / m)) for r in runs}
        flags = []
        if np.mean(jac) < 0.5:
            flags.append("D6: mean top-k Jaccard across 3 seeds < 0.5 (unstable ranking)")
        if flat:
            flags.append("D7: FLAT local response (weighted variance < 1e-4), not explainable")
        if (not flat) and heldout_r2 < 0.3:
            flags.append("D7: held-out weighted R^2 < 0.3 (poor fidelity)")
        if local_agreement > params["local_agreement_max"]:
            flags.append("D7: local prediction differs from f(x) by more than 0.05")
        if burden_dom is True:
            flags.append("Burden-dominated: the number of removed mutations explains the output "
                         "about as well as the gene-level surrogate; no individual-gene claims")
        out.update(
            mode="standard", N=N, N_half=N_half, n_heldout=params["n_heldout"],
            intercept=b0, beta=beta0, beta_reps={r: fits[r][1] for r in fits},
            insample_R2=score0, heldout_R2=heldout_r2, r2_gap=score0 - heldout_r2,
            local_prediction=local0, fx_c=fx, local_agreement=local_agreement,
            weighted_var_f_heldout=var_h, flat=flat, burden_R2=burden_r2, burden_dominated=burden_dom,
            D6_jaccard_pairs=jac, D6_mean_jaccard=float(np.mean(jac)),
            D6_sign_pairs=sgn, D6_mean_sign_agreement=float(np.mean(sgn)),
            D6_jaccard_full_vs_half=jaccard(T["rep0"], T["half"]),
            topk=T["rep0"], topk_in_all_3=len(set(T["rep0"]) & set(T["rep1"]) & set(T["rep2"])),
            median_retained=retained, D2_ok=all(v >= params["median_retained_min"] for v in retained.values()),
            row0_max_abs_diff=max(float(np.max(np.abs(row0[r] - row0["rep0"]))) for r in ("rep1", "rep2", "half")),
            flags=flags, eligible=not flags,
            n_evaluations=int(sum(len(S) for S in runs.values())),
            seeds={r: int(v) for r, v in seeds.items()},
        )
        if fx_vector is not None and abs(fx - float(fx_vector[c])) > 1e-9:
            raise ExplanationIntegrityError("LIME row 0 does not reproduce the prediction.")
    out["seconds"] = time.monotonic() - t0
    return out


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).correlation)
