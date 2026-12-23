"""Deterministic micro-pseudobulk sampling and OT control pairing (report §M.2.2).

For a condition with ``M1`` perturbed micro-pseudobulks:
1. If ``M1 > cap``, deterministically sample ``cap`` perturbed pseudobulks without
   replacement; if ``M1 < cap`` and ``fill_to_cap`` is enabled, sample ``cap`` with
   replacement (mirrors the report's sampling cascade for unequal cardinalities).
2. Sample ``M2`` control micro-pseudobulks uniformly at random from the condition's
   control pool (without replacement when pool size >= M2, else with replacement),
   independent of the perturbed profiles.
3. Fit a 50-dimensional PCA on the stacked perturbed + sampled control pseudobulks.
4. Solve entropy-regularized Kantorovich OT between the PCA embeddings with cost
   ``C_ij = ||y_i - x_j||_2^2`` and regularization ``eps = 0.05 * mean(C)`` via
   Sinkhorn, then extract a deterministic bijective pairing via
   ``scipy.optimize.linear_sum_assignment(-P)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from sklearn.decomposition import PCA


@dataclass(frozen=True)
class Pairing:
    treated_idx: np.ndarray  # indices into condition's treated PB array (may repeat if M1<cap & fill)
    control_idx: np.ndarray  # indices into control pool (may repeat if pool<M2)
    n_planned_control_pairs: int
    method: str


def _stable_seed_u32(*parts: object) -> int:
    import hashlib

    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "little")


def sample_indices(n_total: int, n_draw: int, seed: int, *, replace_if_small: bool = True) -> np.ndarray:
    """Deterministically sample ``n_draw`` indices in [0, n_total)."""
    rng = np.random.default_rng(seed)
    if n_total <= 0:
        raise ValueError("n_total must be positive")
    if n_draw <= n_total:
        return rng.choice(n_total, size=n_draw, replace=False).astype(np.int64)
    if not replace_if_small:
        return rng.choice(n_total, size=n_total, replace=False).astype(np.int64)
    return rng.choice(n_total, size=n_draw, replace=True).astype(np.int64)


def log_sinkhorn_pair(
    Y: np.ndarray,
    X: np.ndarray,
    *,
    n_pcs: int = 50,
    eps_frac: float = 0.05,
    max_iter: int = 200,
    tol: float = 1e-9,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """OT pairing per §M.2.2; returns (row_order, col_assignment) with row_order 0..M-1."""
    y = np.asarray(Y, dtype=np.float64)
    x = np.asarray(X, dtype=np.float64)
    m = len(y)
    if len(x) != m:
        raise ValueError(f"Y and X must have equal cardinality for OT pairing, got {len(y)} vs {len(x)}")
    if m == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if m == 1:
        return np.array([0], dtype=np.int64), np.array([0], dtype=np.int64)
    z = np.vstack([y, x])
    d = max(1, min(int(n_pcs), z.shape[0] - 1, z.shape[1]))
    emb = PCA(n_components=d, random_state=int(random_state) % (2**32)).fit_transform(z)
    ey, ex = emb[:m], emb[m:]
    cost = ((ey[:, None, :] - ex[None, :, :]) ** 2).sum(axis=-1)
    c_mean = float(cost.mean())
    if c_mean <= 1e-12:
        return np.arange(m, dtype=np.int64), np.arange(m, dtype=np.int64)
    eps = float(eps_frac) * c_mean
    log_k = -(cost - cost.min()) / eps
    log_marg = -np.log(m)
    u = np.full(m, log_marg, dtype=np.float64)
    v = np.full(m, log_marg, dtype=np.float64)
    for _ in range(max_iter):
        u_new = log_marg - logsumexp(log_k + v[None, :], axis=1)
        v_new = log_marg - logsumexp(log_k + u_new[:, None], axis=0)
        if max(np.max(np.abs(u_new - u)), np.max(np.abs(v_new - v))) < tol:
            u, v = u_new, v_new
            break
        u, v = u_new, v_new
    log_p = log_k + u[:, None] + v[None, :]
    rows, cols = linear_sum_assignment(-np.exp(log_p))
    # linear_sum_assignment returns rows in ascending order for square matrix
    return rows.astype(np.int64), cols.astype(np.int64)



def log_sinkhorn_pair_gram(
    Y: np.ndarray,
    X: np.ndarray,
    *,
    n_pcs: int = 50,
    eps_frac: float = 0.05,
    max_iter: int = 200,
    tol: float = 1e-9,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """OT pairing identical to ``log_sinkhorn_pair`` but with a Gram-matrix PCA.

    For ``m << d`` (e.g. 54 pseudobulks x 18,947 genes), the PCA embedding
    ``U*S`` is obtained from the eigendecomposition of the centered ``m x m``
    Gram matrix ``Z Z^T``. Pairwise Euclidean distances (and hence the OT cost
    matrix and assignment) equal sklearn PCA up to eigenvector signs, without
    the fragile/large full SVD. ``random_state`` is accepted for API parity.
    """
    del random_state
    y = np.asarray(Y, dtype=np.float64)
    x = np.asarray(X, dtype=np.float64)
    m = len(y)
    if len(x) != m:
        raise ValueError(f"Y and X must have equal cardinality for OT pairing, got {len(y)} vs {len(x)}")
    if m == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if m == 1:
        return np.array([0], dtype=np.int64), np.array([0], dtype=np.int64)
    z = np.vstack([y, x])
    z = z - z.mean(axis=0, keepdims=True, dtype=np.float64)
    gram = z @ z.T
    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(eigvals)[::-1]
    d = max(1, min(int(n_pcs), z.shape[0] - 1, z.shape[1]))
    lam = np.maximum(eigvals[order[:d]], 0.0)
    emb = eigvecs[:, order[:d]] * np.sqrt(lam)[None, :]
    ey, ex = emb[:m], emb[m:]
    cost = ((ey[:, None, :] - ex[None, :, :]) ** 2).sum(axis=-1)
    c_mean = float(cost.mean())
    if c_mean <= 1e-12:
        return np.arange(m, dtype=np.int64), np.arange(m, dtype=np.int64)
    eps = float(eps_frac) * c_mean
    log_k = -(cost - cost.min()) / eps
    log_marg = -np.log(m)
    u = np.full(m, log_marg, dtype=np.float64)
    v = np.full(m, log_marg, dtype=np.float64)
    for _ in range(max_iter):
        u_new = log_marg - logsumexp(log_k + v[None, :], axis=1)
        v_new = log_marg - logsumexp(log_k + u_new[:, None], axis=0)
        if max(np.max(np.abs(u_new - u)), np.max(np.abs(v_new - v))) < tol:
            u, v = u_new, v_new
            break
        u, v = u_new, v_new
    log_p = log_k + u[:, None] + v[None, :]
    rows, cols = linear_sum_assignment(-np.exp(log_p))
    return rows.astype(np.int64), cols.astype(np.int64)

def pair_condition_pbs(
    condition_pbs: np.ndarray,
    control_pool: np.ndarray,
    *,
    seed: int,
    sample_cap: int | None = 100,
    fill_to_cap: bool = True,
    n_pcs: int = 50,
    method: str = "ot",
) -> Pairing:
    """Select perturbed/control PB pairs for one condition with deterministic OT or random pairing."""
    n_treated = len(condition_pbs)
    if n_treated == 0:
        raise ValueError("condition_pbs is empty")
    n_pool = len(control_pool)
    if n_pool == 0:
        raise ValueError("control_pool is empty")

    n_pairs = n_treated if sample_cap is None else int(sample_cap)
    if sample_cap is not None and n_treated < n_pairs and not fill_to_cap:
        n_pairs = n_treated

    t_idx = sample_indices(n_treated, n_pairs, _stable_seed_u32("norman", "treated_sample", seed, n_treated, n_pairs))
    c_idx_raw = sample_indices(n_pool, n_pairs, _stable_seed_u32("norman", "control_sample", seed, n_pool, n_pairs))

    y = np.asarray(condition_pbs[t_idx], dtype=np.float32)
    x = np.asarray(control_pool[c_idx_raw], dtype=np.float32)
    if method == "ot" and n_pairs > 1:
        row_order, c_assign = log_sinkhorn_pair(
            y,
            x,
            n_pcs=n_pcs,
            eps_frac=0.05,
            max_iter=200,
            random_state=_stable_seed_u32("norman", "ot_pca", seed, n_treated, n_pairs),
        )
        t_sorted = t_idx[row_order]
        c_sorted = c_idx_raw[c_assign]
    elif method in ("random", "ot"):
        t_sorted = t_idx
        c_sorted = c_idx_raw
    else:
        raise ValueError(f"Unknown pairing method: {method!r}")

    return Pairing(
        treated_idx=np.asarray(t_sorted, dtype=np.int64),
        control_idx=np.asarray(c_sorted, dtype=np.int64),
        n_planned_control_pairs=n_pairs,
        method=method,
    )
