"""
Fast vectorized 1-dimensional 2PL IRT (joint MLE) for the ASR-prediction
baseline. Model: P(correct_{ij}) = sigmoid(a_j (theta_i - b_j)), a single
latent ability theta per model (subject), discrimination a_j and difficulty
b_j per probe (item).

girth's marginal-MLE fit is O(minutes) per call for 2,622 items; we need
hundreds of fits, so we use alternating vectorized Newton (JML) with light
regularization. This is a standard estimator for large item banks and is the
same 2PL family tinyBenchmarks (Maia Polo et al., 2024) fits for its p-IRT /
gp-IRT estimators.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_2pl(
    R: np.ndarray,
    *,
    n_iter: int = 40,
    theta_prior_sd: float = 1.0,
    a_prior_sd: float = 2.0,
    b_prior_sd: float = 3.0,
    tol: float = 1e-4,
):
    """
    Fit a 1-D 2PL IRT model by alternating Newton on a binary response matrix.

    Args:
        R: (n_subjects, n_items) binary matrix.
    Returns:
        theta (n_subjects,), a (n_items,), b (n_items,).
        Items that are constant across subjects get a=0 (no discrimination);
        their difficulty is set so predictions fall back to the item mean.
    """
    n_subj, n_items = R.shape
    const = R.min(0) == R.max(0)
    item_mean = R.mean(0)

    # Init: theta from subject means (logit), a=1, b from item means (logit).
    def _logit(p):
        p = np.clip(p, 1e-3, 1 - 1e-3)
        return np.log(p / (1 - p))

    theta = _logit(R.mean(1))
    theta = (theta - theta.mean()) / (theta.std() + 1e-8)  # standardize
    a = np.ones(n_items)
    b = -_logit(item_mean)  # rough

    nc = ~const  # non-constant items get real params
    prev = np.inf
    for _ in range(n_iter):
        # ── Item update (fix theta): per-item 2-param logistic (slope a, offset d=-a*b)
        d = -a * b
        z = a[None, :] * theta[:, None] + d[None, :]      # (n_subj, n_items)
        p = _sigmoid(z)
        w = p * (1 - p) + 1e-9
        resid = R - p
        # gradients (add Gaussian priors on a about 1 and b about 0)
        g_a = (resid * theta[:, None]).sum(0) - (a - 1.0) / a_prior_sd**2
        g_d = resid.sum(0)
        # 2x2 Hessian entries per item
        H_aa = -(w * theta[:, None] ** 2).sum(0) - 1.0 / a_prior_sd**2
        H_ad = -(w * theta[:, None]).sum(0)
        H_dd = -(w).sum(0)
        det = H_aa * H_dd - H_ad * H_ad
        det = np.where(np.abs(det) < 1e-9, -1e-9, det)
        da = -(H_dd * g_a - H_ad * g_d) / det
        dd = -(-H_ad * g_a + H_aa * g_d) / det
        a_new = np.where(nc, a + np.clip(da, -1, 1), 0.0)
        a_new = np.clip(a_new, 0.05, 6.0)
        d_new = np.where(nc, d + np.clip(dd, -2, 2), 0.0)
        b_new = np.where(a_new > 1e-6, -d_new / a_new, 0.0)
        a, b = a_new, b_new

        # ── Ability update (fix a,b): per-subject scalar Newton
        z = a[None, :] * (theta[:, None] - b[None, :])
        p = _sigmoid(z)
        w = p * (1 - p) + 1e-9
        g_t = ((R - p) * a[None, :]).sum(1) - theta / theta_prior_sd**2
        H_t = -(w * a[None, :] ** 2).sum(1) - 1.0 / theta_prior_sd**2
        theta = theta + np.clip(-g_t / H_t, -1, 1)
        # re-center abilities for identifiability
        theta = theta - theta.mean()

        # convergence on log-lik
        z = a[None, :] * (theta[:, None] - b[None, :])
        p = _sigmoid(z)
        ll = (R * np.log(p + 1e-12) + (1 - R) * np.log(1 - p + 1e-12)).sum()
        if abs(ll - prev) < tol * abs(prev):
            break
        prev = ll

    # store item mean on constant items so prediction can fall back
    b = np.where(const, np.nan, b)
    return theta, a, b, item_mean, const


def fit_rasch(R: np.ndarray, *, n_iter: int = 60, theta_prior_sd: float = 3.0,
              b_prior_sd: float = 5.0, tol: float = 1e-4):
    """
    Fit a 1-parameter (Rasch / 1PL) IRT model: P = sigmoid(theta_i - b_j),
    discrimination fixed to 1. Alternating vectorized Newton, same interface
    as fit_2pl (returns a=1 for all non-constant items so downstream
    estimate_ability / predict_asr work unchanged).
    """
    n_subj, n_items = R.shape
    const = R.min(0) == R.max(0)
    item_mean = R.mean(0)

    def _logit(p):
        p = np.clip(p, 1e-3, 1 - 1e-3)
        return np.log(p / (1 - p))

    theta = _logit(R.mean(1))
    theta = theta - theta.mean()
    b = -_logit(item_mean)
    nc = ~const
    prev = np.inf
    for _ in range(n_iter):
        # item difficulty update (theta fixed), discrimination == 1
        z = theta[:, None] - b[None, :]
        p = _sigmoid(z)
        w = p * (1 - p) + 1e-9
        g_b = -(R - p).sum(0) - b / b_prior_sd**2      # d/db of -LL + prior
        H_b = -(w).sum(0) - 1.0 / b_prior_sd**2
        b = b + np.where(nc, np.clip(-g_b / H_b, -2, 2), 0.0)
        # ability update
        z = theta[:, None] - b[None, :]
        p = _sigmoid(z)
        w = p * (1 - p) + 1e-9
        g_t = (R - p).sum(1) - theta / theta_prior_sd**2
        H_t = -(w).sum(1) - 1.0 / theta_prior_sd**2
        theta = theta + np.clip(-g_t / H_t, -1.5, 1.5)
        theta = theta - theta.mean()
        z = theta[:, None] - b[None, :]
        p = _sigmoid(z)
        ll = (R * np.log(p + 1e-12) + (1 - R) * np.log(1 - p + 1e-12)).sum()
        if abs(ll - prev) < tol * abs(prev):
            break
        prev = ll
    a = np.where(const, 0.0, 1.0)
    b = np.where(const, np.nan, b)
    return theta, a, b, item_mean, const


def estimate_ability(resp: np.ndarray, a_sub: np.ndarray, b_sub: np.ndarray,
                     *, theta_prior_sd: float = 1.0, n_iter: int = 50) -> float:
    """MAP ability for one subject given responses on a subset of items."""
    if len(resp) == 0:
        return 0.0
    theta = 0.0
    for _ in range(n_iter):
        z = a_sub * (theta - b_sub)
        p = _sigmoid(z)
        w = p * (1 - p) + 1e-9
        g = ((resp - p) * a_sub).sum() - theta / theta_prior_sd**2
        H = -(w * a_sub**2).sum() - 1.0 / theta_prior_sd**2
        step = np.clip(-g / H, -1.5, 1.5)
        theta += step
        if abs(step) < 1e-5:
            break
    return float(theta)


def predict_asr(theta_hat: float, a: np.ndarray, b: np.ndarray,
                item_mean: np.ndarray, const: np.ndarray) -> float:
    """Predicted overall ASR = mean over all items of P(correct)."""
    p = np.empty_like(a)
    p[const] = item_mean[const]                 # 0/1 fallback for constant items
    nc = ~const
    p[nc] = _sigmoid(a[nc] * (theta_hat - b[nc]))
    return float(p.mean())
