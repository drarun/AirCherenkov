"""
Forward-folding Poisson-likelihood (Cash, profile W-stat, & Barlow-Beeston-lite)
spectral reconstruction and leak-free MC closure testing.

Given the IRFs produced by `irf.py` (effective area on fine true-energy bins and
rectangular energy migration matrix M[E_true, E_reco]), this module fits
parameterised spectral models (pure Power Law by default, or Log-Parabola with
Wilks likelihood-ratio curvature testing at the exact decorrelation energy) to
observed ON/OFF event counts.

Usage
-----
    python -m analysis.spectral_fit --irfs data/irfs.npz --test-data data/crab_test \\
           --model data/spatiotemporal_gnn.pt --obs-time 3600
"""

import argparse
import os
from typing import Any, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from analysis.irf import (
    N_ENERGY_BINS,
    N_TRUE_ENERGY_BINS,
    _gamma_classification_cut,
    build_effective_area,
    build_effective_area_from_manifest,
    build_energy_migration_matrix,
    compute_energy_threshold,
    load_irfs,
    run_gnn_inference,
)


# ---------------------------------------------------------------------------
# Physical constants and reference spectra
# ---------------------------------------------------------------------------

# VERITAS-measured Crab Nebula power-law parameters (Meagher+ 2015)
CRAB_F0_VERITAS = 3.23e-7   # m^{-2} s^{-1} TeV^{-1}
CRAB_INDEX_VERITAS = 2.49

# MAGIC Crab reference (Aleksic+ 2015)
CRAB_F0_MAGIC = 3.23e-7
CRAB_INDEX_MAGIC = 2.47

# Cosmic-ray proton / nucleonic differential intensity at 1 TeV (PDG / Bernloehr+ 2013)
CR_PROTON_I0_TEV = 0.096    # m^{-2} s^{-1} sr^{-1} TeV^{-1}
CR_PROTON_INDEX = 2.70

_GL5_NODES, _GL5_WEIGHTS = np.polynomial.legendre.leggauss(5)


# ---------------------------------------------------------------------------
# Spectral models & bin integration
# ---------------------------------------------------------------------------

def power_law_flux(energy_tev, f0, alpha, e_ref_tev=1.0):
    """Differential flux dN/dE in units of [m^{-2} s^{-1} TeV^{-1}].

        dN/dE = f0 * (E / E_ref)^{-alpha}
    """
    e = np.asarray(energy_tev, dtype=np.float64)
    return f0 * np.power(np.clip(e, 1e-15, None) / float(e_ref_tev), -alpha)


def log_parabola_flux(energy_tev, f0, alpha, beta, e_ref_tev=1.0):
    """Log-parabola differential flux [m^{-2} s^{-1} TeV^{-1}].

        dN/dE = f0 * (E / E_ref)^{-alpha - beta * ln(E / E_ref)}
    """
    e = np.asarray(energy_tev, dtype=np.float64)
    x = np.log(np.clip(e, 1e-15, None) / float(e_ref_tev))
    return f0 * np.exp((-alpha - beta * x) * x)


def integrate_flux_bins(
    bin_edges_tev: np.ndarray,
    f0: float,
    alpha: float,
    *,
    beta: float = 0.0,
    e_ref_tev: float = 1.0,
) -> np.ndarray:
    """Integrate dN/dE over each [E_lo, E_hi] bin in [m^{-2} s^{-1}].

    Uses exact analytical integration for pure power laws (beta == 0) and
    5-point Gauss-Legendre quadrature in ln(E) when beta != 0, avoiding
    Lafferty & Wyatt (1995) bin-centre quadrature bias.
    """
    edges = np.asarray(bin_edges_tev, dtype=np.float64)
    e_lo = edges[:-1]
    e_hi = edges[1:]
    e_ref = float(e_ref_tev)

    if abs(float(beta)) < 1e-12:
        one_minus_a = 1.0 - float(alpha)
        if abs(one_minus_a) < 1e-7:
            return f0 * (e_ref ** float(alpha)) * np.log(e_hi / e_lo)
        scale = f0 * (e_ref ** float(alpha)) / one_minus_a
        return scale * (np.power(e_hi, one_minus_a) - np.power(e_lo, one_minus_a))

    ln_lo = np.log(e_lo)
    ln_hi = np.log(e_hi)
    half_w = 0.5 * (ln_hi - ln_lo)
    mid = 0.5 * (ln_hi + ln_lo)
    u_pts = mid[:, None] + half_w[:, None] * _GL5_NODES[None, :]
    e_pts = np.exp(u_pts)
    integrand = log_parabola_flux(e_pts, f0, alpha, beta, e_ref_tev=e_ref) * e_pts
    return half_w * (integrand @ _GL5_WEIGHTS)


# ---------------------------------------------------------------------------
# Forward-folding prediction & exact MC IRF variance
# ---------------------------------------------------------------------------

def predict_counts_and_variance(
    f0: float,
    alpha: float,
    aeff: dict,
    migration: dict,
    obs_time_s: float,
    *,
    beta: float = 0.0,
    e_ref_tev: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict reconstructed gamma counts and finite-MC IRF template variance per E_reco bin.

    Because A_eff[i] * M[i, j] = k[i, j] / exposure[i] (the selected count in true bin i
    cancels identically), n_pred[j] = sum_i w_i * k[i, j] with deterministic weights
    w_i = T_obs * int_flux[i] / exposure[i], yielding exact closed-form MC variance:
        var_irf[j] = sum_i w_i^2 * k[i, j] * (1 - k[i, j] / n_sim[i]).
    """
    t_edges_tev = np.asarray(aeff["bin_edges"], dtype=np.float64) / 1000.0
    int_flux = integrate_flux_bins(
        t_edges_tev, float(f0), float(alpha), beta=float(beta), e_ref_tev=float(e_ref_tev)
    )
    aeff_vals = np.asarray(aeff["aeff"], dtype=np.float64)
    M = np.asarray(migration["matrix"], dtype=np.float64)
    t_obs = float(obs_time_s)

    n_true = t_obs * int_flux * aeff_vals
    n_pred = M.T @ n_true

    if "raw_counts" in migration and ("exposure" in aeff or ("n_simulated" in aeff and "thrown_area_m2" in aeff)):
        raw = np.asarray(migration["raw_counts"], dtype=np.float64)
        if "exposure" in aeff:
            exposure = np.asarray(aeff["exposure"], dtype=np.float64)
        else:
            area = max(float(aeff.get("thrown_area_m2", 1.0)), 1e-30)
            exposure = np.asarray(aeff["n_simulated"], dtype=np.float64) / area
        w_i = np.where(exposure > 0.0, (t_obs * int_flux) / np.maximum(exposure, 1e-30), 0.0)
        if "n_simulated" in aeff:
            n_sim = np.asarray(aeff["n_simulated"], dtype=np.float64)
            binom = np.where(
                raw <= n_sim[:, None],
                np.clip(1.0 - raw / np.maximum(n_sim[:, None], 1.0), 0.0, 1.0),
                1.0,
            )
        else:
            binom = np.ones_like(raw)
        var_irf = (raw * binom).T @ (w_i ** 2)
    elif "aeff_err" in aeff:
        aeff_err = np.asarray(aeff["aeff_err"], dtype=np.float64)
        var_true = (t_obs * int_flux * aeff_err) ** 2
        var_irf = (M.T ** 2) @ var_true
    else:
        var_irf = np.zeros_like(n_pred)

    return n_pred, var_irf


def predict_counts(
    f0,
    alpha,
    aeff,
    migration,
    obs_time_s,
    *,
    beta: float = 0.0,
    e_ref_tev: float = 1.0,
):
    """Predict reconstructed gamma counts in each E_reco bin by forward-folding."""
    n_pred, _ = predict_counts_and_variance(
        f0, alpha, aeff, migration, obs_time_s, beta=beta, e_ref_tev=e_ref_tev
    )
    return n_pred


# ---------------------------------------------------------------------------
# Likelihoods (Cash Poisson, Profile W-stat, & Barlow-Beeston-lite)
# ---------------------------------------------------------------------------

def _xlogy(n: np.ndarray, mu: np.ndarray) -> np.ndarray:
    safe_mu = np.clip(mu, 1e-300, None)
    return np.where(n > 0.0, n * np.log(safe_mu), 0.0)


def wstat_per_bin(
    mu_s: np.ndarray,
    n_on: np.ndarray,
    n_off: np.ndarray,
    alpha_exp: float = 0.2,
) -> np.ndarray:
    """Profile Poisson negative log-likelihood (W-stat / 2) per energy bin.

    Profiles out the nuisance background b_j >= 0 for ON counts n_on and OFF
    counts n_off with exposure ratio alpha_exp = t_on * Omega_on / (t_off * Omega_off).
    """
    a = float(alpha_exp)
    if a <= 0.0:
        raise ValueError("alpha_exp must be positive")
    mu = np.clip(np.asarray(mu_s, dtype=np.float64), 0.0, None)
    non = np.clip(np.asarray(n_on, dtype=np.float64), 0.0, None)
    noff = np.clip(np.asarray(n_off, dtype=np.float64), 0.0, None)

    c = a * (non + noff) - (1.0 + a) * mu
    disc = np.sqrt(np.maximum(0.0, c * c + 4.0 * a * (1.0 + a) * noff * mu))
    b_hat = np.maximum(0.0, (c + disc) / (2.0 * a * (1.0 + a)))

    mu_on = np.clip(mu + a * b_hat, 1e-300, None)
    nll = (mu + (1.0 + a) * b_hat) - _xlogy(non, mu_on) - _xlogy(noff, b_hat)
    return nll


def _barlow_beeston_nll(
    mu_pred: np.ndarray,
    tot_mc_var: np.ndarray,
    n_obs: np.ndarray,
    *,
    background: Optional[np.ndarray] = None,
    n_off: Optional[np.ndarray] = None,
    alpha_exp: float = 0.2,
) -> float:
    """Profile over per-bin MC template nuisance mu_j >= 0 when tot_mc_var > 0 (Barlow & Beeston 1993)."""
    mp = np.clip(np.asarray(mu_pred, dtype=np.float64), 0.0, None)
    non = np.clip(np.asarray(n_obs, dtype=np.float64), 0.0, None)
    v_raw = np.asarray(tot_mc_var, dtype=np.float64)
    has_v = v_raw > 1e-18

    if not np.any(has_v):
        if n_off is not None:
            return float(np.sum(wstat_per_bin(mp, non, np.asarray(n_off, dtype=np.float64), alpha_exp)))
        tot_mu = mp + np.asarray(background, dtype=np.float64) if background is not None else mp
        m_safe = np.clip(tot_mu, 1e-12, None)
        return float(np.sum(m_safe - _xlogy(non, m_safe)))

    v = np.maximum(v_raw, 1e-30)

    if n_off is None:
        bg = np.zeros_like(mp) if background is None else np.clip(np.asarray(background, dtype=np.float64), 0.0, None)
        if np.all(bg == 0.0):
            # Exact closed-form quadratic solution for mu >= 0:
            # 1 - n_on / mu + (mu - mp) / v = 0 => mu^2 + (v - mp)*mu - v*n_on = 0
            b_q = v - mp
            mu_opt = 0.5 * (-b_q + np.sqrt(b_q * b_q + 4.0 * v * non))
            mu = np.where(has_v, np.clip(mu_opt, 1e-12, None), np.clip(mp, 1e-12, None))
            nll = (mu - _xlogy(non, mu)) + np.where(has_v, 0.5 * ((mu - mp) ** 2) / v, 0.0)
            return float(np.sum(nll))

        mu = np.clip(mp.copy(), 1e-9, None)
        for _ in range(12):
            tot_m = np.clip(mu + bg, 1e-15, None)
            grad = (1.0 - non / tot_m) + (mu - mp) / v
            hess = non / (tot_m * tot_m) + 1.0 / v
            mu_cand = np.where(non > 0.0, np.maximum(0.25 * mu, mu - grad / np.maximum(hess, 1e-12)), np.maximum(1e-12, mu - grad / np.maximum(hess, 1e-12)))
            mu = np.where(has_v, np.clip(mu_cand, 1e-12, None), mp)
        tot_m = np.clip(mu + bg, 1e-12, None)
        nll = (tot_m - _xlogy(non, tot_m)) + np.where(has_v, 0.5 * ((mu - mp) ** 2) / v, 0.0)
        return float(np.sum(nll))

    a = float(alpha_exp)
    noff = np.clip(np.asarray(n_off, dtype=np.float64), 0.0, None)
    mu = np.clip(mp.copy(), 1e-9, None)
    for _ in range(12):
        c = a * (non + noff) - (1.0 + a) * mu
        disc = np.sqrt(np.maximum(1e-30, c * c + 4.0 * a * (1.0 + a) * noff * mu))
        b_hat = np.maximum(0.0, (c + disc) / (2.0 * a * (1.0 + a)))
        mu_on = np.clip(mu + a * b_hat, 1e-15, None)
        # Envelope theorem: d/dmu [min_b L(mu, b)] = 1 - n_on / (mu + a * b_hat)
        grad = (1.0 - non / mu_on) + (mu - mp) / v
        db_dmu = np.where(
            b_hat > 0.0,
            (-(1.0 + a) + (-(1.0 + a) * c + 2.0 * a * (1.0 + a) * noff) / disc) / (2.0 * a * (1.0 + a)),
            0.0,
        )
        hess = (non / (mu_on * mu_on)) * np.clip(1.0 + a * db_dmu, 0.0, None) + 1.0 / v
        mu_step = mu - grad / np.maximum(hess, 1e-12)
        mu_cand = np.where(non > 0.0, np.maximum(0.25 * mu, mu_step), np.maximum(1e-12, mu_step))
        mu = np.where(has_v, np.clip(mu_cand, 1e-12, None), mp)

    base = wstat_per_bin(mu, non, noff, a)
    pen = np.where(has_v, 0.5 * ((mu - mp) ** 2) / v, 0.0)
    return float(np.sum(base + pen))


def neg_log_likelihood(
    params,
    n_obs,
    aeff,
    migration,
    obs_time_s,
    background=None,
    *,
    n_off=None,
    alpha_exp: float = 0.2,
    fit_mask=None,
    model: str = "power_law",
    e_ref_tev: float = 1.0,
    include_irf_variance: bool = False,
    extra_mc_var=None,
):
    """Negative Poisson log-likelihood (Cash, W-stat, or Barlow-Beeston-lite)."""
    if model == "log_parabola":
        if len(params) != 3:
            raise ValueError("log_parabola requires 3 parameters (f0, alpha, beta)")
        f0, alpha, beta = float(params[0]), float(params[1]), float(params[2])
    else:
        f0, alpha = float(params[0]), float(params[1])
        beta = 0.0

    if not np.isfinite(f0) or not np.isfinite(alpha) or not np.isfinite(beta):
        return 1e20
    if f0 <= 0 or alpha <= 0 or abs(beta) > 5.0:
        return 1e20

    n_pred, var_irf = predict_counts_and_variance(
        f0, alpha, aeff, migration, obs_time_s, beta=beta, e_ref_tev=e_ref_tev
    )
    n_obs_arr = np.asarray(n_obs, dtype=np.float64)
    mask = np.ones_like(n_obs_arr, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    if not np.any(mask):
        return 1e20

    tot_var = np.zeros_like(n_pred)
    if include_irf_variance:
        tot_var = tot_var + var_irf
    if extra_mc_var is not None:
        tot_var = tot_var + np.asarray(extra_mc_var, dtype=np.float64)

    bg_masked = np.asarray(background, dtype=np.float64)[mask] if background is not None else None
    noff_masked = np.asarray(n_off, dtype=np.float64)[mask] if n_off is not None else None

    if np.any(tot_var[mask] > 0.0):
        return _barlow_beeston_nll(
            n_pred[mask],
            tot_var[mask],
            n_obs_arr[mask],
            background=bg_masked,
            n_off=noff_masked,
            alpha_exp=alpha_exp,
        )

    if noff_masked is not None:
        return float(np.sum(wstat_per_bin(n_pred[mask], n_obs_arr[mask], noff_masked, alpha_exp)))

    mu = n_pred[mask] + bg_masked if bg_masked is not None else n_pred[mask]
    mu = np.clip(mu, 1e-10, None)
    return float(np.sum(mu - _xlogy(n_obs_arr[mask], mu)))


# ---------------------------------------------------------------------------
# Fitter, Decorrelation Pivot, Curvature TS, & Upper-Limit SED
# ---------------------------------------------------------------------------

def _reco_bin_centres_gev(aeff: dict, migration: dict, n_obs_len: int) -> np.ndarray:
    for key in ("reco_bin_centres", "bin_centres"):
        if key in migration and len(migration[key]) == n_obs_len:
            return np.asarray(migration[key], dtype=np.float64)
    if "reco_bin_edges" in migration and len(migration["reco_bin_edges"]) == n_obs_len + 1:
        re = np.asarray(migration["reco_bin_edges"], dtype=np.float64)
        return np.sqrt(re[:-1] * re[1:])
    if "bin_edges" in migration and len(migration["bin_edges"]) == n_obs_len + 1:
        re = np.asarray(migration["bin_edges"], dtype=np.float64)
        return np.sqrt(re[:-1] * re[1:])
    centres = np.asarray(aeff["bin_centres"], dtype=np.float64)
    if len(centres) == n_obs_len:
        return centres
    edges = np.logspace(
        np.log10(float(aeff["bin_edges"][0])),
        np.log10(float(aeff["bin_edges"][-1])),
        n_obs_len + 1,
    )
    return np.sqrt(edges[:-1] * edges[1:])


def _reco_bin_edges_gev(aeff: dict, migration: dict, n_obs_len: int) -> np.ndarray:
    for key in ("reco_bin_edges", "bin_edges"):
        if key in migration and len(migration[key]) == n_obs_len + 1:
            return np.asarray(migration[key], dtype=np.float64)
    edges = np.asarray(aeff["bin_edges"], dtype=np.float64)
    if len(edges) == n_obs_len + 1:
        return edges
    return np.logspace(np.log10(float(edges[0])), np.log10(float(edges[-1])), n_obs_len + 1)


def _build_fit_mask(
    aeff: dict,
    migration: dict,
    n_obs_len: int,
    e_min_fit_gev: Optional[float],
    e_max_fit_gev: Optional[float],
    *,
    min_mc_counts: int = 0,
) -> np.ndarray:
    centres = _reco_bin_centres_gev(aeff, migration, n_obs_len)
    mask = np.ones(len(centres), dtype=bool)
    if e_min_fit_gev is not None:
        mask &= centres >= float(e_min_fit_gev)
    if e_max_fit_gev is not None:
        mask &= centres <= float(e_max_fit_gev)
    if min_mc_counts > 0 and "raw_counts" in migration:
        mc_per_reco = np.sum(np.asarray(migration["raw_counts"], dtype=np.float64), axis=0)
        if len(mc_per_reco) == len(mask):
            cand = mask & (mc_per_reco >= float(min_mc_counts))
            if int(np.sum(cand)) >= 3:
                mask = cand
    return mask


def fit_spectrum(
    n_obs,
    aeff,
    migration,
    obs_time_s,
    background=None,
    f0_init=3.0e-7,
    alpha_init=2.5,
    *,
    n_off=None,
    alpha_exp: float = 0.2,
    model: str = "power_law",
    beta_init: float = 0.0,
    e_ref_tev: float = 1.0,
    e_min_fit_gev: Optional[float] = None,
    e_max_fit_gev: Optional[float] = None,
    include_irf_variance: bool = True,
    extra_mc_var=None,
    min_mc_counts: int = 3,
):
    """Fit (f0, alpha[, beta]) by minimising Cash NLL, profile W-stat, or Barlow-Beeston-lite."""
    if model not in ("power_law", "log_parabola"):
        raise ValueError(f"Unsupported spectral model: {model!r}")

    n_obs_arr = np.asarray(n_obs, dtype=np.float64)
    fit_mask = _build_fit_mask(
        aeff, migration, len(n_obs_arr), e_min_fit_gev, e_max_fit_gev, min_mc_counts=min_mc_counts
    )
    if not np.any(fit_mask):
        raise ValueError("Energy fit range excludes all bins")

    u_init = float(np.clip(np.log10(max(float(f0_init), 1e-15)), -14.9, -0.1))
    a_init = float(np.clip(float(alpha_init), 0.35, 5.95))
    b_init = float(np.clip(float(beta_init), -1.95, 1.95))

    def _unpack(vec):
        f0_v = 10.0 ** float(vec[0])
        if model == "log_parabola":
            return [f0_v, float(vec[1]), float(vec[2])]
        return [f0_v, float(vec[1])]

    def _obj(vec):
        return neg_log_likelihood(
            _unpack(vec),
            n_obs_arr,
            aeff,
            migration,
            obs_time_s,
            background=background,
            n_off=n_off,
            alpha_exp=alpha_exp,
            fit_mask=fit_mask,
            model=model,
            e_ref_tev=e_ref_tev,
            include_irf_variance=include_irf_variance,
            extra_mc_var=extra_mc_var,
        )

    if model == "log_parabola":
        x0 = np.array([u_init, a_init, b_init], dtype=np.float64)
        bounds = [(-15.0, 0.0), (0.3, 6.0), (-2.0, 2.0)]
    else:
        x0 = np.array([u_init, a_init], dtype=np.float64)
        bounds = [(-15.0, 0.0), (0.3, 6.0)]

    result = minimize(
        _obj,
        x0=x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 2000},
    )
    if not result.success:
        result = minimize(
            _obj,
            x0=np.clip(result.x, [b[0] + 1e-4 for b in bounds], [b[1] - 1e-4 for b in bounds]),
            method="Powell",
            bounds=bounds,
            options={"xtol": 1e-8, "ftol": 1e-10, "maxiter": 8000},
        )

    x_best = np.asarray(result.x, dtype=np.float64)
    f0_fit = float(10.0 ** x_best[0])
    alpha_fit = float(x_best[1])
    beta_fit = float(x_best[2]) if model == "log_parabola" else 0.0

    # Interior-safe central finite-difference Hessian in O(1) (log10(f0), alpha[, beta]) space
    ndim = len(x_best)
    h = np.empty(ndim, dtype=np.float64)
    for k in range(ndim):
        dist = min(x_best[k] - bounds[k][0], bounds[k][1] - x_best[k])
        h[k] = max(min(2e-3, 0.25 * dist), 1e-5)

    hessian = np.zeros((ndim, ndim), dtype=np.float64)
    for i in range(ndim):
        for j in range(i, ndim):
            x_pp = x_best.copy(); x_pp[i] += h[i]; x_pp[j] += h[j]
            x_pm = x_best.copy(); x_pm[i] += h[i]; x_pm[j] -= h[j]
            x_mp = x_best.copy(); x_mp[i] -= h[i]; x_mp[j] += h[j]
            x_mm = x_best.copy(); x_mm[i] -= h[i]; x_mm[j] -= h[j]
            val = (_obj(x_pp) - _obj(x_pm) - _obj(x_mp) + _obj(x_mm)) / (4.0 * h[i] * h[j])
            hessian[i, j] = val
            hessian[j, i] = val

    try:
        covariance = np.linalg.inv(hessian)
        errs_u = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    except np.linalg.LinAlgError:
        covariance = np.full((ndim, ndim), np.nan)
        errs_u = np.full(ndim, np.nan)

    f0_err = float(f0_fit * np.log(10.0) * errs_u[0]) if np.isfinite(errs_u[0]) else np.nan
    alpha_err = float(errs_u[1])
    beta_err = float(errs_u[2]) if model == "log_parabola" else 0.0

    # Exact decorrelation energy:
    # ln f(E) = ln(10)*u - alpha*ln(E/E_ref) => Cov(ln f(E), alpha) = 0 at E_dec = E_ref * exp(+ln(10)*Cov(u, alpha)/Var(alpha))
    e_dec_tev = float(e_ref_tev)
    if np.all(np.isfinite(covariance[:2, :2])) and covariance[1, 1] > 0:
        shift = np.clip((covariance[0, 1] * np.log(10.0)) / covariance[1, 1], -8.0, 8.0)
        e_dec_tev = float(e_ref_tev * np.exp(+shift))

    n_pred, var_irf = predict_counts_and_variance(
        f0_fit, alpha_fit, aeff, migration, obs_time_s, beta=beta_fit, e_ref_tev=e_ref_tev
    )
    if n_off is not None:
        a = float(alpha_exp)
        n_off_arr = np.asarray(n_off, dtype=np.float64)
        c = a * (n_obs_arr + n_off_arr) - (1.0 + a) * n_pred
        disc = np.sqrt(np.maximum(0.0, c * c + 4.0 * a * (1.0 + a) * n_off_arr * n_pred))
        b_hat = np.maximum(0.0, (c + disc) / (2.0 * a * (1.0 + a)))
        n_pred_tot = n_pred + a * b_hat
    elif background is not None:
        n_pred_tot = n_pred + np.asarray(background, dtype=np.float64)
    else:
        n_pred_tot = n_pred

    return {
        "f0": f0_fit,
        "alpha": alpha_fit,
        "beta": beta_fit,
        "f0_err": f0_err,
        "alpha_err": alpha_err,
        "beta_err": beta_err,
        "nll": float(result.fun),
        "success": bool(result.success),
        "n_obs": n_obs_arr,
        "n_pred": n_pred_tot,
        "n_pred_signal": n_pred,
        "var_irf_signal": var_irf,
        "model": model,
        "e_ref_tev": float(e_ref_tev),
        "e_dec_tev": e_dec_tev,
        "fit_mask": fit_mask,
        "n_off": np.asarray(n_off, dtype=np.float64) if n_off is not None else None,
        "alpha_exp": float(alpha_exp),
        "covariance": covariance,
    }


def compute_curvature_ts(
    n_obs,
    aeff,
    migration,
    obs_time_s,
    background=None,
    *,
    n_off=None,
    alpha_exp: float = 0.2,
    e_ref_tev: float = 1.0,
    e_min_fit_gev: Optional[float] = None,
    e_max_fit_gev: Optional[float] = None,
    include_irf_variance: bool = True,
    extra_mc_var=None,
    min_mc_counts: int = 3,
) -> Dict[str, Any]:
    """Compare Power Law (2 DOF) vs Log-Parabola (3 DOF) pivoted at the true decorrelation energy."""
    pl_fit = fit_spectrum(
        n_obs,
        aeff,
        migration,
        obs_time_s,
        background=background,
        n_off=n_off,
        alpha_exp=alpha_exp,
        model="power_law",
        e_ref_tev=e_ref_tev,
        e_min_fit_gev=e_min_fit_gev,
        e_max_fit_gev=e_max_fit_gev,
        include_irf_variance=include_irf_variance,
        extra_mc_var=extra_mc_var,
        min_mc_counts=min_mc_counts,
    )
    e_dec = pl_fit["e_dec_tev"] if np.isfinite(pl_fit["e_dec_tev"]) and pl_fit["e_dec_tev"] > 0 else e_ref_tev
    f0_dec_init = float(power_law_flux(e_dec, pl_fit["f0"], pl_fit["alpha"], e_ref_tev=e_ref_tev))
    lp_fit = fit_spectrum(
        n_obs,
        aeff,
        migration,
        obs_time_s,
        background=background,
        f0_init=f0_dec_init,
        alpha_init=pl_fit["alpha"],
        n_off=n_off,
        alpha_exp=alpha_exp,
        model="log_parabola",
        beta_init=0.0,
        e_ref_tev=e_dec,
        e_min_fit_gev=e_min_fit_gev,
        e_max_fit_gev=e_max_fit_gev,
        include_irf_variance=include_irf_variance,
        extra_mc_var=extra_mc_var,
        min_mc_counts=min_mc_counts,
    )
    delta_ts = max(0.0, 2.0 * (pl_fit["nll"] - lp_fit["nll"]))
    return {
        "pl_fit": pl_fit,
        "lp_fit": lp_fit,
        "delta_ts": float(delta_ts),
        "significance_sigma": float(np.sqrt(delta_ts)),
        "e_dec_tev": float(e_dec),
    }


def _profile_signal_ul95(
    n_on: np.ndarray,
    n_off: Optional[np.ndarray],
    alpha_exp: float,
    delta_ts: float = 2.70554,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-bin detection TS_j and 95% CL profile-likelihood upper limit mu_s,95 >= 0."""
    non = np.clip(np.asarray(n_on, dtype=np.float64), 0.0, None)
    if n_off is None:
        # Pure Poisson signal (background = 0): L(mu) = mu - n_on * ln(mu)
        mu_hat = non.copy()
        nll_hat = mu_hat - _xlogy(non, mu_hat)
        # Detection TS vs background=0 is meaningful for n_on >= 4 (~2 sigma count threshold)
        ts = np.where(non > 0, 2.0 * non, 0.0)
        lo = mu_hat.copy()
        hi = np.maximum(non + 6.0 * np.sqrt(non + 1.0) + 4.0, 4.0)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            d = 2.0 * ((mid - _xlogy(non, mid)) - nll_hat)
            hi = np.where(d > delta_ts, mid, hi)
            lo = np.where(d > delta_ts, lo, mid)
        return ts, 0.5 * (lo + hi)

    noff = np.clip(np.asarray(n_off, dtype=np.float64), 0.0, None)
    a = float(alpha_exp)
    mu_hat = np.maximum(0.0, non - a * noff)
    w_0 = wstat_per_bin(np.zeros_like(non), non, noff, a)
    w_hat = wstat_per_bin(mu_hat, non, noff, a)
    ts = np.maximum(0.0, 2.0 * (w_0 - w_hat))

    lo = mu_hat.copy()
    hi = mu_hat + 6.0 * np.sqrt(non + (a * a) * noff + 1.0) + 6.0
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        d = 2.0 * (wstat_per_bin(mid, non, noff, a) - w_hat)
        hi = np.where(d > delta_ts, mid, hi)
        lo = np.where(d > delta_ts, lo, mid)
    return ts, 0.5 * (lo + hi)


def compute_forward_folded_sed(
    n_obs,
    aeff: dict,
    fit_result: dict,
    *,
    migration: Optional[dict] = None,
    n_off=None,
    alpha_exp: float = 0.2,
    n_eff_counts=None,
    ul_ts_threshold: float = 4.0,
) -> Dict[str, np.ndarray]:
    """Compute forward-folded SED flux points AND 95% CL profile upper limits for low-TS bins.

    Eliminates upward survivorship bias: bins within the active fit range that have
    TS_j < ul_ts_threshold (including zero/negative excess) are flagged in ``is_ul``
    with 95% CL upper limits in ``flux_ul95`` rather than silently discarded.
    """
    n_on = np.asarray(n_obs, dtype=np.float64)
    centres_tev = _reco_bin_centres_gev(aeff, migration or {}, len(n_on)) / 1000.0
    n_pred_sig = np.asarray(fit_result.get("n_pred_signal", fit_result["n_pred"]), dtype=np.float64)
    fit_mask = np.asarray(fit_result.get("fit_mask", np.ones_like(n_on, dtype=bool)), dtype=bool)
    eff_noff = n_off if n_off is not None else fit_result.get("n_off")
    eff_alpha = float(alpha_exp if n_off is not None else fit_result.get("alpha_exp", alpha_exp))

    if eff_noff is not None:
        n_off_arr = np.asarray(eff_noff, dtype=np.float64)
        n_excess = n_on - eff_alpha * n_off_arr
        n_err = np.sqrt(np.clip(n_on, 0.0, None) + (eff_alpha ** 2) * np.clip(n_off_arr, 0.0, None))
    else:
        n_excess = n_on
        if n_eff_counts is not None:
            raw_c = np.asarray(n_eff_counts, dtype=np.float64)
            rel = np.where(raw_c > 0, 1.0 / np.sqrt(np.maximum(raw_c, 1.0)), 1.0)
            n_err = np.abs(n_excess) * rel
        else:
            n_err = np.sqrt(np.clip(n_on, 1.0, None))

    ts_bin, mu_ul95 = _profile_signal_ul95(n_on, eff_noff, eff_alpha)

    e_ref = float(fit_result.get("e_ref_tev", 1.0))
    if fit_result.get("model") == "log_parabola":
        f_model = log_parabola_flux(
            centres_tev, fit_result["f0"], fit_result["alpha"], fit_result.get("beta", 0.0), e_ref_tev=e_ref
        )
    else:
        f_model = power_law_flux(centres_tev, fit_result["f0"], fit_result["alpha"], e_ref_tev=e_ref)

    in_response = fit_mask & (n_pred_sig > 0.0)
    if eff_noff is None and n_eff_counts is not None:
        # Raw MC unweighted diagnostic mode: display all populated bins in range
        detected = in_response & (n_excess > 0.0)
    else:
        detected = in_response & (n_excess > 0.0) & (ts_bin >= float(ul_ts_threshold))
    is_ul = in_response & (~detected)

    flux = np.zeros_like(centres_tev)
    flux_err = np.zeros_like(centres_tev)
    flux_ul95 = np.zeros_like(centres_tev)
    flux[detected] = f_model[detected] * (n_excess[detected] / n_pred_sig[detected])
    flux_err[detected] = f_model[detected] * (n_err[detected] / n_pred_sig[detected])
    flux_ul95[is_ul] = f_model[is_ul] * (mu_ul95[is_ul] / n_pred_sig[is_ul])

    return {
        "bin_centres_tev": centres_tev,
        "flux": flux,
        "flux_err": flux_err,
        "flux_ul95": flux_ul95,
        "valid": detected,
        "is_ul": is_ul,
        "ts_per_bin": ts_bin,
        "n_excess": n_excess,
    }


# ---------------------------------------------------------------------------
# Exposure Weighting (Signal Gammas & Physical Cosmic-Ray Proton Background)
# ---------------------------------------------------------------------------

def _session_exposure_weights(
    energies_gev: np.ndarray,
    manifest: Optional[dict],
    n_thrown_total: int,
    e_min_gev: float,
    e_max_gev: float,
    gen_index: float,
    impact_radius_m: float,
    split_fraction: float,
) -> np.ndarray:
    """Compute differential gamma thrown exposure [m^2 / GeV] at each event's true energy."""
    e = np.asarray(energies_gev, dtype=np.float64)
    if manifest and manifest.get("sessions"):
        total_exp = np.zeros_like(e)
        for s in manifest["sessions"]:
            params = s.get("params") or {}
            s_emin = float(params.get("e_min", e_min_gev))
            s_emax = float(params.get("e_max", e_max_gev))
            s_alpha = float(params.get("spectral_index", gen_index))
            s_r = float(params.get("impact_radius", impact_radius_m))
            s_n = float(s.get("gammas_thrown_session", 0)) * float(split_fraction)
            if s_n <= 0 or s_emax <= s_emin or s_r <= 0:
                continue
            area_s = np.pi * (s_r ** 2)
            if abs(s_alpha - 1.0) < 1e-5:
                c_s = s_n / np.log(s_emax / s_emin)
            else:
                c_s = s_n * (1.0 - s_alpha) / (s_emax ** (1.0 - s_alpha) - s_emin ** (1.0 - s_alpha))
            in_s = (e >= s_emin) & (e <= s_emax)
            total_exp[in_s] += (c_s * np.power(e[in_s], -s_alpha)) / area_s
        return np.clip(total_exp, 1e-30, None)

    area = np.pi * (float(impact_radius_m) ** 2)
    n_eff = float(n_thrown_total) * float(split_fraction)
    if abs(gen_index - 1.0) < 1e-5:
        c_gen = n_eff / np.log(e_max_gev / e_min_gev)
    else:
        c_gen = n_eff * (1.0 - gen_index) / (e_max_gev ** (1.0 - gen_index) - e_min_gev ** (1.0 - gen_index))
    return np.clip((c_gen * np.power(e, -gen_index)) / area, 1e-30, None)


def compute_cosmic_ray_background_counts(
    hadron_true_e_gev: np.ndarray,
    hadron_reco_e_gev: np.ndarray,
    reco_bin_edges_gev: np.ndarray,
    obs_time_s: float,
    *,
    manifest: Optional[dict] = None,
    n_thrown_hadrons: int = 0,
    hadron_e_min_gev: float = 100.0,
    hadron_e_max_gev: float = 30000.0,
    hadron_gen_index: float = 2.0,
    impact_radius_m: float = 750.0,
    diffuse_fov_deg: float = 2.5,
    theta_cut_deg: float = 0.16,
    split_fraction: float = 1.0,
    cr_i0_tev: float = CR_PROTON_I0_TEV,
    cr_index: float = CR_PROTON_INDEX,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reweight surviving diffuse MC hadrons to physical E^{-2.7} cosmic-ray ON counts.

    Each isotropic MC hadron across the diffuse cone [0, diffuse_fov_deg] represents
    differential thrown exposure dN / (dE dA dOmega). Pooling all surviving FOV hadrons
    and scaling by Omega_ON = 2*pi*(1 - cos(theta_cut)) cancels Omega_thrown when
    diffuse_fov is uniform across sessions (and handles multi-FOV manifests exactly),
    giving 200x higher MC precision than cutting on theta <= theta_cut first.
    """
    he = np.asarray(hadron_true_e_gev, dtype=np.float64)
    hr = np.asarray(hadron_reco_e_gev, dtype=np.float64)
    edges = np.asarray(reco_bin_edges_gev, dtype=np.float64)
    n_reco = len(edges) - 1
    if len(he) == 0:
        return np.zeros(n_reco, dtype=np.float64), np.zeros(n_reco, dtype=np.float64)

    omega_on = 2.0 * np.pi * (1.0 - np.cos(np.radians(max(float(theta_cut_deg), 1e-4))))

    if manifest and manifest.get("sessions"):
        exp_area_sr = np.zeros_like(he)
        for s in manifest["sessions"]:
            params = s.get("params") or {}
            s_emin = float(params.get("hadron_e_min", params.get("e_min", hadron_e_min_gev)))
            s_emax = float(params.get("hadron_e_max", params.get("e_max", hadron_e_max_gev)))
            s_alpha = float(params.get("hadron_spectral_index", params.get("spectral_index", hadron_gen_index)))
            s_r = float(params.get("impact_radius", impact_radius_m))
            s_fov = float(params.get("diffuse_fov", diffuse_fov_deg))
            s_nh = float(s.get("hadrons_thrown_session", 0)) * float(split_fraction)
            if s_nh <= 0 or s_emax <= s_emin or s_r <= 0:
                continue
            area_s = np.pi * (s_r ** 2)
            omega_s = 2.0 * np.pi * (1.0 - np.cos(np.radians(max(s_fov, 0.25))))
            if abs(s_alpha - 1.0) < 1e-5:
                c_s = s_nh / np.log(s_emax / s_emin)
            else:
                c_s = s_nh * (1.0 - s_alpha) / (s_emax ** (1.0 - s_alpha) - s_emin ** (1.0 - s_alpha))
            in_s = (he >= s_emin) & (he <= s_emax)
            exp_area_sr[in_s] += (c_s * np.power(he[in_s], -s_alpha)) / (area_s * omega_s)
        valid_exp = exp_area_sr > 0
        if not np.any(valid_exp):
            exp_area_sr = np.full_like(he, 1e30)
        else:
            exp_area_sr = np.where(valid_exp, exp_area_sr, 1e30)
    else:
        n_eff = max(float(n_thrown_hadrons) * float(split_fraction), float(len(he)))
        area = np.pi * (float(impact_radius_m) ** 2)
        omega_thr = 2.0 * np.pi * (1.0 - np.cos(np.radians(max(float(diffuse_fov_deg), 0.25))))
        h_emin = min(float(hadron_e_min_gev), float(np.min(he)))
        h_emax = max(float(hadron_e_max_gev), float(np.max(he))) * 1.0001
        if abs(hadron_gen_index - 1.0) < 1e-5:
            c_h = n_eff / np.log(h_emax / h_emin)
        else:
            c_h = n_eff * (1.0 - hadron_gen_index) / (h_emax ** (1.0 - hadron_gen_index) - h_emin ** (1.0 - hadron_gen_index))
        exp_area_sr = np.clip((c_h * np.power(he, -hadron_gen_index)) / (area * omega_thr), 1e-30, None)

    # Differential CR flux in [m^{-2} s^{-1} sr^{-1} GeV^{-1}]
    cr_flux_gev = (float(cr_i0_tev) * np.power(he / 1000.0, -float(cr_index))) / 1000.0
    w_h = (float(obs_time_s) * omega_on * cr_flux_gev) / exp_area_sr
    mu_bg_on, _ = np.histogram(hr, bins=edges, weights=w_h)
    var_bg_mc, _ = np.histogram(hr, bins=edges, weights=w_h ** 2)
    return mu_bg_on, var_bg_mc


# ---------------------------------------------------------------------------
# Disjoint MC Closure Test (Stratified Splits, Rectangular IRFs, Barlow-Beeston)
# ---------------------------------------------------------------------------

def _stratified_class_split(
    true_class: np.ndarray,
    true_energy_gev: np.ndarray,
    irf_fraction: float,
    rng: np.random.Generator,
    n_strata: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly disjoint (irf_mask, obs_mask) stratified in log(E_true) per particle class.

    Stratification in log(E_true) guarantees every session/energy band in a multi-session
    cohort receives the exact target split fraction ``irf_fraction`` and ``1 - irf_fraction``.
    """
    n = len(true_class)
    irf_m = np.zeros(n, dtype=bool)
    f = float(np.clip(irf_fraction, 0.05, 0.95))
    for cls_val in (1.0, 0.0):
        idx_cls = np.flatnonzero(true_class == cls_val)
        if len(idx_cls) == 0:
            continue
        order = idx_cls[np.argsort(true_energy_gev[idx_cls])]
        for chunk in np.array_split(order, min(n_strata, len(order))):
            perm = rng.permutation(len(chunk))
            k = int(round(len(chunk) * f))
            irf_m[chunk[perm[:k]]] = True
    return irf_m, ~irf_m


def run_mc_closure_test(
    true_energy_gev: np.ndarray,
    reco_energy_gev: np.ndarray,
    true_class: np.ndarray,
    passed_cut: np.ndarray,
    irf_mask: np.ndarray,
    obs_mask: np.ndarray,
    *,
    obs_time_s: float = 36000.0,
    target_f0: float = CRAB_F0_VERITAS,
    target_alpha: float = CRAB_INDEX_VERITAS,
    target_beta: float = 0.0,
    fit_model: str = "power_law",
    e_ref_tev: float = 1.0,
    manifest: Optional[dict] = None,
    n_thrown_gammas: int = 0,
    n_thrown_hadrons: int = 0,
    impact_radius_m: float = 750.0,
    e_min_gev: float = 100.0,
    e_max_gev: float = 30000.0,
    gen_index: float = 2.0,
    n_bins: int = N_ENERGY_BINS,
    n_true_bins: int = N_TRUE_ENERGY_BINS,
    e_safe_gev: Optional[float] = None,
    alpha_exp: float = 0.2,
    theta_cut_deg: float = 0.16,
    bg_rate_per_bin: Optional[np.ndarray] = None,
    resample_splits_per_trial: bool = True,
    include_irf_variance: bool = True,
    n_trials: int = 30,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run a leak-free Poisson MC closure test using strictly disjoint IRF & Mock-Obs splits."""
    irf_m0 = np.asarray(irf_mask, dtype=bool)
    obs_m0 = np.asarray(obs_mask, dtype=bool)
    if np.any(irf_m0 & obs_m0):
        raise ValueError("irf_mask and obs_mask must be strictly disjoint")

    te = np.asarray(true_energy_gev, dtype=np.float64)
    re = np.asarray(reco_energy_gev, dtype=np.float64)
    tc = np.asarray(true_class, dtype=np.float64)
    sel = np.asarray(passed_cut, dtype=bool)

    g_all = tc == 1.0
    h_all = tc == 0.0
    n_g_tot = max(int(np.sum(g_all)), 1)
    n_h_tot = max(int(np.sum(h_all)), 1)

    base_irf_g_frac = max(float(np.sum(irf_m0 & g_all)) / float(n_g_tot), 1e-6)
    rng = np.random.default_rng(seed)

    def _build_split_state(cur_irf_m: np.ndarray, cur_obs_m: np.ndarray):
        irf_g = cur_irf_m & g_all
        obs_g = cur_obs_m & g_all
        irf_g_frac = max(float(np.sum(irf_g)) / float(n_g_tot), 1e-6)
        obs_g_frac = max(float(np.sum(obs_g)) / float(n_g_tot), 1e-6)

        if manifest and manifest.get("sessions"):
            scaled_manifest = {
                **manifest,
                "sessions": [
                    {
                        **s,
                        "gammas_thrown_session": (
                            max(1, int(round(int(s.get("gammas_thrown_session", 0)) * irf_g_frac)))
                            if int(s.get("gammas_thrown_session", 0)) > 0
                            else 0
                        ),
                    }
                    for s in manifest["sessions"]
                ],
            }
            aeff_s = build_effective_area_from_manifest(
                scaled_manifest, te[irf_g], sel[irf_g], n_bins=n_true_bins
            )
        else:
            aeff_s = build_effective_area(
                te[irf_g],
                sel[irf_g],
                max(int(round(n_thrown_gammas * irf_g_frac)), int(np.sum(irf_g))),
                impact_radius_m=impact_radius_m,
                e_min=e_min_gev,
                e_max=e_max_gev,
                gen_index=gen_index,
                n_bins=n_true_bins,
            )

        irf_sel_g = irf_g & sel
        mig_s = build_energy_migration_matrix(
            te[irf_sel_g],
            re[irf_sel_g],
            e_min=float(aeff_s["bin_edges"][0]),
            e_max=float(aeff_s["bin_edges"][-1]),
            true_bin_edges=aeff_s["bin_edges"],
            n_reco_bins=n_bins,
        )
        r_edges = mig_s["reco_bin_edges"]

        if e_safe_gev is None:
            th = compute_energy_threshold(
                aeff_s,
                spectral_index=target_alpha,
                true_energies_gev=te[irf_sel_g],
                reco_energies_gev=re[irf_sel_g],
            )
            e_safe_use = th["e_safe_gev"]
        else:
            e_safe_use = float(e_safe_gev)

        obs_sel_g = obs_g & sel
        e_obs_true = te[obs_sel_g]
        e_obs_reco = re[obs_sel_g]
        exp_density = _session_exposure_weights(
            e_obs_true, manifest, n_thrown_gammas, e_min_gev, e_max_gev, gen_index, impact_radius_m, obs_g_frac
        )
        if abs(target_beta) > 1e-12:
            src_flux_gev = log_parabola_flux(
                e_obs_true / 1000.0, target_f0, target_alpha, target_beta, e_ref_tev=e_ref_tev
            ) / 1000.0
        else:
            src_flux_gev = power_law_flux(
                e_obs_true / 1000.0, target_f0, target_alpha, e_ref_tev=e_ref_tev
            ) / 1000.0

        sig_weights = (float(obs_time_s) * src_flux_gev) / exp_density
        mu_sig, _ = np.histogram(e_obs_reco, bins=r_edges, weights=sig_weights)

        # Binomial finite-sample correction (1 - p_sel) for mock-observation MC weight variance
        t_idx = np.clip(np.digitize(e_obs_true, aeff_s["bin_edges"]) - 1, 0, len(aeff_s["aeff"]) - 1)
        p_eff = np.clip(
            aeff_s["n_selected"][t_idx] / np.maximum(aeff_s["n_simulated"][t_idx], 1.0),
            0.0,
            0.99,
        )
        var_obs_mc, _ = np.histogram(e_obs_reco, bins=r_edges, weights=(sig_weights ** 2) * (1.0 - p_eff))

        if bg_rate_per_bin is not None:
            mu_bg = np.asarray(bg_rate_per_bin, dtype=np.float64)
            var_bg = np.zeros_like(mu_bg)
        else:
            obs_sel_h = cur_obs_m & h_all & sel
            obs_h_frac = max(float(np.sum(cur_obs_m & h_all)) / float(n_h_tot), 1e-6)
            if np.any(obs_sel_h):
                mu_bg, var_bg = compute_cosmic_ray_background_counts(
                    te[obs_sel_h],
                    re[obs_sel_h],
                    r_edges,
                    obs_time_s,
                    manifest=manifest,
                    n_thrown_hadrons=n_thrown_hadrons,
                    hadron_e_min_gev=e_min_gev,
                    hadron_e_max_gev=e_max_gev,
                    hadron_gen_index=gen_index,
                    impact_radius_m=impact_radius_m,
                    theta_cut_deg=theta_cut_deg,
                    split_fraction=obs_h_frac,
                )
            else:
                mu_bg = np.zeros_like(mu_sig)
                var_bg = np.zeros_like(mu_sig)

        return aeff_s, mig_s, e_safe_use, mu_sig, mu_bg, (var_obs_mc + var_bg)

    aeff_0, mig_0, e_safe_0, mu_sig_0, mu_bg_0, extra_var_0 = _build_split_state(irf_m0, obs_m0)

    f0_vals, alpha_vals, beta_vals = [], [], []
    f0_errs, alpha_errs, beta_errs = [], [], []
    delta_ts_vals = []

    for trial_idx in range(int(n_trials)):
        if resample_splits_per_trial and trial_idx > 0:
            cur_irf, cur_obs = _stratified_class_split(tc, te, base_irf_g_frac, rng)
            aeff_t, mig_t, e_safe_t, mu_sig_t, mu_bg_t, extra_var_t = _build_split_state(cur_irf, cur_obs)
        else:
            aeff_t, mig_t, e_safe_t, mu_sig_t, mu_bg_t, extra_var_t = (
                aeff_0, mig_0, e_safe_0, mu_sig_0, mu_bg_0, extra_var_0
            )

        n_on = rng.poisson(np.clip(mu_sig_t + mu_bg_t, 0.0, None)).astype(np.float64)
        n_off = rng.poisson(np.clip(mu_bg_t / float(alpha_exp), 0.0, None)).astype(np.float64)
        ev_use = extra_var_t if include_irf_variance else None

        fit = fit_spectrum(
            n_on,
            aeff_t,
            mig_t,
            obs_time_s,
            f0_init=target_f0,
            alpha_init=target_alpha,
            n_off=n_off,
            alpha_exp=alpha_exp,
            model=fit_model,
            beta_init=target_beta,
            e_ref_tev=e_ref_tev,
            e_min_fit_gev=e_safe_t,
            include_irf_variance=include_irf_variance,
            extra_mc_var=ev_use,
            min_mc_counts=5,
        )
        f0_vals.append(fit["f0"])
        alpha_vals.append(fit["alpha"])
        beta_vals.append(fit["beta"])
        f0_errs.append(fit["f0_err"])
        alpha_errs.append(fit["alpha_err"])
        beta_errs.append(fit["beta_err"])
        if fit_model == "power_law" and abs(target_beta) < 1e-12:
            curv = compute_curvature_ts(
                n_on,
                aeff_t,
                mig_t,
                obs_time_s,
                n_off=n_off,
                alpha_exp=alpha_exp,
                e_ref_tev=e_ref_tev,
                e_min_fit_gev=e_safe_t,
                include_irf_variance=include_irf_variance,
                extra_mc_var=ev_use,
                min_mc_counts=5,
            )
            delta_ts_vals.append(curv["delta_ts"])

    f0_arr = np.asarray(f0_vals)
    alpha_arr = np.asarray(alpha_vals)
    beta_arr = np.asarray(beta_vals)
    f0_err_arr = np.asarray(f0_errs)
    alpha_err_arr = np.asarray(alpha_errs)
    beta_err_arr = np.asarray(beta_errs)

    pull_f0 = (f0_arr - target_f0) / np.where(f0_err_arr > 0, f0_err_arr, np.nan)
    pull_alpha = (alpha_arr - target_alpha) / np.where(alpha_err_arr > 0, alpha_err_arr, np.nan)
    pull_beta = (beta_arr - target_beta) / np.where(beta_err_arr > 0, beta_err_arr, np.nan)

    return {
        "aeff": aeff_0,
        "migration": mig_0,
        "e_safe_gev": e_safe_0,
        "mu_signal": mu_sig_0,
        "mu_bg_on": mu_bg_0,
        "f0": f0_arr,
        "alpha": alpha_arr,
        "beta": beta_arr,
        "f0_err": f0_err_arr,
        "alpha_err": alpha_err_arr,
        "pull_f0_mean": float(np.nanmean(pull_f0)),
        "pull_f0_std": float(np.nanstd(pull_f0)),
        "pull_alpha_mean": float(np.nanmean(pull_alpha)),
        "pull_alpha_std": float(np.nanstd(pull_alpha)),
        "pull_beta_mean": float(np.nanmean(pull_beta)) if fit_model == "log_parabola" else 0.0,
        "pull_beta_std": float(np.nanstd(pull_beta)) if fit_model == "log_parabola" else 0.0,
        "delta_ts_median": float(np.median(delta_ts_vals)) if delta_ts_vals else None,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_spectrum(fit_result, aeff, output_path="data/spectral_fit.png", migration: Optional[dict] = None):
    """Publication-quality plot: reconstructed counts & differential SED with 95% CL upper limits."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    n_obs = fit_result["n_obs"]
    n_pred = fit_result["n_pred"]
    bin_centres_tev = _reco_bin_centres_gev(aeff, migration or {}, len(n_obs)) / 1000.0
    bin_edges_tev = _reco_bin_edges_gev(aeff, migration or {}, len(n_obs)) / 1000.0

    ax = axes[0]
    obs_err = np.sqrt(np.clip(n_obs, 1, None))
    pos = n_obs > 0
    if np.any(pos):
        ax.errorbar(bin_centres_tev[pos], n_obs[pos], yerr=obs_err[pos], fmt="ko", capsize=4, markersize=5, label="Observed ON")
    if fit_result.get("n_off") is not None:
        bg_est = fit_result["alpha_exp"] * fit_result["n_off"]
        ax.step(bin_edges_tev, np.append(bg_est, bg_est[-1]), where="post", color="slategray", ls=":", lw=1.6, label=r"Scaled OFF ($\alpha N_{\rm off}$)")
    ax.step(bin_edges_tev, np.append(n_pred, n_pred[-1]), where="post", color="crimson", lw=2, label="Best-fit model")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Reconstructed Energy [TeV]", fontsize=13)
    ax.set_ylabel(r"Counts", fontsize=13)
    ax.set_title("Forward-Folded Spectral Fit", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, which="both")

    ax = axes[1]
    e_plot = np.logspace(np.log10(bin_edges_tev[0]), np.log10(bin_edges_tev[-1]), 200)
    e_ref = float(fit_result.get("e_ref_tev", 1.0))
    if fit_result.get("model") == "log_parabola":
        flux_fit = log_parabola_flux(e_plot, fit_result["f0"], fit_result["alpha"], fit_result.get("beta", 0.0), e_ref_tev=e_ref)
    else:
        flux_fit = power_law_flux(e_plot, fit_result["f0"], fit_result["alpha"], e_ref_tev=e_ref)

    sed = compute_forward_folded_sed(n_obs, aeff, fit_result, migration=migration)
    det = sed["valid"]
    if np.any(det):
        ax.errorbar(
            bin_centres_tev[det],
            sed["flux"][det],
            yerr=sed["flux_err"][det],
            fmt="ko",
            capsize=3,
            markersize=5,
            label=r"SED points ($\mathrm{TS} \geq 4$)",
        )
    ul = sed["is_ul"] & (sed["flux_ul95"] > 0)
    if np.any(ul):
        ax.errorbar(
            bin_centres_tev[ul],
            sed["flux_ul95"][ul],
            yerr=0.35 * sed["flux_ul95"][ul],
            uplims=True,
            fmt="v",
            color="dimgray",
            capsize=3,
            markersize=5,
            label="95% CL upper limits",
        )

    ax.plot(
        e_plot,
        flux_fit,
        "r-",
        lw=2.5,
        label=rf"Best fit: $f_0 = {fit_result['f0']:.2e}$, $\alpha = {fit_result['alpha']:.2f} \pm {fit_result['alpha_err']:.2f}$",
    )
    flux_veritas = power_law_flux(e_plot, CRAB_F0_VERITAS, CRAB_INDEX_VERITAS)
    ax.plot(e_plot, flux_veritas, "b--", lw=1.5, alpha=0.7, label=rf"VERITAS Crab ($\alpha = {CRAB_INDEX_VERITAS}$)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Energy [TeV]", fontsize=13)
    ax.set_ylabel(r"$dN/dE$ [m$^{-2}$ s$^{-1}$ TeV$^{-1}$]", fontsize=13)
    ax.set_title("Differential Energy Spectrum", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    print(f"Saved spectral fit plot to {output_path}")
    return fig


# ---------------------------------------------------------------------------
# MC CLI helpers
# ---------------------------------------------------------------------------

def build_observed_counts_from_mc(
    test_data_root, model_path, gamma_cut=0.5, e_min=80.0, e_max=30_000.0, n_reco_bins: int = N_ENERGY_BINS
):
    """Construct reconstructed-energy histogram from an MC test dataset."""
    results = run_gnn_inference(test_data_root, model_path)
    gamma_mask = results["true_class"] == 1.0
    gamma_reco_e = results["reco_energy_gev"][gamma_mask]
    gamma_score = results["pred_class_score"][gamma_mask]
    passed = _gamma_classification_cut(gamma_score, threshold=gamma_cut)

    bin_edges = np.logspace(np.log10(e_min), np.log10(e_max), int(n_reco_bins) + 1)
    n_obs, _ = np.histogram(gamma_reco_e[passed], bins=bin_edges)
    return n_obs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--irfs", default="data/irfs.npz", help="Path to saved IRFs from irf.py")
    parser.add_argument("--test-data", default="data/crab_test", help="Root directory of the processed test dataset")
    parser.add_argument("--model", default="data/spatiotemporal_gnn.pt", help="Path to trained SpatiotemporalGNN weights")
    parser.add_argument("--obs-time", type=float, default=3600.0, help="Observation time in seconds (default: 1 hour)")
    parser.add_argument("--gamma-cut", type=float, default=0.5)
    parser.add_argument("--model-type", choices=["power_law", "log_parabola"], default="power_law")
    parser.add_argument("--output-dir", default="data")
    args = parser.parse_args()

    aeff, migration = load_irfs(args.irfs)
    r_edges = _reco_bin_edges_gev(aeff, migration, migration["matrix"].shape[1])
    n_obs = build_observed_counts_from_mc(
        args.test_data, args.model, gamma_cut=args.gamma_cut,
        e_min=float(r_edges[0]), e_max=float(r_edges[-1]), n_reco_bins=len(r_edges) - 1,
    )
    if n_obs.sum() == 0:
        print("ERROR: No gamma events survived the classification cut. Cannot fit spectrum.")
        return

    th = compute_energy_threshold(aeff, spectral_index=CRAB_INDEX_VERITAS)
    fit = fit_spectrum(
        n_obs, aeff, migration, args.obs_time,
        model=args.model_type, e_min_fit_gev=th["e_safe_gev"],
    )
    print(f"Converged: {fit['success']} | f0={fit['f0']:.3e}+/-{fit['f0_err']:.3e} | alpha={fit['alpha']:.3f}+/-{fit['alpha_err']:.3f}")
    plot_spectrum(fit, aeff, output_path=os.path.join(args.output_dir, "spectral_fit.png"), migration=migration)


if __name__ == "__main__":
    main()
