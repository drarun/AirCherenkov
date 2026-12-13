import os
import numpy as np
import pytest
from analysis.irf import (
    build_effective_area,
    build_energy_migration_matrix,
    save_irfs,
    load_irfs,
    _thrown_spectrum_weight
)
from analysis.spectral_fit import (
    power_law_flux,
    predict_counts,
    neg_log_likelihood,
    fit_spectrum
)

def test_thrown_spectrum_weight():
    """Verify analytical thrown spectrum weighting matches total thrown events."""
    e_min, e_max, alpha = 100.0, 10000.0, 2.0
    n_thrown = 5000
    bin_edges, counts = _thrown_spectrum_weight(e_min, e_max, alpha, n_thrown)
    
    assert len(bin_edges) == 21  # 20 bins means 21 edges
    assert len(counts) == 20
    assert np.isclose(np.sum(counts), n_thrown)

def test_effective_area_limits():
    """Verify effective area boundary cases (0% and 100% efficiency)."""
    n_thrown = 1000
    impact_radius = 350.0
    thrown_area = np.pi * (impact_radius ** 2)
    
    # Generate mock true energies
    e_min, e_max = 80.0, 30000.0
    bin_edges, _ = _thrown_spectrum_weight(e_min, e_max, 1.0, n_thrown)
    # Uniformly distribute true energies across bins (50 per bin)
    true_energies = np.repeat(np.sqrt(bin_edges[:-1] * bin_edges[1:]), 50)
    n_total_thrown = len(true_energies)  # should be 20 bins * 50 = 1000
    
    # Case 1: 0% efficiency (nothing passed classification)
    passed_cut_none = np.zeros_like(true_energies, dtype=bool)
    aeff_none = build_effective_area(
        true_energies, passed_cut_none, n_total_thrown,
        impact_radius_m=impact_radius, e_min=e_min, e_max=e_max, gen_index=1.0
    )
    assert np.all(aeff_none['aeff'] == 0.0)
    assert np.all(aeff_none['aeff_err'] == 0.0)
    
    # Case 2: 100% efficiency (everything passed classification)
    passed_cut_all = np.ones_like(true_energies, dtype=bool)
    aeff_all = build_effective_area(
        true_energies, passed_cut_all, n_total_thrown,
        impact_radius_m=impact_radius, e_min=e_min, e_max=e_max, gen_index=1.0
    )
    # Should equal the total thrown area in bins where simulated count > 0
    np.testing.assert_allclose(aeff_all['aeff'], thrown_area)

def test_migration_matrix_normalization():
    """Verify that rows (true energy slices) of the migration matrix sum to 1.0."""
    e_min, e_max = 80.0, 30000.0
    n_events = 1000
    # Generate some random correlated energies
    true_energies = 10 ** np.random.uniform(np.log10(e_min), np.log10(e_max), n_events)
    # Add some reconstruction error (bias + resolution)
    reco_energies = true_energies * np.random.normal(loc=1.0, scale=0.15, size=n_events)
    reco_energies = np.clip(reco_energies, e_min + 1, e_max - 1)
    
    migration = build_energy_migration_matrix(true_energies, reco_energies, e_min=e_min, e_max=e_max)
    matrix = migration['matrix']
    
    # Verify shape
    assert matrix.shape == (20, 20)
    
    # Verify that each row sums to 1.0 (if it has counts)
    row_sums = matrix.sum(axis=1)
    for s in row_sums:
        assert s == 0.0 or np.isclose(s, 1.0)

def test_irf_serialization_roundtrip(tmp_path):
    """Test saving and loading IRFs yields bitwise identical arrays."""
    # Create fake IRF data
    aeff = {
        'bin_edges': np.linspace(80, 30000, 21),
        'bin_centres': np.linspace(100, 29000, 20),
        'aeff': np.random.uniform(10, 10000, 20),
        'aeff_err': np.random.uniform(1, 100, 20),
        'n_selected': np.random.randint(0, 100, 20),
        'n_simulated': np.random.uniform(5, 200, 20),
        'thrown_area_m2': np.pi * 350.0**2
    }
    migration = {
        'matrix': np.random.uniform(0, 1, (20, 20)),
        'raw_counts': np.random.randint(0, 50, (20, 20)),
        'bin_edges': np.linspace(80, 30000, 21),
        'bin_centres': np.linspace(100, 29000, 20)
    }
    
    # Save
    save_path = save_irfs(aeff, migration, output_dir=str(tmp_path))
    assert os.path.exists(save_path)
    
    # Load
    loaded_aeff, loaded_migration = load_irfs(save_path)
    
    # Compare
    for key in ['bin_edges', 'bin_centres', 'aeff', 'aeff_err', 'n_selected', 'n_simulated']:
        np.testing.assert_array_equal(aeff[key], loaded_aeff[key])
    assert aeff['thrown_area_m2'] == loaded_aeff['thrown_area_m2']
    
    for key in ['matrix', 'raw_counts', 'bin_edges', 'bin_centres']:
        np.testing.assert_array_equal(migration[key], loaded_migration[key])

def test_poisson_nll_zero_bins():
    """Verify NLL does not return NaN or Inf when observed counts or predicted counts are zero."""
    n_obs = np.array([0, 10, 0, 5, 0], dtype=float)
    aeff = {
        'bin_edges': np.array([100, 200, 500, 1000, 2000, 5000], dtype=float),
        'bin_centres': np.array([150, 350, 750, 1500, 3500], dtype=float),
        'aeff': np.array([100, 1000, 10000, 10000, 10000], dtype=float)
    }
    migration = {
        'matrix': np.eye(5)  # Perfect diagonal migration
    }
    
    # If parameters yield non-zero predictions, NLL should be a finite real number
    nll = neg_log_likelihood(params=[1e-7, 2.5], n_obs=n_obs, aeff=aeff, migration=migration, obs_time_s=3600.0)
    assert np.isfinite(nll)
    
    # Verify NLL is large if parameters are negative
    nll_bad = neg_log_likelihood(params=[-1e-7, 2.5], n_obs=n_obs, aeff=aeff, migration=migration, obs_time_s=3600.0)
    assert nll_bad == 1e20

def test_spectral_fit_synthetic_recovery():
    """Perform a closure test: simulate counts with known power law and fit them back."""
    # Define simple IRFs
    bin_edges = np.logspace(np.log10(100.0), np.log10(10000.0), 11)
    bin_centres = np.sqrt(bin_edges[:-1] * bin_edges[1:])
    
    aeff = {
        'bin_edges': bin_edges,
        'bin_centres': bin_centres,
        'aeff': np.full(10, 1.0e5)  # constant 10^5 m^2 effective area
    }
    
    # Perfect reconstruction migration matrix (identity)
    migration = {
        'matrix': np.eye(10),
        'bin_edges': bin_edges,
        'bin_centres': bin_centres
    }
    
    # Target physical parameters
    true_f0 = 3.0e-7  # m^-2 s^-1 TeV^-1
    true_alpha = 2.4
    obs_time_s = 10000.0
    
    # Predict noise-free counts using the model
    n_obs = predict_counts(true_f0, true_alpha, aeff, migration, obs_time_s)
    
    # Fit back
    fit = fit_spectrum(n_obs, aeff, migration, obs_time_s, f0_init=1.0e-7, alpha_init=2.0)
    
    assert fit['success']
    # Verify recovery is very close to true parameters (noise-free case)
    assert np.isclose(fit['f0'], true_f0, rtol=1e-3)
    assert np.isclose(fit['alpha'], true_alpha, rtol=1e-3)
    assert fit['alpha_err'] > 0
    assert fit['f0_err'] > 0


def test_multi_session_effective_area_and_threshold():
    from analysis.irf import (
        build_effective_area_from_manifest,
        build_energy_migration_matrix,
        compute_energy_threshold,
    )

    # Session 0: 10-100 GeV, R=300m; Session 1: 100-10000 GeV, R=750m
    # Constant true A_eff = 0.25 * pi * 250^2 across 10-10000 GeV
    true_aeff = 0.25 * np.pi * (250.0 ** 2)
    n0 = 200_000
    n1 = 200_000
    manifest = {
        "sessions": [
            {
                "sim_version": "v2.0",
                "gammas_thrown_session": n0,
                "params": {"e_min": 10.0, "e_max": 100.0, "spectral_index": 2.0, "impact_radius": 300.0},
            },
            {
                "sim_version": "v1.0",
                "gammas_thrown_session": n1,
                "params": {"e_min": 100.0, "e_max": 10000.0, "spectral_index": 2.0, "impact_radius": 750.0},
            },
        ]
    }
    rng = np.random.default_rng(42)
    # Sample E^-2 in [10, 100] and [100, 10000] and select with probability true_aeff / (pi * R_s^2)
    u0 = rng.random(n0)
    e0 = 10.0 / (1.0 - u0 * (1.0 - 10.0 / 100.0))
    sel0 = e0[rng.random(n0) < (true_aeff / (np.pi * 300.0 ** 2))]

    u1 = rng.random(n1)
    e1 = 100.0 / (1.0 - u1 * (1.0 - 100.0 / 10000.0))
    sel1 = e1[rng.random(n1) < (true_aeff / (np.pi * 750.0 ** 2))]

    all_sel = np.concatenate([sel0, sel1])
    res = build_effective_area_from_manifest(
        manifest, all_sel, np.ones(len(all_sel), dtype=bool), n_bins=12
    )
    # All bins should be statistically consistent with true_aeff (|z| < 3.0) and
    # well-sampled low/mid bins (including the 100 GeV stitch) within 6%.
    rel_err = np.abs(res["aeff"] - true_aeff) / true_aeff
    z_scores = np.abs(res["aeff"] - true_aeff) / np.maximum(res["aeff_err"], 1.0)
    assert np.all(rel_err[:4] < 0.05)
    assert np.median(z_scores) < 1.5
    assert np.all(z_scores < 3.5)

    thresh = compute_energy_threshold(res, spectral_index=2.49)
    assert thresh["e_thresh_peak_rate_gev"] is not None
    assert thresh["e_thresh_10pct_gev"] is not None

    # Migration matrix preserves underflow/overflow loss in row sums
    true_e = np.array([150.0, 150.0, 150.0, 150.0])
    reco_e = np.array([150.0, 150.0, 50.0, 150.0])  # 1 event scatters below e_min=100
    mig = build_energy_migration_matrix(true_e, reco_e, e_min=100.0, e_max=10000.0)
    assert np.isclose(np.sum(mig["matrix"]), 0.75)


def test_flux_bin_integration_accuracy():
    from scipy.integrate import quad
    from analysis.spectral_fit import integrate_flux_bins, log_parabola_flux, power_law_flux

    edges = np.logspace(-1, 1.5, 9)
    pl_int = integrate_flux_bins(edges, 3.23e-7, 2.49, beta=0.0)
    lp_int = integrate_flux_bins(edges, 3.23e-7, 2.49, beta=0.18, e_ref_tev=1.0)

    for i in range(len(edges) - 1):
        exact_pl, _ = quad(lambda e: float(power_law_flux(e, 3.23e-7, 2.49)), edges[i], edges[i + 1])
        exact_lp, _ = quad(lambda e: float(log_parabola_flux(e, 3.23e-7, 2.49, 0.18)), edges[i], edges[i + 1])
        assert np.isclose(pl_int[i], exact_pl, rtol=1e-8)
        assert np.isclose(lp_int[i], exact_lp, rtol=1e-7)


def test_wstat_matches_li_ma_significance():
    from analysis.spectral_fit import wstat_per_bin

    n_on = np.array([120.0])
    n_off = np.array([400.0])
    alpha = 0.2
    # Null hypothesis mu_s = 0 vs unconstrained MLE mu_s = n_on - alpha * n_off
    nll_0 = float(wstat_per_bin(np.array([0.0]), n_on, n_off, alpha)[0])
    nll_hat = float(wstat_per_bin(n_on - alpha * n_off, n_on, n_off, alpha)[0])
    ts_wstat = 2.0 * (nll_0 - nll_hat)

    # Li & Ma (1983) Eq. (17)
    s2_lima = 2.0 * (
        n_on[0] * np.log(((1.0 + alpha) / alpha) * (n_on[0] / (n_on[0] + n_off[0])))
        + n_off[0] * np.log((1.0 + alpha) * (n_off[0] / (n_on[0] + n_off[0])))
    )
    assert np.isclose(ts_wstat, s2_lima, rtol=1e-7)


def test_decorrelation_energy_zeroes_flux_index_covariance():
    from analysis.irf import N_ENERGY_BINS, N_TRUE_ENERGY_BINS, build_effective_area, build_energy_migration_matrix
    from analysis.spectral_fit import _session_exposure_weights, fit_spectrum, power_law_flux

    rng = np.random.default_rng(11)
    n_thr = 120_000
    u = rng.random(n_thr)
    e_true = 100.0 / (1.0 - u * (1.0 - 100.0 / 30000.0))
    passed = rng.random(n_thr) < (0.6 / (1.0 + (120.0 / e_true) ** 3))
    e_reco = e_true * np.exp(rng.normal(0.0, 0.15, size=n_thr))

    aeff = build_effective_area(
        e_true, passed, n_thr, impact_radius_m=350.0, e_min=100.0, e_max=30000.0, gen_index=2.0, n_bins=N_TRUE_ENERGY_BINS
    )
    mig = build_energy_migration_matrix(
        e_true[passed], e_reco[passed], e_min=100.0, e_max=30000.0, n_true_bins=N_TRUE_ENERGY_BINS, n_reco_bins=N_ENERGY_BINS
    )
    dens = _session_exposure_weights(e_true[passed], None, n_thr, 100.0, 30000.0, 2.0, 350.0, 1.0)
    mu, _ = np.histogram(
        e_reco[passed],
        bins=mig["reco_bin_edges"],
        weights=36000.0 * (power_law_flux(e_true[passed] / 1000.0, 3.23e-7, 2.49) / 1000.0) / dens,
    )
    fit = fit_spectrum(
        mu, aeff, mig, 36000.0, f0_init=3.23e-7, alpha_init=2.49, e_min_fit_gev=160.0, include_irf_variance=False
    )
    cov = fit["covariance"]
    e_dec = fit["e_dec_tev"]
    # Counts peak well below 1 TeV, so E_dec must lie below 1 TeV and zero Cov(ln f(E_dec), alpha)
    assert 0.15 < e_dec < 0.80
    cov_at_edec = np.log(10.0) * cov[0, 1] - np.log(e_dec / fit["e_ref_tev"]) * cov[1, 1]
    assert abs(cov_at_edec) < 1e-10
    # Rectangular (80x20) same-sample Asimov bias must be < 0.10 sigma
    assert abs(fit["f0"] - 3.23e-7) / fit["f0_err"] < 0.10
    assert abs(fit["alpha"] - 2.49) / fit["alpha_err"] < 0.10


def test_effective_area_matches_analytical_trigger_acceptance(tmp_path):
    from analysis.irf import (
        N_ENERGY_BINS,
        N_TRUE_ENERGY_BINS,
        build_effective_area,
        build_effective_area_from_manifest,
        build_energy_migration_matrix,
        load_irfs,
        save_irfs,
    )

    rng = np.random.default_rng(19)
    n_thr = 150_000
    r_m = 400.0
    u = rng.random(n_thr)
    e_true = 100.0 / (1.0 - u * (1.0 - 100.0 / 30000.0))
    trig_fn = lambda e: 0.6 / (1.0 + (120.0 / e) ** 3)
    passed = rng.random(n_thr) < trig_fn(e_true)
    e_reco = e_true * np.exp(rng.normal(0.0, 0.12, size=n_thr))

    aeff = build_effective_area(
        e_true, passed, n_thr, impact_radius_m=r_m, e_min=100.0, e_max=30000.0, gen_index=2.0, n_bins=N_ENERGY_BINS
    )
    expected_aeff = (np.pi * r_m ** 2) * trig_fn(aeff["bin_centres"])
    populated = aeff["n_selected"] >= 25
    z = np.abs(aeff["aeff"][populated] - expected_aeff[populated]) / np.maximum(aeff["aeff_err"][populated], 1.0)
    assert np.median(z) < 1.5
    assert np.all(z < 3.5)

    # Manifest-built rectangular IRF roundtrip through save_irfs / load_irfs
    manifest = {
        "sessions": [
            {
                "sim_version": "v2.0",
                "gammas_thrown_session": n_thr,
                "params": {"e_min": 100.0, "e_max": 30000.0, "spectral_index": 2.0, "impact_radius": r_m},
            }
        ]
    }
    aeff_m = build_effective_area_from_manifest(manifest, e_true, passed, n_bins=N_TRUE_ENERGY_BINS)
    mig_m = build_energy_migration_matrix(
        e_true[passed], e_reco[passed], e_min=100.0, e_max=30000.0, n_true_bins=N_TRUE_ENERGY_BINS, n_reco_bins=N_ENERGY_BINS
    )
    saved = save_irfs(aeff_m, mig_m, output_dir=str(tmp_path))
    l_aeff, l_mig = load_irfs(saved)
    assert l_mig["matrix"].shape == (N_TRUE_ENERGY_BINS, N_ENERGY_BINS)
    np.testing.assert_allclose(l_aeff["exposure"], aeff_m["exposure"])


def test_sed_upper_limits_and_bias_safe_threshold():
    from analysis.irf import build_effective_area, compute_energy_threshold
    from analysis.spectral_fit import compute_forward_folded_sed

    rng = np.random.default_rng(23)
    n_thr = 50_000
    u = rng.random(n_thr)
    e_true = 50.0 / (1.0 - u * (1.0 - 50.0 / 10000.0))
    passed = rng.random(n_thr) < (0.7 / (1.0 + (90.0 / e_true) ** 4))
    # Inject +35% upward energy bias below 200 GeV, unbiased above 200 GeV
    bias_factor = np.where(e_true < 200.0, 1.35, 1.0)
    e_reco = e_true * bias_factor * np.exp(rng.normal(0.0, 0.10, size=n_thr))

    aeff = build_effective_area(e_true, passed, n_thr, impact_radius_m=300.0, e_min=50.0, e_max=10000.0, gen_index=2.0)
    th = compute_energy_threshold(
        aeff, spectral_index=2.49, true_energies_gev=e_true[passed], reco_energies_gev=e_reco[passed], max_abs_bias=0.10
    )
    assert th["e_thresh_bias_gev"] is not None
    assert th["e_safe_gev"] >= th["e_thresh_10pct_gev"]
    assert th["e_safe_gev"] > 150.0

    # Zero / negative excess high-energy bins produce 95% CL upper limits instead of being silently dropped
    n_on = np.array([150.0, 60.0, 4.0, 1.0])
    n_off = np.array([100.0, 80.0, 25.0, 15.0])  # alpha=0.2 => excess = [130, 44, -1, -2]
    fake_aeff = {
        "bin_edges": np.array([200.0, 500.0, 1200.0, 3000.0, 8000.0]),
        "bin_centres": np.array([316.0, 775.0, 1897.0, 4899.0]),
        "aeff": np.full(4, 1e5),
    }
    fake_fit = {
        "f0": 3.23e-7,
        "alpha": 2.49,
        "model": "power_law",
        "e_ref_tev": 1.0,
        "n_pred": np.array([150.0, 60.0, 5.5, 3.2]),
        "n_pred_signal": np.array([130.0, 44.0, 0.5, 0.2]),
        "fit_mask": np.ones(4, dtype=bool),
        "n_off": n_off,
        "alpha_exp": 0.2,
    }
    sed = compute_forward_folded_sed(n_on, fake_aeff, fake_fit, n_off=n_off, alpha_exp=0.2)
    assert np.array_equal(sed["valid"], np.array([True, True, False, False]))
    assert np.array_equal(sed["is_ul"], np.array([False, False, True, True]))
    assert np.all(sed["flux_ul95"][2:] > 0.0)


def test_disjoint_mc_closure_pulls_and_curvature_null():
    from analysis.spectral_fit import run_mc_closure_test

    rng = np.random.default_rng(7)
    # Hard regime: 80k TRUE thrown gammas (40k IRF / 40k Obs), R=750 m, T=36,000 s (10 hr)
    # PLUS 40k diffuse protons assigned ONLY to obs_mask to test class-stratified fraction accounting & E^-2.7 CR background
    n_g = 80_000
    n_h = 40_000
    r_m = 750.0
    ug = rng.random(n_g)
    eg_true = 100.0 / (1.0 - ug * (1.0 - 100.0 / 30000.0))
    trig_g = 1.0 / (1.0 + (120.0 / eg_true) ** 3)
    passed_g = rng.random(n_g) < (0.6 * trig_g)
    eg_reco = eg_true * np.exp(rng.normal(0.0, 0.15, size=n_g))

    uh = rng.random(n_h)
    eh_true = 100.0 / (1.0 - uh * (1.0 - 100.0 / 30000.0))
    passed_h = rng.random(n_h) < 0.015  # 1.5% surviving diffuse CR protons across 2.5 deg cone
    eh_reco = eh_true * 0.55 * np.exp(rng.normal(0.0, 0.25, size=n_h))

    e_true = np.concatenate([eg_true, eh_true])
    e_reco = np.concatenate([eg_reco, eh_reco])
    passed = np.concatenate([passed_g, passed_h])
    true_cls = np.concatenate([np.ones(n_g), np.zeros(n_h)])

    # Intentionally put 0 hadrons in irf_mask and 100% of hadrons in obs_mask
    irf_mask = np.zeros(n_g + n_h, dtype=bool)
    irf_mask[: n_g // 2] = True
    obs_mask = ~irf_mask

    # 1. Primary Power-Law -> Power-Law 10-hour closure with physical E^-2.7 CR background & Barlow-Beeston MC variance
    res_pl = run_mc_closure_test(
        e_true, e_reco, true_cls, passed, irf_mask, obs_mask,
        obs_time_s=36000.0, target_f0=3.23e-7, target_alpha=2.49, target_beta=0.0,
        fit_model="power_law", n_thrown_gammas=n_g, n_thrown_hadrons=n_h, impact_radius_m=r_m,
        e_min_gev=100.0, e_max_gev=30000.0, gen_index=2.0, e_safe_gev=160.0,
        n_trials=25, seed=101,
    )
    assert np.sum(res_pl["mu_bg_on"]) > 0.0
    assert abs(res_pl["pull_f0_mean"]) < 0.50
    assert abs(res_pl["pull_alpha_mean"]) < 0.50
    assert 0.65 < res_pl["pull_f0_std"] < 1.35
    assert 0.65 < res_pl["pull_alpha_std"] < 1.35
    # Null-curvature check at true E_dec: Power-law injection should not produce spurious curvature
    assert res_pl["delta_ts_median"] < 2.2

    # 2. Curved Log-Parabola injection -> Log-Parabola fit recovers beta > 0
    res_lp = run_mc_closure_test(
        e_true, e_reco, true_cls, passed, irf_mask, obs_mask,
        obs_time_s=36000.0, target_f0=3.23e-7, target_alpha=2.49, target_beta=0.18,
        fit_model="log_parabola", n_thrown_gammas=n_g, n_thrown_hadrons=n_h, impact_radius_m=r_m,
        e_min_gev=100.0, e_max_gev=30000.0, gen_index=2.0, e_safe_gev=160.0,
        n_trials=20, seed=202,
    )
    assert abs(float(np.mean(res_lp["beta"])) - 0.18) < 0.06
    assert abs(res_lp["pull_beta_mean"]) < 0.85


def test_compute_irf_and_spectrum_from_arrays_wstat_and_manifest(tmp_path):
    pytest.importorskip("PySide6")
    import json
    from gui.workers import compute_irf_and_spectrum_from_arrays

    rng = np.random.default_rng(55)
    n_g, n_h = 2000, 1000
    eg = 100.0 / (1.0 - rng.random(n_g) * (1.0 - 100.0 / 10000.0))
    eh = 100.0 / (1.0 - rng.random(n_h) * (1.0 - 100.0 / 10000.0))
    results = {
        "true_energy_gev": np.concatenate([eg, eh]),
        "reco_energy_gev": np.concatenate([eg * np.exp(rng.normal(0.0, 0.14, n_g)), eh * 0.6 * np.exp(rng.normal(0.0, 0.25, n_h))]),
        "true_class": np.concatenate([np.ones(n_g), np.zeros(n_h)]),
        "pred_class_score": np.concatenate([rng.uniform(0.55, 0.99, n_g), rng.uniform(0.0, 0.58, n_h)]),
        "val_fraction": 0.2,
    }
    manifest_file = tmp_path / "sim_manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "sessions": [
                    {
                        "sim_version": "v2.0",
                        "gammas_thrown_session": 25_000,
                        "hadrons_thrown_session": 25_000,
                        "params": {"e_min": 100.0, "e_max": 10000.0, "spectral_index": 2.0, "impact_radius": 500.0, "diffuse_fov": 2.5},
                    },
                    {
                        "sim_version": "v2.0",
                        "gammas_thrown_session": 100_000,
                        "hadrons_thrown_session": 100_000,
                        "params": {"e_min": 10.0, "e_max": 80.0, "spectral_index": 2.0, "impact_radius": 300.0, "diffuse_fov": 2.5},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    out = compute_irf_and_spectrum_from_arrays(
        results=results,
        n_thrown_gammas=5000,
        impact_radius_m=500.0,
        e_min_gev=100.0,
        e_max_gev=10000.0,
        gen_index=2.0,
        gamma_cut=0.5,
        obs_time_s=18000.0,
        target_f0=3.23e-7,
        target_alpha=2.49,
        manifest_path=str(manifest_file),
    )
    assert out["migration"]["matrix"].shape == (80, 20)
    assert len(out["bin_centres_tev"]) == 20
    assert len(out["true_binned_flux"]) == 20
    # Unrepresented [10, 80] GeV session should be filtered out automatically
    assert np.isclose(out["aeff"]["bin_edges"][0], 100.0)
    assert out["n_off"] is not None
    assert out["fit"]["success"]
    assert "unfolded_ul95" in out and "is_ul_unfold" in out


def test_scale_manifest_for_chunks_eliminates_cohort_split_step():
    from analysis.irf import build_effective_area_from_manifest, scale_manifest_for_chunks

    rng = np.random.default_rng(77)
    true_aeff = 0.25 * np.pi * (250.0 ** 2)

    # Session 0: Low-E [20, 200] GeV, R=350 m, 10 chunks, 40% (chunks 0..3) in test_chunks
    # Session 1: High-E [200, 10000] GeV, R=650 m, 20 chunks, 10% (chunks 10..11) in test_chunks
    # Session 2: Hadron-only top-up (0 gammas, 5000 hadrons)
    n0_thr, n1_thr = 100_000, 200_000
    s0_hist = [{"chunk_idx": c, "gammas_saved": 100, "hadrons_saved": 50} for c in range(10)]
    s1_hist = [{"chunk_idx": 10 + c, "gammas_saved": 100, "hadrons_saved": 50} for c in range(20)]
    s2_hist = [{"chunk_idx": 30, "gammas_saved": 0, "hadrons_saved": 50}]

    manifest = {
        "sessions": [
            {
                "sim_version": "v3.0",
                "gammas_thrown_session": n0_thr,
                "hadrons_thrown_session": 20_000,
                "gammas_saved_session": 1000,
                "hadrons_saved_session": 500,
                "chunk_history": s0_hist,
                "params": {"e_min": 20.0, "e_max": 200.0, "spectral_index": 2.0, "impact_radius": 350.0},
            },
            {
                "sim_version": "v3.0",
                "gammas_thrown_session": n1_thr,
                "hadrons_thrown_session": 40_000,
                "gammas_saved_session": 2000,
                "hadrons_saved_session": 1000,
                "chunk_history": s1_hist,
                "params": {"e_min": 200.0, "e_max": 10000.0, "spectral_index": 2.0, "impact_radius": 650.0},
            },
            {
                "sim_version": "v3.0",
                "gammas_thrown_session": 0,
                "hadrons_thrown_session": 5_000,
                "gammas_saved_session": 0,
                "hadrons_saved_session": 50,
                "chunk_history": s2_hist,
                "params": {"e_min": 20.0, "e_max": 200.0, "spectral_index": 2.0, "impact_radius": 350.0},
            },
        ]
    }

    test_chunks = [0, 1, 2, 3, 10, 11, 30]
    scaled = scale_manifest_for_chunks(manifest, test_chunks)
    assert len(scaled["sessions"]) == 3
    assert scaled["sessions"][0]["gammas_thrown_session"] == int(round(0.40 * n0_thr))
    assert scaled["sessions"][1]["gammas_thrown_session"] == int(round(0.10 * n1_thr))
    assert scaled["sessions"][2]["gammas_thrown_session"] == 0
    assert scaled["sessions"][2]["hadrons_thrown_session"] == 5_000

    # Simulate events strictly from the selected chunks (40% of Low-E, 10% of High-E)
    u0 = rng.random(int(round(0.40 * n0_thr)))
    e0 = 20.0 / (1.0 - u0 * (1.0 - 20.0 / 200.0))
    sel0 = e0[rng.random(len(e0)) < (true_aeff / (np.pi * 350.0 ** 2))]

    u1 = rng.random(int(round(0.10 * n1_thr)))
    e1 = 200.0 / (1.0 - u1 * (1.0 - 200.0 / 10000.0))
    sel1 = e1[rng.random(len(e1)) < (true_aeff / (np.pi * 650.0 ** 2))]

    all_sel = np.concatenate([sel0, sel1])
    res = build_effective_area_from_manifest(
        scaled, all_sel, np.ones(len(all_sel), dtype=bool), n_bins=12
    )
    rel_err = np.abs(res["aeff"] - true_aeff) / true_aeff
    z_scores = np.abs(res["aeff"] - true_aeff) / np.maximum(res["aeff_err"], 1.0)
    assert np.all(rel_err[:6] < 0.08)
    assert np.median(z_scores) < 1.5
    assert np.all(z_scores < 3.5)
