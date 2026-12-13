"""
Instrument Response Functions (IRFs) for the AirCherenkov pipeline.

Builds two key IRFs from Monte Carlo gamma-ray simulations:
  1. Effective Area  A_eff(E_true)
  2. Energy Migration Matrix  M(E_reco | E_true)

These are the bridge between the astrophysical source spectrum and the
counts measured by our GNN reconstruction chain.  They are consumed by
the forward-folding spectral fitter in `spectral_fit.py`.

Usage
-----
    python -m analysis.irf --test-data data/crab_test --model data/spatiotemporal_gnn.pt
"""

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import re

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import torch



# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# These MUST match the values used in `generate_training_data.py`.
DEFAULT_IMPACT_RADIUS_M = 350.0         # metres
DEFAULT_E_MIN_GEV = 80.0
DEFAULT_E_MAX_GEV = 30_000.0
DEFAULT_GEN_INDEX = 2.0                 # E^{-alpha} generation spectrum
N_ENERGY_BINS = 20                      # default reconstructed log10(E / GeV) bins
N_TRUE_ENERGY_BINS = 80                 # fine true-energy bins for spectrum-independent forward folding


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _thrown_spectrum_weight(e_min, e_max, alpha, n_thrown, n_bins: int = N_ENERGY_BINS):
    """
    Analytically compute the number of events thrown per log-energy bin.

    For a differential generation spectrum  dN/dE ∝ E^{-alpha}  sampled
    uniformly from a CDF between *e_min* and *e_max*, the expected number
    of events in a bin [E_lo, E_hi] is:

        n_bin = n_thrown * (E_hi^{1-α} - E_lo^{1-α}) / (E_max^{1-α} - E_min^{1-α})

    Returns an array of shape ``(len(bin_edges) - 1,)``.
    """
    def _primitive(E):
        if np.isclose(alpha, 1.0):
            return np.log(E)
        return E ** (1.0 - alpha) / (1.0 - alpha)

    nb = int(n_bins)
    bin_edges = np.logspace(np.log10(e_min), np.log10(e_max), nb + 1)
    normalisation = _primitive(e_max) - _primitive(e_min)
    counts = n_thrown * (_primitive(bin_edges[1:]) - _primitive(bin_edges[:-1])) / normalisation
    return bin_edges, counts


def _gamma_classification_cut(pred_class, threshold=0.5):
    """Apply a simple gamma/hadron classification cut."""
    return pred_class >= threshold


# ---------------------------------------------------------------------------
# Core IRF builders
# ---------------------------------------------------------------------------

def build_effective_area(
    true_energies_gev,
    passed_cut,
    n_thrown_total,
    impact_radius_m=DEFAULT_IMPACT_RADIUS_M,
    e_min=DEFAULT_E_MIN_GEV,
    e_max=DEFAULT_E_MAX_GEV,
    gen_index=DEFAULT_GEN_INDEX,
    *,
    n_bins: int = N_ENERGY_BINS,
):
    """
    Compute the differential effective area A_eff(E_true).

    Parameters
    ----------
    true_energies_gev : array
        True energies (GeV) of gamma events that triggered.
    passed_cut : array of bool
        Which of the triggered gammas passed the classification cut.
    n_thrown_total : int
        Total number of gamma showers originally thrown (before trigger).
    impact_radius_m : float
        Radius of the thrown area (metres).
    e_min, e_max : float
        Energy boundaries of the thrown spectrum (GeV).
    gen_index : float
        Spectral index of the thrown E^{-alpha} generation spectrum.
    n_bins : int
        Number of logarithmic true-energy bins.
    """
    thrown_area = float(np.pi * impact_radius_m ** 2)  # m²
    bin_edges, n_simulated = _thrown_spectrum_weight(
        e_min, e_max, gen_index, n_thrown_total, n_bins=n_bins
    )
    bin_centres = np.sqrt(bin_edges[:-1] * bin_edges[1:])  # geometric mean

    true_e = np.asarray(true_energies_gev, dtype=np.float64)
    mask = np.asarray(passed_cut, dtype=bool)
    selected_energies = true_e[mask]
    n_selected, _ = np.histogram(selected_energies, bins=bin_edges)

    exposure = n_simulated / max(thrown_area, 1e-30)
    safe_denom = np.where(n_simulated > 0, n_simulated, 1.0)
    efficiency = np.where(n_simulated > 0, n_selected / safe_denom, 0.0)
    aeff = thrown_area * efficiency

    # Binomial variance k * (1 - k / N_sim) when k <= N_sim, falling back to Poisson k
    binom_factor = np.clip(1.0 - n_selected / safe_denom, 0.0, 1.0)
    aeff_err = np.where(
        n_simulated > 0,
        thrown_area * np.sqrt(n_selected.astype(np.float64) * np.where(n_selected <= n_simulated, binom_factor, 1.0)) / safe_denom,
        0.0,
    )

    return {
        'bin_edges': bin_edges,
        'bin_centres': bin_centres,
        'aeff': aeff,
        'aeff_err': aeff_err,
        'n_selected': n_selected,
        'n_simulated': n_simulated,
        'exposure': exposure,
        'thrown_area_m2': thrown_area,
    }


def build_effective_area_from_manifest(
    manifest_or_path,
    true_energies_gev,
    passed_cut,
    *,
    n_bins: int = N_ENERGY_BINS,
    e_min: float | None = None,
    e_max: float | None = None,
    allow_mixed_versions: bool = True,
):
    """Compute multi-session / multi-radius differential effective area A_eff(E_true).

    For each energy bin [E_lo, E_hi], sums differential thrown exposure across all
    overlapping simulation sessions in ``sim_manifest.json``:

        exposure(b) = sum_s N_thrown_s(b) / (pi * R_s^2)
        A_eff(b)    = N_selected(b) / exposure(b)
    """
    if isinstance(manifest_or_path, dict):
        manifest = manifest_or_path
    else:
        p = str(manifest_or_path)
        if os.path.isdir(p):
            cand = os.path.join(p, "sim_manifest.json")
            if not os.path.isfile(cand):
                cand = os.path.join(p, "raw", "sim_manifest.json")
            p = cand
        with open(p, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)

    sessions = manifest.get("sessions") or []
    if not sessions:
        raise ValueError("sim_manifest.json contains no sessions")

    versions = {str(s.get("sim_version") or "") for s in sessions if s.get("sim_version")}
    if not allow_mixed_versions and len(versions) > 1:
        raise ValueError(f"Mixed simulation versions in manifest: {sorted(versions)}")

    parsed_sessions = []
    for s in sessions:
        params = s.get("params") or {}
        s_emin = float(params.get("e_min", 100.0))
        s_emax = float(params.get("e_max", 30000.0))
        s_alpha = float(params.get("spectral_index", DEFAULT_GEN_INDEX))
        s_r = float(params.get("impact_radius", 750.0))
        s_n = int(s.get("gammas_thrown_session", 0))
        if s_n > 0 and s_emax > s_emin and s_r > 0:
            parsed_sessions.append((s_emin, s_emax, s_alpha, s_r, s_n))

    if not parsed_sessions:
        raise ValueError("No valid sessions with gammas_thrown_session > 0 found in manifest")

    glob_emin = float(e_min) if e_min is not None else min(s[0] for s in parsed_sessions)
    glob_emax = float(e_max) if e_max is not None else max(s[1] for s in parsed_sessions)
    bin_edges = np.logspace(np.log10(glob_emin), np.log10(glob_emax), int(n_bins) + 1)
    bin_centres = np.sqrt(bin_edges[:-1] * bin_edges[1:])

    def _prim(E, alpha):
        if np.isclose(alpha, 1.0):
            return np.log(E)
        return (E ** (1.0 - alpha)) / (1.0 - alpha)

    exposure = np.zeros(len(bin_centres), dtype=np.float64)
    n_simulated = np.zeros(len(bin_centres), dtype=np.float64)
    for s_emin, s_emax, s_alpha, s_r, s_n in parsed_sessions:
        area_s = np.pi * (s_r ** 2)
        norm_s = _prim(s_emax, s_alpha) - _prim(s_emin, s_alpha)
        for b in range(len(bin_centres)):
            lo = max(bin_edges[b], s_emin)
            hi = min(bin_edges[b + 1], s_emax)
            if hi > lo:
                n_bin_s = s_n * (_prim(hi, s_alpha) - _prim(lo, s_alpha)) / norm_s
                n_simulated[b] += n_bin_s
                exposure[b] += n_bin_s / area_s

    true_e = np.asarray(true_energies_gev, dtype=np.float64)
    mask = np.asarray(passed_cut, dtype=bool)
    n_selected, _ = np.histogram(true_e[mask], bins=bin_edges)

    valid = exposure > 0
    aeff = np.zeros_like(exposure)
    aeff_err = np.zeros_like(exposure)
    binom_factor = np.clip(1.0 - n_selected / np.maximum(n_simulated, 1.0), 0.0, 1.0)
    aeff[valid] = n_selected[valid] / exposure[valid]
    aeff_err[valid] = np.sqrt(n_selected[valid].astype(np.float64) * binom_factor[valid]) / exposure[valid]
    max_thrown_area = float(max(np.pi * (s[3] ** 2) for s in parsed_sessions))

    return {
        "bin_edges": bin_edges,
        "bin_centres": bin_centres,
        "aeff": aeff,
        "aeff_err": aeff_err,
        "n_selected": n_selected,
        "n_simulated": n_simulated,
        "exposure": exposure,
        "thrown_area_m2": max_thrown_area,
        "versions": sorted(versions),
    }


def _load_manifest_dict(manifest_or_path) -> dict:
    """Load a sim_manifest.json dict from a dict, file path, or dataset directory."""
    if isinstance(manifest_or_path, dict):
        return manifest_or_path
    p = str(manifest_or_path)
    if os.path.isdir(p):
        cand = os.path.join(p, "sim_manifest.json")
        if not os.path.isfile(cand):
            cand = os.path.join(p, "raw", "sim_manifest.json")
        p = cand
    with open(p, "r", encoding="utf-8") as mf:
        return json.load(mf)


def scale_manifest_for_chunks(manifest_or_path, chunk_ids) -> dict:
    """Scale each session's thrown counts proportionally to the subset of chunks in ``chunk_ids``."""
    manifest = _load_manifest_dict(manifest_or_path)
    cset = {int(c) for c in (chunk_ids or ())}
    if not cset:
        return dict(manifest)

    new_sessions = []
    for s in manifest.get("sessions") or []:
        hist = s.get("chunk_history") or []
        if not hist:
            new_sessions.append(dict(s))
            continue

        g_tot = int(s.get("gammas_saved_session", 0)) or sum(
            int(ch.get("gammas_saved", 0)) for ch in hist
        )
        h_tot = int(s.get("hadrons_saved_session", 0)) or sum(
            int(ch.get("hadrons_saved", 0)) for ch in hist
        )
        sub_hist = [ch for ch in hist if int(ch.get("chunk_idx", -1)) in cset]
        g_sub = sum(int(ch.get("gammas_saved", 0)) for ch in sub_hist)
        h_sub = sum(int(ch.get("hadrons_saved", 0)) for ch in sub_hist)

        g_thr_orig = int(s.get("gammas_thrown_session", 0))
        h_thr_orig = int(s.get("hadrons_thrown_session", 0))
        g_thr = (
            int(round(g_thr_orig * (g_sub / g_tot)))
            if (g_tot > 0 and g_sub > 0 and g_thr_orig > 0)
            else 0
        )
        h_thr = (
            int(round(h_thr_orig * (h_sub / h_tot)))
            if (h_tot > 0 and h_sub > 0 and h_thr_orig > 0)
            else 0
        )
        if g_thr > 0 or h_thr > 0:
            new_sessions.append(
                {
                    **s,
                    "gammas_thrown_session": g_thr,
                    "hadrons_thrown_session": h_thr,
                    "gammas_saved_session": g_sub,
                    "hadrons_saved_session": h_sub,
                    "chunk_history": sub_hist,
                }
            )
    return {**manifest, "sessions": new_sessions}


def _extract_chunk_geom_rows(raw_file: str) -> dict:
    """Extract geometric stereo & pointing metadata for events matching CherenkovDataset."""
    from analysis.dataset import _get_worker_geometry
    from recon.ml_stereo import extract_stereo_features

    cam, telescopes, _, _, _, trigger = _get_worker_geometry()
    m_chunk = re.search(r"(\d+)\.pt$", os.path.basename(raw_file))
    chunk_id_int = int(m_chunk.group(1)) if m_chunk is not None else -1

    sim_data = torch.load(raw_file, map_location="cpu", weights_only=False)
    rows = {
        "reco_zen": [],
        "reco_azi": [],
        "reco_core_x_m": [],
        "reco_core_y_m": [],
        "pnt_zen": [],
        "pnt_azi": [],
        "true_zen": [],
        "true_azi": [],
        "true_core_x_m": [],
        "true_core_y_m": [],
        "energy_gev": [],
        "label": [],
        "wobble_dir": [],
        "chunk_id": [],
    }
    if not isinstance(sim_data, list):
        return rows

    for evt in sim_data:
        traces_all = np.asarray(evt["fadc_traces"], dtype=np.float32)
        gains_all = np.asarray(evt["gain_flags"], dtype=np.float32)
        zen_deg = float(evt.get("zenith_deg", 30.0))
        azi_deg = float(evt.get("azimuth_deg", 0.0))
        ac_coupled = bool(evt.get("ac_coupled", False))

        stereo_vec, restored_traces, dp_results, hillas_results = extract_stereo_features(
            traces_all,
            telescopes,
            cam,
            pointing_zenith_deg=zen_deg,
            pointing_azimuth_deg=azi_deg,
            gain_flags=gains_all,
            include_extended=True,
            return_intermediates=True,
            ac_coupled=ac_coupled,
        )
        if stereo_vec[56] < 0.5:
            continue

        n_valid_tels = 0
        for tel_idx in range(len(restored_traces)):
            dp = dp_results[tel_idx]
            h = hillas_results[tel_idx]
            n_clean_pix = int(np.count_nonzero(dp.mask))
            clean_charge = float(np.sum(dp.charges[dp.mask])) if n_clean_pix > 0 else 0.0
            if n_clean_pix < 3 or clean_charge < 35.0:
                continue
            img_sum = np.sum(restored_traces[tel_idx], axis=1)
            is_trig_hw, _ = trigger.evaluate(img_sum, dp.arrival_times_ns)
            if not is_trig_hw and clean_charge < 60.0:
                continue
            if h is None or h.size < 35.0:
                continue
            n_valid_tels += 1

        if n_valid_tels < 2:
            continue

        rows["reco_zen"].append(float(stereo_vec[59]))
        rows["reco_azi"].append(float(stereo_vec[60]))
        rows["reco_core_x_m"].append(float(stereo_vec[57]))
        rows["reco_core_y_m"].append(float(stereo_vec[58]))
        rows["pnt_zen"].append(zen_deg)
        rows["pnt_azi"].append(azi_deg)
        rows["true_zen"].append(float(evt.get("true_zenith_deg", zen_deg)))
        rows["true_azi"].append(float(evt.get("true_azimuth_deg", azi_deg)))
        rows["true_core_x_m"].append(float(evt.get("impact_x", 0.0)))
        rows["true_core_y_m"].append(float(evt.get("impact_y", 0.0)))
        rows["energy_gev"].append(float(evt["energy"]))
        rows["label"].append(int(evt["label"]))
        rows["wobble_dir"].append(str(evt.get("wobble_dir") or "N"))
        rows["chunk_id"].append(chunk_id_int)

    return rows


def extract_dataset_geometric_sky(dataset_root: str, max_workers: int = 8) -> dict:
    """Compute and cache 1-to-1 geometric stereo sky coordinates aligned with CherenkovDataset."""
    from gui.skymap import reconstruct_sky_offsets_for_events

    raw_dir = os.path.join(dataset_root, "raw")
    if not os.path.isdir(raw_dir):
        return {}
    raw_names = sorted(
        f for f in os.listdir(raw_dir)
        if os.path.isfile(os.path.join(raw_dir, f)) and f.endswith(".pt")
    )
    if not raw_names:
        return {}
    raw_paths = [os.path.join(raw_dir, f) for f in raw_names]

    fp_items = []
    for name, path in zip(raw_names, raw_paths):
        st = os.stat(path)
        fp_items.append([name, int(st.st_mtime_ns), int(st.st_size)])
    fp_hash = hashlib.sha256(json.dumps(fp_items).encode("utf-8")).hexdigest()

    proc_dir = os.path.join(dataset_root, "processed")
    os.makedirs(proc_dir, exist_ok=True)
    cache_path = os.path.join(proc_dir, "geom_sky_cache.npz")

    if os.path.isfile(cache_path):
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                if str(cached["fingerprint"].item()) == fp_hash:
                    out = {k: cached[k] for k in cached.files if k != "fingerprint"}
                    out["wobble_offset_deg"] = float(out["wobble_offset_deg"].item())
                    out["directions_estimated"] = False
                    return out
        except Exception:
            pass

    if len(raw_paths) >= 2:
        n_workers = min(max_workers, max(1, (os.cpu_count() or 2) - 1), len(raw_paths))
        try:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=multiprocessing.get_context("spawn"),
            ) as pool:
                chunk_rows = list(pool.map(_extract_chunk_geom_rows, raw_paths))
        except Exception:
            chunk_rows = [_extract_chunk_geom_rows(rf) for rf in raw_paths]
    else:
        chunk_rows = [_extract_chunk_geom_rows(raw_paths[0])]

    merged = {k: [] for k in chunk_rows[0]}
    for cr in chunk_rows:
        for k, vals in cr.items():
            merged[k].extend(vals)

    n = len(merged["reco_zen"])
    reco_zen = np.asarray(merged["reco_zen"], dtype=np.float64)
    reco_azi = np.asarray(merged["reco_azi"], dtype=np.float64)
    true_zen = np.asarray(merged["true_zen"], dtype=np.float64)
    true_azi = np.asarray(merged["true_azi"], dtype=np.float64)

    dz = reco_zen - true_zen
    da = ((reco_azi - true_azi + 180.0) % 360.0 - 180.0) * np.sin(np.radians(true_zen))
    th2_deg2 = dz * dz + da * da

    light_events = [
        {
            "zenith_deg": pz,
            "azimuth_deg": pa,
            "true_zenith_deg": tz,
            "true_azimuth_deg": ta,
            "label": lb,
            "wobble_dir": wd,
        }
        for pz, pa, tz, ta, lb, wd in zip(
            merged["pnt_zen"],
            merged["pnt_azi"],
            merged["true_zen"],
            merged["true_azi"],
            merged["label"],
            merged["wobble_dir"],
        )
    ]
    sky = reconstruct_sky_offsets_for_events(light_events, reco_zen, reco_azi)

    out_arrays = {
        "sky_dx_deg": np.asarray(sky["sky_dx_deg"], dtype=np.float64),
        "sky_dy_deg": np.asarray(sky["sky_dy_deg"], dtype=np.float64),
        "cam_dx_deg": np.asarray(sky["cam_dx_deg"], dtype=np.float64),
        "cam_dy_deg": np.asarray(sky["cam_dy_deg"], dtype=np.float64),
        "wob_x_deg": np.asarray(sky["wob_x_deg"], dtype=np.float64),
        "wob_y_deg": np.asarray(sky["wob_y_deg"], dtype=np.float64),
        "th2_deg2": th2_deg2,
        "reco_zen_deg": reco_zen,
        "reco_azi_deg": reco_azi,
        "true_zen_deg": true_zen,
        "true_azi_deg": true_azi,
        "reco_core_x_m": np.asarray(merged["reco_core_x_m"], dtype=np.float64),
        "reco_core_y_m": np.asarray(merged["reco_core_y_m"], dtype=np.float64),
        "true_core_x_m": np.asarray(merged["true_core_x_m"], dtype=np.float64),
        "true_core_y_m": np.asarray(merged["true_core_y_m"], dtype=np.float64),
        "energy_gev": np.asarray(merged["energy_gev"], dtype=np.float64),
        "label": np.asarray(merged["label"], dtype=np.int64),
        "chunk_id": np.asarray(merged["chunk_id"], dtype=np.int64),
        "stereo_valid": np.ones(n, dtype=bool),
        "wobble_offset_deg": np.asarray(float(sky["wobble_offset_deg"]), dtype=np.float64),
    }

    np.savez(cache_path, fingerprint=np.asarray(fp_hash), **out_arrays)
    out = dict(out_arrays)
    out["wobble_offset_deg"] = float(sky["wobble_offset_deg"])
    out["directions_estimated"] = False
    return out


def compute_energy_threshold(
    aeff_dict: dict,
    spectral_index: float = 2.49,
    *,
    true_energies_gev=None,
    reco_energies_gev=None,
    max_abs_bias: float = 0.10,
) -> dict:
    """Compute standard IACT energy thresholds & safe fit threshold:
    1. Peak of differential trigger/detection rate A_eff(E) * E^(-spectral_index)
    2. First bin centre reaching 10% of peak effective area
    3. Lowest reconstructed/true energy bin above which |median((E_reco - E_true)/E_true)| <= max_abs_bias
       (when paired true_energies_gev and reco_energies_gev are provided), yielding
       e_safe_gev = max(e_thresh_10pct_gev, e_thresh_bias_gev).
    """
    centres = np.asarray(aeff_dict["bin_centres"], dtype=np.float64)
    aeff = np.asarray(aeff_dict["aeff"], dtype=np.float64)
    if len(centres) == 0 or np.max(aeff) <= 0:
        return {
            "e_thresh_peak_rate_gev": None,
            "e_thresh_10pct_gev": None,
            "e_thresh_bias_gev": None,
            "e_safe_gev": None,
            "peak_aeff_m2": 0.0,
        }

    diff_rate = aeff * (centres ** (-float(spectral_index)))
    peak_rate_idx = int(np.argmax(diff_rate))
    e_peak_rate = float(centres[peak_rate_idx])

    peak_aeff = float(np.max(aeff))
    above_10 = np.where(aeff >= 0.10 * peak_aeff)[0]
    e_10pct = float(centres[above_10[0]]) if len(above_10) > 0 else None

    e_bias = None
    if true_energies_gev is not None and reco_energies_gev is not None:
        te = np.asarray(true_energies_gev, dtype=np.float64)
        re = np.asarray(reco_energies_gev, dtype=np.float64)
        if len(te) == len(re) and len(te) >= 20:
            b_edges = np.logspace(
                np.log10(float(aeff_dict["bin_edges"][0])),
                np.log10(float(aeff_dict["bin_edges"][-1])),
                min(max(N_ENERGY_BINS, 12), 24) + 1,
            )
            b_centres = np.sqrt(b_edges[:-1] * b_edges[1:])
            # Evaluate relative bias vs E_reco bins (the space where fit_mask is applied)
            idx = np.digitize(re, b_edges) - 1
            for k in range(len(b_centres)):
                in_k = idx == k
                if int(np.sum(in_k)) < 10:
                    continue
                med_bias = float(np.median((re[in_k] - te[in_k]) / np.maximum(te[in_k], 1e-12)))
                if abs(med_bias) <= float(max_abs_bias):
                    e_bias = float(b_centres[k])
                    break

    cands = [x for x in (e_10pct, e_bias) if x is not None]
    e_safe = float(max(cands)) if cands else None

    return {
        "e_thresh_peak_rate_gev": e_peak_rate,
        "e_thresh_10pct_gev": e_10pct,
        "e_thresh_bias_gev": e_bias,
        "e_safe_gev": e_safe,
        "peak_aeff_m2": peak_aeff,
    }


def build_energy_migration_matrix(
    true_energies_gev,
    reco_energies_gev,
    e_min=DEFAULT_E_MIN_GEV,
    e_max=DEFAULT_E_MAX_GEV,
    *,
    n_true_bins: int = N_ENERGY_BINS,
    n_reco_bins: int = N_ENERGY_BINS,
    true_bin_edges=None,
    reco_bin_edges=None,
):
    """
    Build the energy migration matrix M(E_reco | E_true) of shape ``(N_true, N_reco)``.

    Using ``n_true_bins > n_reco_bins`` (e.g. ``80 x 20``) makes forward-folding
    insensitive to the spectral-index mismatch between the MC generation spectrum
    and steeper/curved astrophysical target spectra.
    """
    t_edges = (
        np.asarray(true_bin_edges, dtype=np.float64)
        if true_bin_edges is not None
        else np.logspace(np.log10(e_min), np.log10(e_max), int(n_true_bins) + 1)
    )
    r_edges = (
        np.asarray(reco_bin_edges, dtype=np.float64)
        if reco_bin_edges is not None
        else np.logspace(np.log10(e_min), np.log10(e_max), int(n_reco_bins) + 1)
    )
    t_centres = np.sqrt(t_edges[:-1] * t_edges[1:])
    r_centres = np.sqrt(r_edges[:-1] * r_edges[1:])

    te = np.asarray(true_energies_gev, dtype=np.float64)
    re = np.asarray(reco_energies_gev, dtype=np.float64)

    raw_counts, _, _ = np.histogram2d(te, re, bins=[t_edges, r_edges])

    # Row-normalise by ALL selected true events in each true-energy bin (including
    # events whose E_reco scattered outside [r_edges[0], r_edges[-1]]) so threshold efficiency is preserved.
    true_counts, _ = np.histogram(te, bins=t_edges)
    row_sums = true_counts[:, None].astype(np.float64)
    safe_sums = np.where(row_sums > 0, row_sums, 1.0)
    matrix = np.where(row_sums > 0, raw_counts / safe_sums, 0.0)

    return {
        'matrix': matrix,
        'raw_counts': raw_counts,
        'true_counts': true_counts,
        'bin_edges': r_edges,
        'bin_centres': r_centres,
        'reco_bin_edges': r_edges,
        'reco_bin_centres': r_centres,
        'true_bin_edges': t_edges,
        'true_bin_centres': t_centres,
    }


# ---------------------------------------------------------------------------
# GNN inference helper
# ---------------------------------------------------------------------------

def run_gnn_inference(test_data_root, model_path, batch_size=128):
    """
    Run the trained SpatiotemporalGNN on the test dataset and return
    arrays of true/reconstructed energies and classification scores.

    Returns
    -------
    dict with keys:
        true_energy_gev  – (N,) array
        reco_energy_gev  – (N,) array
        true_class       – (N,) array  (1 = gamma, 0 = hadron)
        pred_class_score – (N,) array  (sigmoid output, 0–1)
    """
    from recon.gnn import SpatiotemporalGNN
    from analysis.dataset import CherenkovDataset
    from torch_geometric.loader import DataLoader

    dataset = CherenkovDataset(root=test_data_root)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SpatiotemporalGNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    true_e, pred_e, true_c, pred_c = [], [], [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            c_out, e_out = model(batch.x, batch.edge_index, batch.batch)
            true_e.extend(batch.y_energy.cpu().numpy())
            pred_e.extend(e_out.view(-1).cpu().numpy())
            true_c.extend(batch.y_class.cpu().numpy())
            pred_c.extend(torch.sigmoid(c_out).view(-1).cpu().numpy())

    true_e = np.array(true_e)  # log10(E / GeV)
    pred_e = np.array(pred_e)

    return {
        'true_energy_gev': 10.0 ** true_e,
        'reco_energy_gev': 10.0 ** pred_e,
        'true_class': np.array(true_c),
        'pred_class_score': np.array(pred_c),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_irfs(aeff_result, migration_result, output_path='data/irfs.png'):
    """Generate publication-quality IRF diagnostic plots."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # --- Effective Area ---
    ax = axes[0]
    bc = aeff_result['bin_centres'] / 1000.0  # GeV -> TeV
    ax.errorbar(bc, aeff_result['aeff'], yerr=aeff_result['aeff_err'],
                fmt='o-', color='dodgerblue', capsize=4, markersize=5, lw=2,
                label='AirCherenkov GNN')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'True Energy [TeV]', fontsize=13)
    ax.set_ylabel(r'Effective Area [m$^2$]', fontsize=13)
    ax.set_title('Effective Area vs True Energy', fontsize=14)
    ax.axhline(y=1e5, color='gray', ls='--', alpha=0.4, label=r'VERITAS benchmark ($10^5$ m$^2$)')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, which='both')
    ax.set_ylim(bottom=1e2)

    # --- Migration Matrix ---
    ax = axes[1]
    re_tev = np.asarray(migration_result.get('reco_bin_edges', migration_result['bin_edges'])) / 1000.0
    te_tev = np.asarray(migration_result.get('true_bin_edges', aeff_result['bin_edges'])) / 1000.0
    im = ax.pcolormesh(re_tev, te_tev, migration_result['matrix'],
                       cmap='inferno', norm=LogNorm(vmin=1e-3, vmax=1.0))
    e_diag_lo = max(re_tev[0], te_tev[0])
    e_diag_hi = min(re_tev[-1], te_tev[-1])
    ax.plot([e_diag_lo, e_diag_hi], [e_diag_lo, e_diag_hi], 'w--', lw=1.5, alpha=0.7)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'Reconstructed Energy [TeV]', fontsize=13)
    ax.set_ylabel(r'True Energy [TeV]', fontsize=13)
    ax.set_title(r'Energy Migration Matrix $P(E_{\rm reco}\,|\,E_{\rm true})$', fontsize=14)
    fig.colorbar(im, ax=ax, label='Probability')

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    print(f"Saved IRF plots to {output_path}")
    return fig


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------

def save_irfs(aeff_result, migration_result, output_dir='data'):
    """Save IRFs to disk as .npz for later use by spectral_fit.py."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, 'irfs.npz')
    thrown_area_m2 = float(aeff_result.get('thrown_area_m2', 0.0))
    exposure = np.asarray(
        aeff_result.get(
            'exposure',
            np.asarray(aeff_result['n_simulated'], dtype=np.float64) / max(thrown_area_m2, 1.0),
        ),
        dtype=np.float64,
    )
    r_edges = np.asarray(migration_result.get('reco_bin_edges', migration_result['bin_edges']))
    r_centres = np.asarray(migration_result.get('reco_bin_centres', migration_result['bin_centres']))
    t_edges = np.asarray(migration_result.get('true_bin_edges', aeff_result['bin_edges']))
    t_centres = np.asarray(migration_result.get('true_bin_centres', aeff_result['bin_centres']))
    np.savez(
        path,
        # Effective area
        aeff_bin_edges=aeff_result['bin_edges'],
        aeff_bin_centres=aeff_result['bin_centres'],
        aeff=aeff_result['aeff'],
        aeff_err=aeff_result['aeff_err'],
        n_selected=aeff_result['n_selected'],
        n_simulated=aeff_result['n_simulated'],
        aeff_exposure=exposure,
        thrown_area_m2=thrown_area_m2,
        # Migration matrix
        migration_matrix=migration_result['matrix'],
        migration_raw_counts=migration_result['raw_counts'],
        migration_bin_edges=r_edges,
        migration_bin_centres=r_centres,
        migration_true_bin_edges=t_edges,
        migration_true_bin_centres=t_centres,
    )
    print(f"Saved IRFs to {path}")
    return path


def load_irfs(path='data/irfs.npz'):
    """Load previously saved IRFs."""
    data = np.load(path)
    thrown_area_m2 = float(data['thrown_area_m2']) if 'thrown_area_m2' in data else 0.0
    aeff_result = {
        'bin_edges': data['aeff_bin_edges'],
        'bin_centres': data['aeff_bin_centres'],
        'aeff': data['aeff'],
        'aeff_err': data['aeff_err'],
        'n_selected': data['n_selected'],
        'n_simulated': data['n_simulated'],
        'thrown_area_m2': thrown_area_m2,
    }
    if 'aeff_exposure' in data:
        aeff_result['exposure'] = data['aeff_exposure']
    r_edges = data['migration_bin_edges']
    r_centres = data['migration_bin_centres']
    t_edges = data['migration_true_bin_edges'] if 'migration_true_bin_edges' in data else data['aeff_bin_edges']
    t_centres = data['migration_true_bin_centres'] if 'migration_true_bin_centres' in data else data['aeff_bin_centres']
    migration_result = {
        'matrix': data['migration_matrix'],
        'raw_counts': data['migration_raw_counts'],
        'bin_edges': r_edges,
        'bin_centres': r_centres,
        'reco_bin_edges': r_edges,
        'reco_bin_centres': r_centres,
        'true_bin_edges': t_edges,
        'true_bin_centres': t_centres,
    }
    return aeff_result, migration_result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--test-data', default='data/crab_test',
                        help='Root directory of the processed test dataset')
    parser.add_argument('--model', default='data/spatiotemporal_gnn.pt',
                        help='Path to trained SpatiotemporalGNN weights')
    parser.add_argument('--n-thrown-gammas', type=int, default=10_000,
                        help='Total number of gamma showers originally thrown')
    parser.add_argument('--impact-radius', type=float, default=DEFAULT_IMPACT_RADIUS_M)
    parser.add_argument('--e-min', type=float, default=DEFAULT_E_MIN_GEV)
    parser.add_argument('--e-max', type=float, default=DEFAULT_E_MAX_GEV)
    parser.add_argument('--gen-index', type=float, default=DEFAULT_GEN_INDEX)
    parser.add_argument('--gamma-cut', type=float, default=0.5,
                        help='Classification threshold for gamma selection')
    parser.add_argument('--output-dir', default='data')
    args = parser.parse_args()

    # 1. Run GNN inference
    print("Running GNN inference on test data...")
    results = run_gnn_inference(args.test_data, args.model)

    # 2. Apply gamma classification cut
    gamma_mask = results['true_class'] == 1.0
    gamma_true_e = results['true_energy_gev'][gamma_mask]
    gamma_reco_e = results['reco_energy_gev'][gamma_mask]
    gamma_score = results['pred_class_score'][gamma_mask]
    passed_cut = _gamma_classification_cut(gamma_score, threshold=args.gamma_cut)

    print(f"  Gamma events in test set:     {gamma_mask.sum()}")
    print(f"  Passed classification cut:    {passed_cut.sum()}")

    # 3. Build rectangular (80 x 20) IRFs for spectrum-independent forward folding
    aeff = build_effective_area(
        gamma_true_e, passed_cut, args.n_thrown_gammas,
        impact_radius_m=args.impact_radius,
        e_min=args.e_min, e_max=args.e_max, gen_index=args.gen_index,
        n_bins=N_TRUE_ENERGY_BINS,
    )
    migration = build_energy_migration_matrix(
        gamma_true_e[passed_cut], gamma_reco_e[passed_cut],
        e_min=args.e_min, e_max=args.e_max,
        n_true_bins=N_TRUE_ENERGY_BINS, n_reco_bins=N_ENERGY_BINS,
    )

    # 4. Save & plot
    save_irfs(aeff, migration, output_dir=args.output_dir)
    plot_irfs(aeff, migration, output_path=os.path.join(args.output_dir, 'irfs.png'))

    # 5. Print summary
    peak_aeff = np.max(aeff['aeff'])
    peak_e = aeff['bin_centres'][np.argmax(aeff['aeff'])] / 1000.0
    print(f"\n  Peak effective area: {peak_aeff:.0f} m² at {peak_e:.2f} TeV")


if __name__ == '__main__':
    main()
