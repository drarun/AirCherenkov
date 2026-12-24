"""
run_phase4_closure.py -- Leak-free Phase 4 evaluation, IRFs, 50-trial MC closure,
and Crab Sky Map / SED for the v3.0 AirCherenkov dataset using a unified
pure theta-squared point-source selection benchmarked against Madhavan (2013).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from analysis.dataset import CherenkovDataset
from analysis.irf import (
    N_ENERGY_BINS,
    N_TRUE_ENERGY_BINS,
    build_effective_area_from_manifest,
    build_energy_migration_matrix,
    compute_energy_threshold,
    extract_dataset_geometric_sky,
    save_irfs,
    scale_manifest_for_chunks,
)
from analysis.spectral_fit import (
    CRAB_F0_VERITAS,
    CRAB_INDEX_VERITAS,
    CR_PROTON_I0_TEV,
    CR_PROTON_INDEX,
    _session_exposure_weights,
    _stratified_class_split,
    compute_forward_folded_sed,
    fit_spectrum,
    power_law_flux,
    run_mc_closure_test,
)
from gui.skymap import compute_skymap_and_significance
from recon.energy_calibration import EnergyCalibrator
from recon.gnn import SpatiotemporalGNN


# VERITAS 4-telescope lookup-table baseline (Madhavan 2013, Section 4.9.1 & Fig. 4.18)
VERITAS_BASELINE_E_TEV = np.array([0.16, 0.25, 0.50, 1.00, 2.50, 6.00, 15.00], dtype=np.float64)
VERITAS_BASELINE_RES_PCT = np.array([32.0, 25.0, 20.0, 17.0, 16.0, 16.5, 17.5], dtype=np.float64)
VERITAS_BASELINE_BIAS_PCT = np.array([+12.0, +3.0, -2.0, -1.0, +2.0, +4.0, +5.0], dtype=np.float64)


def _baseline_7bin_edges_gev() -> np.ndarray:
    mids = np.sqrt(VERITAS_BASELINE_E_TEV[:-1] * VERITAS_BASELINE_E_TEV[1:]) * 1000.0
    return np.concatenate([[100.0], mids, [30000.0]])


def _git_provenance() -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": "unknown", "git_dirty": True}


def _run_gnn_on_indices(dataset, indices, model, calibrator, device, batch_size=48):
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False)
    te_l, pe_l, tc_l, pc_l, sig_l = [], [], [], [], []
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for b in loader:
            b = b.to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                c_out, e_out, logvar_out = model(
                    b.x, b.edge_index, b.batch, return_uncertainty=True
                )
            te_l.append(b.y_energy.view(-1).cpu().numpy())
            pe_l.append(e_out.view(-1).float().cpu().numpy())
            tc_l.append(b.y_class.view(-1).cpu().numpy())
            pc_l.append(torch.sigmoid(c_out).view(-1).float().cpu().numpy())
            sig_l.append(
                np.exp(0.5 * np.clip(logvar_out.view(-1).float().cpu().numpy(), -10.0, 4.0))
            )

    te_log = np.concatenate(te_l).astype(np.float64)
    pe_raw_log = np.concatenate(pe_l).astype(np.float64)
    pe_cal_log = (
        np.asarray(calibrator.predict(pe_raw_log), dtype=np.float64)
        if calibrator is not None and getattr(calibrator, "is_fitted", False)
        else pe_raw_log
    )
    return {
        "true_e_log": te_log,
        "reco_e_raw_log": pe_raw_log,
        "true_e_gev": 10.0 ** te_log,
        "reco_e_gev": 10.0 ** pe_cal_log,
        "true_class": np.concatenate(tc_l).astype(np.float64),
        "pred_score": np.concatenate(pc_l).astype(np.float64),
        "pred_sigma": np.concatenate(sig_l).astype(np.float64),
    }


def _compute_7bin_metrics(true_e, reco_e, th2_deg2, core_err_m, mask, n_boot=200):
    te = true_e[mask]
    re = reco_e[mask]
    th2 = th2_deg2[mask]
    ce = core_err_m[mask]
    rng = np.random.default_rng(42)

    def _summarize(sel):
        n_sel = int(np.sum(sel))
        if n_sel < 5:
            return {
                "n": n_sel,
                "res68": None,
                "res68_err": None,
                "bias": None,
                "bias_err": None,
                "theta68_deg": None,
                "core_rms_m": None,
            }
        ferr = (re[sel] - te[sel]) / np.clip(te[sel], 1e-6, None)
        res68 = 0.5 * (float(np.percentile(ferr, 84)) - float(np.percentile(ferr, 16)))
        bias = float(np.median(ferr))

        idx_b = rng.integers(0, n_sel, size=(n_boot, n_sel))
        samples = ferr[idx_b]
        res_b = 0.5 * (np.percentile(samples, 84, axis=1) - np.percentile(samples, 16, axis=1))
        bias_b = np.median(samples, axis=1)

        th_ok = th2[sel]
        th_ok = th_ok[np.isfinite(th_ok) & (th_ok < 25.0)]
        th68 = float(np.sqrt(np.percentile(th_ok, 68))) if len(th_ok) >= 5 else None
        c_ok = ce[sel]
        c_ok = c_ok[np.isfinite(c_ok)]
        c_rms = float(np.sqrt(np.mean(c_ok ** 2))) if len(c_ok) >= 5 else None
        return {
            "n": n_sel,
            "res68": res68,
            "res68_err": float(np.std(res_b)),
            "bias": bias,
            "bias_err": float(np.std(bias_b)),
            "theta68_deg": th68,
            "core_rms_m": c_rms,
        }

    edges_gev = _baseline_7bin_edges_gev()
    overall_all = _summarize(np.ones(len(te), dtype=bool))
    overall_100 = _summarize((te >= edges_gev[0]) & (te <= edges_gev[-1]))

    bands = []
    for i in range(len(VERITAS_BASELINE_E_TEV)):
        e_lo, e_hi = float(edges_gev[i]), float(edges_gev[i + 1])
        bm = (te >= e_lo) & (te < e_hi if i < len(VERITAS_BASELINE_E_TEV) - 1 else te <= e_hi)
        s = _summarize(bm)
        s["e_center_tev"] = float(VERITAS_BASELINE_E_TEV[i])
        s["e_lo_tev"] = round(e_lo / 1000.0, 4)
        s["e_hi_tev"] = round(e_hi / 1000.0, 4)
        s["veritas_res_pct"] = float(VERITAS_BASELINE_RES_PCT[i])
        s["veritas_bias_pct"] = float(VERITAS_BASELINE_BIAS_PCT[i])
        bands.append(s)
    return {
        "overall": overall_all,
        "overall_ge_100gev": overall_100,
        "bands": bands,
    }


def _plot_performance_theta2(out_path, tc, pc, tau_star, auc, m_ps, theta_cut_deg):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    th2_cut = theta_cut_deg ** 2
    ps_lbl = rf"AirCherenkov v3.0 ($\theta^2 \leq {th2_cut:.4f}\,\mathrm{{deg}}^2$)"
    vb_lbl = "VERITAS Lookup-Table Baseline (Madhavan 2013)"

    # Panel A: ROC
    ax = axes[0, 0]
    fpr, tpr, thr = roc_curve(tc, pc)
    ax.plot(fpr, tpr, color="dodgerblue", lw=2.2, label=f"SpatiotemporalGNN v3 (AUC = {auc:.4f})")
    idx_star = int(np.argmin(np.abs(thr - tau_star)))
    ax.scatter([fpr[idx_star]], [tpr[idx_star]], color="crimson", s=70, zorder=5,
               label=rf"Cal-opt $\tau^* = {tau_star:.2f}$ (TPR={tpr[idx_star]:.2f}, FPR={fpr[idx_star]:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate (Hadron Leakage)")
    ax.set_ylabel("True Positive Rate (Gamma Efficiency)")
    ax.set_title("Held-Out Test ROC Curve")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)

    valid_b = [b for b in m_ps["bands"] if b["res68"] is not None]
    e_c = np.array([b["e_center_tev"] for b in valid_b])
    r_v3 = np.array([b["res68"] * 100.0 for b in valid_b])
    r_err = np.array([b["res68_err"] * 100.0 for b in valid_b])
    b_v3 = np.array([b["bias"] * 100.0 for b in valid_b])
    b_err = np.array([b["bias_err"] * 100.0 for b in valid_b])
    th_v3 = np.array([b["theta68_deg"] for b in valid_b])

    # Panel B: 68% Energy Resolution vs Madhavan (2013)
    ax = axes[0, 1]
    ax.errorbar(e_c, r_v3, yerr=r_err, fmt="o-", color="dodgerblue", capsize=3.5, markersize=6, lw=2.2, label=ps_lbl)
    ax.plot(VERITAS_BASELINE_E_TEV, VERITAS_BASELINE_RES_PCT, "s--", color="dimgray", markersize=5.5, lw=1.8, label=vb_lbl)
    ax.set_xscale("log")
    ax.set_xlabel("True Energy [TeV]")
    ax.set_ylabel(r"68% Energy Resolution $\sigma_{68}$ [%]")
    ax.set_title("Energy Resolution: AirCherenkov v3.0 vs. VERITAS Baseline")
    ax.set_ylim(0, max(float(np.max(r_v3 + r_err)), float(np.max(VERITAS_BASELINE_RES_PCT))) * 1.18)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)

    # Panel C: Median Energy Bias vs Madhavan (2013)
    ax = axes[1, 0]
    ax.errorbar(e_c, b_v3, yerr=b_err, fmt="o-", color="dodgerblue", capsize=3.5, markersize=6, lw=2.2, label=ps_lbl)
    ax.plot(VERITAS_BASELINE_E_TEV, VERITAS_BASELINE_BIAS_PCT, "s--", color="dimgray", markersize=5.5, lw=1.8, label=vb_lbl)
    ax.axhline(0.0, color="k", ls="-", lw=0.9, alpha=0.5)
    ax.axhspan(-10.0, 10.0, color="gray", alpha=0.10, label=r"$\pm 10\%$ bias band")
    ax.set_xscale("log")
    ax.set_xlabel("True Energy [TeV]")
    ax.set_ylabel("Median Energy Bias [%]")
    ax.set_title("Energy Bias: AirCherenkov v3.0 vs. VERITAS Baseline")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)

    # Panel D: Angular Resolution
    ax = axes[1, 1]
    ax.plot(e_c, th_v3, "o-", color="dodgerblue", markersize=6, lw=2.2, label=ps_lbl)
    ax.axhline(theta_cut_deg, color="crimson", ls=":", lw=1.6, label=rf"Point-source $\theta_{{\rm cut}} = {theta_cut_deg:.2f}^\circ$")
    ax.set_xscale("log")
    ax.set_xlabel("True Energy [TeV]")
    ax.set_ylabel(r"68% Angular Resolution $\theta_{68}$ [deg]")
    ax.set_title("Point-Source Geometric Stereo PSF vs. True Energy")
    ax.set_ylim(0, theta_cut_deg * 1.25)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)

    fig.suptitle(
        r"AirCherenkov v3.0 Point-Source Performance ($\theta^2 \leq 0.0256\,\mathrm{deg}^2$, 30° Zenith, 0.5° Wobble)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _plot_irfs_3stage(out_path, aeff_trig, aeff_gnn, aeff_psf, th_info, migration):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    ax = axes[0]
    for res, lbl, col, fmt in [
        (aeff_trig, "Stereo + Cleaning", "slategray", "^--"),
        (aeff_gnn, r"GNN $\tau^*$", "dodgerblue", "o-"),
        (aeff_psf, r"GNN $\tau^*$ + $\theta \leq 0.16^\circ$", "crimson", "s-"),
    ]:
        pos = res["aeff"] > 0
        ax.errorbar(
            res["bin_centres"][pos] / 1000.0,
            res["aeff"][pos],
            yerr=res["aeff_err"][pos],
            fmt=fmt,
            color=col,
            capsize=3,
            markersize=4,
            lw=1.8,
            label=lbl,
        )
    if th_info.get("e_safe_gev"):
        ax.axvline(th_info["e_safe_gev"] / 1000.0, color="darkorange", ls="-.", lw=1.8,
                   label=f"Safe threshold ({th_info['e_safe_gev']:.0f} GeV)")
    ax.axhline(1e5, color="gray", ls=":", alpha=0.6, label=r"$10^5\,$m$^2$ VERITAS scale")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("True Energy [TeV]", fontsize=12)
    ax.set_ylabel(r"Effective Area [m$^2$]", fontsize=12)
    ax.set_title(r"v3.0 Multi-Session Effective Area $A_{\rm eff}(E_{\rm true})$", fontsize=13)
    ax.set_ylim(bottom=1e2)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1]
    re_tev = np.asarray(migration["reco_bin_edges"]) / 1000.0
    te_tev = np.asarray(migration["true_bin_edges"]) / 1000.0
    im = ax.pcolormesh(re_tev, te_tev, migration["matrix"], cmap="inferno", norm=LogNorm(vmin=1e-3, vmax=1.0))
    d_lo = max(re_tev[0], te_tev[0])
    d_hi = min(re_tev[-1], te_tev[-1])
    ax.plot([d_lo, d_hi], [d_lo, d_hi], "w--", lw=1.5, alpha=0.75)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Reconstructed Energy [TeV]", fontsize=12)
    ax.set_ylabel("True Energy [TeV]", fontsize=12)
    ax.set_title(r"Energy Migration Matrix $M(E_{\rm reco}\,|\,E_{\rm true})$ (80×20)", fontsize=13)
    fig.colorbar(im, ax=ax, label="Migration Probability")

    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _plot_closure_pulls(out_path, cl_pl, cl_lp, target_f0, target_alpha, target_beta):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    f0_scaled = cl_pl["f0"] * 1e7
    ax.hist(f0_scaled, bins=14, color="dodgerblue", alpha=0.75, edgecolor="white")
    ax.axvline(target_f0 * 1e7, color="crimson", lw=2, ls="--", label=f"Injected: {target_f0*1e7:.2f}")
    ax.axvline(float(np.mean(f0_scaled)), color="navy", lw=2, label=f"Mean: {np.mean(f0_scaled):.2f}")
    ax.set_xlabel(r"$F_0\,[10^{-7}\,\mathrm{m}^{-2}\,\mathrm{s}^{-1}\,\mathrm{TeV}^{-1}]$")
    ax.set_ylabel("Trials")
    ax.set_title("Power-Law Flux Normalization Recovery")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.hist(cl_pl["alpha"], bins=14, color="seagreen", alpha=0.75, edgecolor="white")
    ax.axvline(target_alpha, color="crimson", lw=2, ls="--", label=f"Injected: {target_alpha:.2f}")
    ax.axvline(float(np.mean(cl_pl["alpha"])), color="darkgreen", lw=2, label=f"Mean: {np.mean(cl_pl['alpha']):.3f}")
    ax.set_xlabel(r"Spectral Index $\alpha$")
    ax.set_ylabel("Trials")
    ax.set_title("Power-Law Spectral Index Recovery")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    p_f0 = (cl_pl["f0"] - target_f0) / np.where(cl_pl["f0_err"] > 0, cl_pl["f0_err"], np.nan)
    p_al = (cl_pl["alpha"] - target_alpha) / np.where(cl_pl["alpha_err"] > 0, cl_pl["alpha_err"], np.nan)
    bins_p = np.linspace(-3.5, 3.5, 15)
    ax.hist(p_f0[np.isfinite(p_f0)], bins=bins_p, density=True, alpha=0.55, color="dodgerblue",
            label=rf"$F_0$ pull ($\mu={cl_pl['pull_f0_mean']:+.2f}, \sigma={cl_pl['pull_f0_std']:.2f}$)")
    ax.hist(p_al[np.isfinite(p_al)], bins=bins_p, density=True, alpha=0.55, color="seagreen",
            label=rf"$\alpha$ pull ($\mu={cl_pl['pull_alpha_mean']:+.2f}, \sigma={cl_pl['pull_alpha_std']:.2f}$)")
    gx = np.linspace(-3.5, 3.5, 200)
    ax.plot(gx, np.exp(-0.5 * gx ** 2) / np.sqrt(2 * np.pi), "k--", lw=1.6, label=r"$\mathcal{N}(0, 1)$")
    ax.set_xlabel("Normalized Pull")
    ax.set_ylabel("Density")
    ax.set_title("Disjoint Barlow-Beeston Closure Pulls (50 Trials)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.hist(cl_lp["beta"], bins=14, color="darkorange", alpha=0.75, edgecolor="white")
    ax.axvline(target_beta, color="crimson", lw=2, ls="--", label=f"Injected β = {target_beta:.2f}")
    ax.axvline(float(np.mean(cl_lp["beta"])), color="saddlebrown", lw=2, label=f"Mean β = {np.mean(cl_lp['beta']):.3f}")
    ax.set_xlabel(r"Curvature Parameter $\beta$")
    ax.set_ylabel("Trials")
    ax.set_title("Log-Parabola Curvature Closure Recovery")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.suptitle("v3.0 Leak-Free Poisson MC Closure Verification", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _plot_crab_sed(out_path, fit, sed, aeff, migration, n_on, n_off, alpha_exp):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    r_edges_tev = np.asarray(migration["reco_bin_edges"]) / 1000.0
    r_centres_tev = np.asarray(migration["reco_bin_centres"]) / 1000.0

    ax = axes[0]
    pos = n_on > 0
    ax.errorbar(r_centres_tev[pos], n_on[pos], yerr=np.sqrt(np.clip(n_on[pos], 1.0, None)),
                fmt="ko", capsize=3, markersize=4.5, label="Mock ON counts (10 h)")
    bg_est = alpha_exp * n_off
    ax.step(r_edges_tev, np.append(bg_est, bg_est[-1]), where="post", color="slategray", ls=":", lw=1.6,
            label=r"Scaled OFF ($\alpha N_{\rm off}$)")
    n_pred = fit["n_pred"]
    ax.step(r_edges_tev, np.append(n_pred, n_pred[-1]), where="post", color="crimson", lw=2.0,
            label="Forward-folded best fit")
    if fit.get("e_min_fit_gev"):
        ax.axvline(fit["e_min_fit_gev"] / 1000.0, color="darkorange", ls="-.", lw=1.4,
                   label=f"Fit threshold ({fit['e_min_fit_gev']:.0f} GeV)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Reconstructed Energy [TeV]", fontsize=12)
    ax.set_ylabel("Counts", fontsize=12)
    ax.set_title("10-Hour Crab ON/OFF Forward-Folded Counts", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1]
    e_plot = np.logspace(np.log10(r_edges_tev[0]), np.log10(r_edges_tev[-1]), 200)
    e2_true = (e_plot ** 2) * power_law_flux(e_plot, CRAB_F0_VERITAS, CRAB_INDEX_VERITAS)
    e2_fit = (e_plot ** 2) * power_law_flux(e_plot, fit["f0"], fit["alpha"], e_ref_tev=fit.get("e_ref_tev", 1.0))
    ax.plot(e_plot, e2_true, "k--", lw=1.8, alpha=0.8,
            label=rf"Injected Crab ($F_0={CRAB_F0_VERITAS:.2e}, \alpha={CRAB_INDEX_VERITAS:.2f}$)")
    ax.plot(e_plot, e2_fit, color="crimson", lw=2.0,
            label=rf"Best Fit ($F_0={fit['f0']:.2e}\pm{fit['f0_err']:.1e}, \alpha={fit['alpha']:.2f}\pm{fit['alpha_err']:.2f}$)")

    det = sed["valid"]
    is_ul = sed["is_ul"]
    if np.any(det):
        e2_pts = (r_centres_tev[det] ** 2) * sed["flux"][det]
        e2_err = (r_centres_tev[det] ** 2) * sed["flux_err"][det]
        ax.errorbar(r_centres_tev[det], e2_pts, yerr=e2_err, fmt="o", color="dodgerblue",
                    capsize=3, markersize=5, label="Unfolded SED points")
    if np.any(is_ul):
        e2_ul = (r_centres_tev[is_ul] ** 2) * sed["flux_ul95"][is_ul]
        ax.errorbar(r_centres_tev[is_ul], e2_ul, yerr=0.3 * e2_ul, uplims=True,
                    fmt="v", color="gray", markersize=5, label="95% CL upper limits")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Energy [TeV]", fontsize=12)
    ax.set_ylabel(r"$E^2 \, dN/dE$ [TeV m$^{-2}$ s$^{-1}$]", fontsize=12)
    ax.set_title("Crab Nebula Unfolded SED (10-Hour Closure Realization)", fontsize=13)
    ax.legend(fontsize=8.5)
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def _plot_crab_skymap(out_path, skymap):
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    edges = skymap["x_edges_deg"]
    extent = [edges[0], edges[-1], edges[0], edges[-1]]

    ax = axes[0, 0]
    im1 = ax.imshow(skymap["excess_map"], origin="lower", extent=extent, cmap="inferno")
    ax.scatter([0.0], [0.0], marker="+", color="cyan", s=110, lw=1.8, label="Crab (0, 0)")
    ax.set_xlabel(r"$\Delta \alpha \cos\delta$ [deg]")
    ax.set_ylabel(r"$\Delta \delta$ [deg]")
    ax.set_title(f"Excess Counts (ON={skymap['source_n_on']:.0f}, Excess={skymap['source_n_excess']:.1f})")
    ax.legend(loc="upper right", fontsize=9)
    fig.colorbar(im1, ax=ax, label="Excess counts")

    ax = axes[0, 1]
    im2 = ax.imshow(skymap["significance_map"], origin="lower", extent=extent, cmap="RdBu_r", vmin=-4.0,
                    vmax=max(6.0, float(np.max(skymap["significance_map"]))))
    ax.scatter([0.0], [0.0], marker="+", color="lime", s=110, lw=1.8, label=f"S = {skymap['source_significance_lima']:.1f}σ")
    ax.set_xlabel(r"$\Delta \alpha \cos\delta$ [deg]")
    ax.set_ylabel(r"$\Delta \delta$ [deg]")
    ax.set_title(f"Li & Ma Significance ({skymap['bg_method']} bg)")
    ax.legend(loc="upper right", fontsize=9)
    fig.colorbar(im2, ax=ax, label=r"Significance [$\sigma$]")

    ax = axes[1, 0]
    t2_c = skymap["theta2_centres_deg2"]
    t2_on = skymap["theta2_on_counts"]
    t2_off = skymap["theta2_off_scaled_counts"]
    ax.errorbar(t2_c, t2_on, yerr=np.sqrt(np.clip(t2_on, 1.0, None)), fmt="ko", markersize=4, label="ON counts")
    ax.step(skymap["theta2_edges_deg2"], np.append(t2_off, t2_off[-1]), where="post", color="crimson", lw=1.8,
            label="Scaled OFF background")
    ax.axvline(skymap["theta2_cut_deg2"], color="dodgerblue", ls="--", lw=1.6,
               label=rf"$\theta^2_{{\rm cut}} = {skymap['theta2_cut_deg2']:.4f}\,\mathrm{{deg}}^2$")
    ax.set_xlabel(r"$\theta^2$ [deg$^2$]")
    ax.set_ylabel("Counts / bin")
    ax.set_title(r"$\theta^2$ Point-Source Profile")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    sc = skymap["sig_hist_centres"]
    se = skymap["sig_hist_edges"]
    bw = float(se[1] - se[0])
    off_h = skymap["sig_hist_off_only"].astype(np.float64)
    off_tot = max(float(np.sum(off_h)) * bw, 1e-12)
    ax.bar(sc, off_h / off_tot, width=bw * 0.9, color="steelblue", alpha=0.75, label="Off-source pixels")
    gx = np.linspace(se[0], se[-1], 200)
    ax.plot(gx, np.exp(-0.5 * gx ** 2) / np.sqrt(2 * np.pi), "k--", lw=1.8, label=r"$\mathcal{N}(0, 1)$")
    ax.set_xlabel(r"Li & Ma Significance [$\sigma$]")
    ax.set_ylabel("Normalized Density")
    ax.set_title("1D Off-Source Significance Distribution")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.suptitle("AirCherenkov v3.0 5-Hour Crab Nebula Mock-Observation Sky Map", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/v3_crab_30deg")
    parser.add_argument("--model", default="data/v3_crab_30deg/spatiotemporal_gnn_v3.pt")
    parser.add_argument("--output-dir", default="data/v3_crab_30deg/phase4")
    parser.add_argument("--obs-time", type=float, default=36000.0)
    parser.add_argument("--theta-cut", type=float, default=0.16)
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--calibrator-tail-fix", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    prov = _git_provenance()
    print(f"[1/6] Provenance & Leak-Free Split Audit (commit={prov['git_commit']}, dirty={prov['git_dirty']})", flush=True)

    with open(os.path.join(args.root, "split_manifest.json"), "r", encoding="utf-8") as fh:
        sm = json.load(fh)
    tr_c, cal_c, te_c = set(sm["train_chunks"]), set(sm["cal_chunks"]), set(sm["test_chunks"])
    tr_i, cal_i, te_i = set(sm["train_indices"]), set(sm["cal_indices"]), set(sm["test_indices"])
    assert not (tr_c & cal_c) and not (tr_c & te_c) and not (cal_c & te_c), "Chunk splits overlap!"
    assert not (tr_i & cal_i) and not (tr_i & te_i) and not (cal_i & te_i), "Index splits overlap!"

    ds = CherenkovDataset(root=args.root)
    sky = extract_dataset_geometric_sky(args.root)
    assert len(sky["energy_gev"]) == len(ds), f"Sky length {len(sky['energy_gev'])} != dataset {len(ds)}"
    max_de = float(np.max(np.abs(np.log10(sky["energy_gev"]) - ds.y_energy.view(-1).numpy())))
    assert max_de < 1e-4, f"Dataset alignment mismatch max|d log10E|={max_de}"
    print(f"  Aligned {len(ds)} events (max |d log10E| = {max_de:.2e}); test={len(sm['test_indices'])} events.", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpatiotemporalGNN().to(device)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.eval()

    print("[2/6] Calibration-only cut optimization & theta^2-matched Stage-2 PCHIP fit...", flush=True)
    cal_idx = np.asarray(sm["cal_indices"], dtype=np.int64)
    cal_res = _run_gnn_on_indices(ds, cal_idx.tolist(), model, None, device)
    cal_g = cal_res["true_class"] == 1.0
    cal_h = cal_res["true_class"] == 0.0
    best_q, tau_star = -1.0, 0.50
    for tau in np.linspace(0.50, 0.97, 48):
        eg = float(np.mean(cal_res["pred_score"][cal_g] >= tau))
        eh = float(np.mean(cal_res["pred_score"][cal_h] >= tau))
        if eg < 0.65:
            continue
        q = eg / np.sqrt(max(eh, 2e-3))
        if q > best_q:
            best_q, tau_star = q, float(tau)
    eg_ref50 = float(np.mean(cal_res["pred_score"][cal_g] >= 0.50))
    eh_ref50 = float(np.mean(cal_res["pred_score"][cal_h] >= 0.50))

    cal_theta = np.sqrt(np.clip(sky["th2_deg2"][cal_idx], 0.0, None))
    cal_ps_mask = cal_g & (cal_res["pred_score"] >= tau_star) & (cal_theta <= args.theta_cut)
    fit_mask = cal_ps_mask if int(np.sum(cal_ps_mask)) >= 50 else cal_g
    if args.calibrator_tail_fix:
        calibrator = EnergyCalibrator(
            method="pchip",
            debias_endpoints=True,
            s2_upper_pct=99.5,
            tail_knot_min_events=15,
            linear_tail=True,
        )
    else:
        calibrator = EnergyCalibrator(method="pchip", debias_endpoints=True)
    calibrator.fit(cal_res["reco_e_raw_log"][fit_mask], cal_res["true_e_log"][fit_mask])
    theta2_cal_path = os.path.join(args.output_dir, "spatiotemporal_gnn_v3_theta2_calibrator.pt")
    torch.save(calibrator, theta2_cal_path)
    print(
        f"  Calibrated tau* = {tau_star:.2f} (Q={best_q:.2f}) | ref tau=0.50: eps_g={eg_ref50:.3f}, eps_h={eh_ref50:.3f} | "
        f"theta^2 calibrator fitted on {int(np.sum(fit_mask))} cal gammas",
        flush=True,
    )

    print("[3/6] Held-out Test inference & matched 7-bin Madhavan (2013) comparison...", flush=True)
    test_idx = np.asarray(sm["test_indices"], dtype=np.int64)
    test_res = _run_gnn_on_indices(ds, test_idx.tolist(), model, calibrator, device)
    te_gev = test_res["true_e_gev"]
    re_gev = test_res["reco_e_gev"]
    tc = test_res["true_class"]
    pc = test_res["pred_score"]
    th2_test = sky["th2_deg2"][test_idx]
    theta_test = np.sqrt(np.clip(th2_test, 0.0, None))
    core_err_test = np.hypot(
        sky["reco_core_x_m"][test_idx] - sky["true_core_x_m"][test_idx],
        sky["reco_core_y_m"][test_idx] - sky["true_core_y_m"][test_idx],
    )

    g_test = tc == 1.0
    h_test = tc == 0.0
    auc_test = float(roc_auc_score(tc, pc))
    eps_g_star = float(np.mean(pc[g_test] >= tau_star))
    eps_h_star = float(np.mean(pc[h_test] >= tau_star))
    q_test_star = eps_g_star / np.sqrt(max(eps_h_star, 2e-3))

    mask_ps = g_test & (pc >= tau_star) & (theta_test <= args.theta_cut)
    m_ps = _compute_7bin_metrics(te_gev, re_gev, th2_test, core_err_test, mask_ps)
    _plot_performance_theta2(
        os.path.join(args.output_dir, "v3_performance_theta2.png"),
        tc, pc, tau_star, auc_test, m_ps, args.theta_cut,
    )
    ov = m_ps["overall_ge_100gev"]
    print(
        f"  Test AUC={auc_test:.4f}, eps_g={eps_g_star:.3f}, eps_h={eps_h_star:.4f} | "
        f"Point-source theta^2<=0.0256 (>=100 GeV, N={ov['n']}): res68={ov['res68']*100:.2f}%, bias={ov['bias']*100:+.2f}%, theta68={ov['theta68_deg']:.3f} deg",
        flush=True,
    )

    print("[4/6] Multi-session v3.0 IRFs...", flush=True)
    manifest_test = scale_manifest_for_chunks(os.path.join(args.root, "raw", "sim_manifest.json"), sm["test_chunks"])
    g_true_e = te_gev[g_test]
    g_reco_e = re_gev[g_test]
    g_sel_gnn = pc[g_test] >= tau_star
    g_sel_psf = g_sel_gnn & (theta_test[g_test] <= args.theta_cut)

    aeff_trig = build_effective_area_from_manifest(manifest_test, g_true_e, np.ones_like(g_true_e, dtype=bool), n_bins=N_TRUE_ENERGY_BINS)
    aeff_gnn = build_effective_area_from_manifest(manifest_test, g_true_e, g_sel_gnn, n_bins=N_TRUE_ENERGY_BINS)
    aeff_psf = build_effective_area_from_manifest(manifest_test, g_true_e, g_sel_psf, n_bins=N_TRUE_ENERGY_BINS)
    th_info = compute_energy_threshold(
        aeff_psf, spectral_index=CRAB_INDEX_VERITAS, true_energies_gev=g_true_e[g_sel_psf], reco_energies_gev=g_reco_e[g_sel_psf]
    )
    mig_psf = build_energy_migration_matrix(
        g_true_e[g_sel_psf],
        g_reco_e[g_sel_psf],
        e_min=float(aeff_psf["bin_edges"][0]),
        e_max=float(aeff_psf["bin_edges"][-1]),
        true_bin_edges=aeff_psf["bin_edges"],
        n_reco_bins=N_ENERGY_BINS,
    )
    save_irfs(aeff_psf, mig_psf, output_dir=args.output_dir)
    _plot_irfs_3stage(os.path.join(args.output_dir, "v3_irfs.png"), aeff_trig, aeff_gnn, aeff_psf, th_info, mig_psf)
    print(f"  Peak A_eff (GNN+PSF)={np.max(aeff_psf['aeff']):,.0f} m^2 | e_safe={th_info['e_safe_gev']:.1f} GeV", flush=True)

    print(f"[5/6] Running {args.n_trials}-trial leak-free MC closure tests...", flush=True)
    passed_closure = np.where(g_test, (pc >= tau_star) & (theta_test <= args.theta_cut), pc >= tau_star)
    irf_m0, obs_m0 = _stratified_class_split(tc, te_gev, 0.5, np.random.default_rng(42))

    cl_pl = run_mc_closure_test(
        te_gev, re_gev, tc, passed_closure, irf_m0, obs_m0,
        obs_time_s=args.obs_time, target_f0=CRAB_F0_VERITAS, target_alpha=CRAB_INDEX_VERITAS, target_beta=0.0,
        fit_model="power_law", manifest=manifest_test, theta_cut_deg=args.theta_cut, alpha_exp=0.2,
        n_trials=args.n_trials, include_irf_variance=True, resample_splits_per_trial=True, seed=42,
    )
    cl_lp = run_mc_closure_test(
        te_gev, re_gev, tc, passed_closure, irf_m0, obs_m0,
        obs_time_s=args.obs_time, target_f0=CRAB_F0_VERITAS, target_alpha=CRAB_INDEX_VERITAS, target_beta=0.15,
        fit_model="log_parabola", manifest=manifest_test, theta_cut_deg=args.theta_cut, alpha_exp=0.2,
        n_trials=args.n_trials, include_irf_variance=True, resample_splits_per_trial=True, seed=142,
    )
    _plot_closure_pulls(os.path.join(args.output_dir, "v3_mc_closure_pulls.png"), cl_pl, cl_lp, CRAB_F0_VERITAS, CRAB_INDEX_VERITAS, 0.15)
    print(
        f"  PL Closure: <F0>={np.mean(cl_pl['f0']):.3e}, <alpha>={np.mean(cl_pl['alpha']):.3f}, "
        f"pull_F0=({cl_pl['pull_f0_mean']:+.2f}, {cl_pl['pull_f0_std']:.2f}), "
        f"pull_alpha=({cl_pl['pull_alpha_mean']:+.2f}, {cl_pl['pull_alpha_std']:.2f}), dTS_med={cl_pl['delta_ts_median']:.2f}",
        flush=True,
    )

    print("[6/6] Computing 10h Crab SED and 5h Crab Sky Map...", flush=True)
    rng_sed = np.random.default_rng(20261213)
    n_on_10h = rng_sed.poisson(np.clip(cl_pl["mu_signal"] + cl_pl["mu_bg_on"], 0.0, None)).astype(np.float64)
    n_off_10h = rng_sed.poisson(np.clip(cl_pl["mu_bg_on"] / 0.2, 0.0, None)).astype(np.float64)
    sed_fit = fit_spectrum(
        n_on_10h, cl_pl["aeff"], cl_pl["migration"], args.obs_time,
        f0_init=CRAB_F0_VERITAS, alpha_init=CRAB_INDEX_VERITAS, n_off=n_off_10h, alpha_exp=0.2,
        model="power_law", e_min_fit_gev=cl_pl["e_safe_gev"], include_irf_variance=True, min_mc_counts=5,
    )
    sed_pts = compute_forward_folded_sed(n_on_10h, cl_pl["aeff"], sed_fit, migration=cl_pl["migration"], n_off=n_off_10h, alpha_exp=0.2)
    _plot_crab_sed(os.path.join(args.output_dir, "v3_crab_sed.png"), sed_fit, sed_pts, cl_pl["aeff"], cl_pl["migration"], n_on_10h, n_off_10h, 0.2)

    sky_reflected_raw = compute_skymap_and_significance(
        sky["sky_dx_deg"][test_idx], sky["sky_dy_deg"][test_idx], tc, pc,
        gamma_cut=tau_star, theta_cut_deg=args.theta_cut, bg_method="reflected",
        wob_x_deg=sky["wob_x_deg"][test_idx], wob_y_deg=sky["wob_y_deg"][test_idx],
        wobble_offset_deg=sky["wobble_offset_deg"],
    )
    sky_ring_raw = compute_skymap_and_significance(
        sky["sky_dx_deg"][test_idx], sky["sky_dy_deg"][test_idx], tc, pc,
        gamma_cut=tau_star, theta_cut_deg=args.theta_cut, bg_method="ring",
        wob_x_deg=sky["wob_x_deg"][test_idx], wob_y_deg=sky["wob_y_deg"][test_idx],
        wobble_offset_deg=sky["wobble_offset_deg"],
    )

    t_sky = 18000.0
    obs_g = obs_m0 & g_test
    obs_h = obs_m0 & h_test
    obs_g_frac = float(np.sum(obs_g)) / max(float(np.sum(g_test)), 1.0)
    obs_h_frac = float(np.sum(obs_h)) / max(float(np.sum(h_test)), 1.0)

    exp_g_sky = _session_exposure_weights(te_gev[obs_g], manifest_test, 0, 20.0, 30000.0, 2.0, 650.0, obs_g_frac)
    flux_g_sky = power_law_flux(te_gev[obs_g] / 1000.0, CRAB_F0_VERITAS, CRAB_INDEX_VERITAS) / 1000.0
    w_g_sky = (t_sky * flux_g_sky) / exp_g_sky

    cam_dx_h = sky["cam_dx_deg"][test_idx][obs_h]
    cam_dy_h = sky["cam_dy_deg"][test_idx][obs_h]
    in_cam = np.hypot(cam_dx_h, cam_dy_h) <= 1.6
    omega_cam = 2.0 * np.pi * (1.0 - np.cos(np.radians(1.6)))
    he_sky = te_gev[obs_h][in_cam]
    exp_h_sr = np.zeros_like(he_sky)
    for s in manifest_test["sessions"]:
        sp = s.get("params") or {}
        s_emin = float(sp.get("hadron_e_min", sp.get("e_min", 40.0)))
        s_emax = float(sp.get("hadron_e_max", sp.get("e_max", 50000.0)))
        s_a = float(sp.get("hadron_spectral_index", sp.get("spectral_index", 2.0)))
        s_r = float(sp.get("impact_radius", 650.0))
        s_fov = float(sp.get("diffuse_fov", 2.5))
        s_nh = float(s.get("hadrons_thrown_session", 0)) * obs_h_frac
        if s_nh <= 0 or s_emax <= s_emin or s_r <= 0:
            continue
        area_s = np.pi * (s_r ** 2)
        om_s = 2.0 * np.pi * (1.0 - np.cos(np.radians(max(s_fov, 0.25))))
        c_s = s_nh * (1.0 - s_a) / (s_emax ** (1.0 - s_a) - s_emin ** (1.0 - s_a))
        in_s = (he_sky >= s_emin) & (he_sky <= s_emax)
        exp_h_sr[in_s] += (c_s * np.power(he_sky[in_s], -s_a)) / (area_s * om_s)
    cr_f = (CR_PROTON_I0_TEV * np.power(he_sky / 1000.0, -CR_PROTON_INDEX)) / 1000.0
    w_h_sky = np.where(exp_h_sr > 0, (t_sky * omega_cam * cr_f) / np.maximum(exp_h_sr, 1e-30), 0.0)

    rng_sky = np.random.default_rng(20261214)
    n_g_draw = rng_sky.poisson(np.clip(w_g_sky, 0.0, None))
    n_h_draw = rng_sky.poisson(np.clip(w_h_sky, 0.0, None))

    sx_l, sy_l, wx_l, wy_l, cls_l, sc_l = [], [], [], [], [], []
    for dx, dy, sc_v, cnt in zip(sky["sky_dx_deg"][test_idx][obs_g], sky["sky_dy_deg"][test_idx][obs_g], pc[obs_g], n_g_draw):
        if cnt <= 0:
            continue
        ang = rng_sky.uniform(0.0, 2.0 * np.pi, size=int(cnt))
        ca, sa = np.cos(ang), np.sin(ang)
        rx = dx * ca - dy * sa
        ry = dx * sa + dy * ca
        sx_l.append(rx); sy_l.append(ry)
        wx_l.append(rx); wy_l.append(ry + 0.5)
        cls_l.append(np.ones(int(cnt))); sc_l.append(np.full(int(cnt), sc_v))

    for cx, cy, sc_v, cnt in zip(cam_dx_h[in_cam], cam_dy_h[in_cam], pc[obs_h][in_cam], n_h_draw):
        if cnt <= 0:
            continue
        ang = rng_sky.uniform(0.0, 2.0 * np.pi, size=int(cnt))
        phi_w = rng_sky.uniform(0.0, 2.0 * np.pi, size=int(cnt))
        ca, sa = np.cos(ang), np.sin(ang)
        rcx = cx * ca - cy * sa
        rcy = cx * sa + cy * ca
        sx_l.append(rcx - 0.5 * np.sin(phi_w))
        sy_l.append(rcy - 0.5 * np.cos(phi_w))
        wx_l.append(rcx); wy_l.append(rcy)
        cls_l.append(np.zeros(int(cnt))); sc_l.append(np.full(int(cnt), sc_v))

    sky_mock_ring = compute_skymap_and_significance(
        np.concatenate(sx_l), np.concatenate(sy_l), np.concatenate(cls_l), np.concatenate(sc_l),
        gamma_cut=tau_star, theta_cut_deg=args.theta_cut, bg_method="ring",
        wob_x_deg=np.concatenate(wx_l), wob_y_deg=np.concatenate(wy_l), wobble_offset_deg=0.5,
    )
    sky_mock_refl = compute_skymap_and_significance(
        np.concatenate(sx_l), np.concatenate(sy_l), np.concatenate(cls_l), np.concatenate(sc_l),
        gamma_cut=tau_star, theta_cut_deg=args.theta_cut, bg_method="reflected",
        wob_x_deg=np.concatenate(wx_l), wob_y_deg=np.concatenate(wy_l), wobble_offset_deg=0.5,
    )
    _plot_crab_skymap(os.path.join(args.output_dir, "v3_crab_skymap.png"), sky_mock_ring)

    summary = {
        "provenance": prov,
        "splits": {
            "total_events": int(len(ds)),
            "train_events": int(len(sm["train_indices"])),
            "cal_events": int(len(sm["cal_indices"])),
            "test_events": int(len(sm["test_indices"])),
            "train_chunks": int(len(sm["train_chunks"])),
            "cal_chunks": int(len(sm["cal_chunks"])),
            "test_chunks": int(len(sm["test_chunks"])),
        },
        "cut_optimization": {
            "tau_star": tau_star,
            "theta_cut_deg": float(args.theta_cut),
            "theta2_cut_deg2": float(args.theta_cut ** 2),
            "cal_quality_factor": best_q,
            "cal_eps_gamma_at_0p50": eg_ref50,
            "cal_eps_hadron_at_0p50": eh_ref50,
            "cal_gammas_used_for_theta2_calibrator": int(np.sum(fit_mask)),
            "calibrator_tail_fix": bool(args.calibrator_tail_fix),
        },
        "test_performance": {
            "roc_auc": auc_test,
            "eps_gamma_tau_star": eps_g_star,
            "eps_hadron_tau_star": eps_h_star,
            "quality_factor_tau_star": q_test_star,
            "point_source_theta2": m_ps,
        },
        "irfs": {
            "peak_aeff_trig_m2": float(np.max(aeff_trig["aeff"])),
            "peak_aeff_gnn_m2": float(np.max(aeff_gnn["aeff"])),
            "peak_aeff_gnn_psf_m2": float(np.max(aeff_psf["aeff"])),
            "thresholds_gev": th_info,
        },
        "closure_50trials": {
            "power_law": {
                "target_f0": CRAB_F0_VERITAS,
                "target_alpha": CRAB_INDEX_VERITAS,
                "mean_f0": float(np.mean(cl_pl["f0"])),
                "mean_alpha": float(np.mean(cl_pl["alpha"])),
                "pull_f0_mean": cl_pl["pull_f0_mean"],
                "pull_f0_std": cl_pl["pull_f0_std"],
                "pull_alpha_mean": cl_pl["pull_alpha_mean"],
                "pull_alpha_std": cl_pl["pull_alpha_std"],
                "delta_ts_median": cl_pl["delta_ts_median"],
            },
            "log_parabola": {
                "target_beta": 0.15,
                "mean_beta": float(np.mean(cl_lp["beta"])),
                "pull_beta_mean": cl_lp["pull_beta_mean"],
                "pull_beta_std": cl_lp["pull_beta_std"],
            },
        },
        "crab_10h_sed": {
            "f0": float(sed_fit["f0"]),
            "f0_err": float(sed_fit["f0_err"]),
            "alpha": float(sed_fit["alpha"]),
            "alpha_err": float(sed_fit["alpha_err"]),
            "e_dec_tev": float(sed_fit.get("e_dec_tev", 1.0)),
            "n_on_sum": float(np.sum(n_on_10h)),
            "n_off_sum": float(np.sum(n_off_10h)),
            "n_detected_sed_bins": int(np.sum(sed_pts["valid"])),
            "n_ul_sed_bins": int(np.sum(sed_pts["is_ul"])),
        },
        "skymap": {
            "unbinned_test_reflected": {
                "source_n_on": sky_reflected_raw["source_n_on"],
                "source_n_off": sky_reflected_raw["source_n_off"],
                "source_n_excess": sky_reflected_raw["source_n_excess"],
                "source_significance_lima": sky_reflected_raw["source_significance_lima"],
            },
            "unbinned_test_ring": {
                "source_n_on": sky_ring_raw["source_n_on"],
                "source_n_off": sky_ring_raw["source_n_off"],
                "source_n_excess": sky_ring_raw["source_n_excess"],
                "source_significance_lima": sky_ring_raw["source_significance_lima"],
            },
            "mock_5h_ring": {
                "source_n_on": sky_mock_ring["source_n_on"],
                "source_n_off": sky_mock_ring["source_n_off"],
                "source_n_bkg": sky_mock_ring["source_n_bkg"],
                "source_n_excess": sky_mock_ring["source_n_excess"],
                "source_significance_lima": sky_mock_ring["source_significance_lima"],
            },
            "mock_5h_reflected": {
                "source_n_on": sky_mock_refl["source_n_on"],
                "source_n_off": sky_mock_refl["source_n_off"],
                "source_n_bkg": sky_mock_refl["source_n_bkg"],
                "source_n_excess": sky_mock_refl["source_n_excess"],
                "source_significance_lima": sky_mock_refl["source_significance_lima"],
            },
        },
    }
    summary_path = os.path.join(args.output_dir, "phase4_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Phase 4 complete! Summary saved to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
