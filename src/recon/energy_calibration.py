"""
Post-hoc monotonic energy calibrator for Cherenkov energy reconstruction.
Provides non-parametric Isotonic Regression and smooth Monotonic Cubic PCHIP splines
to eliminate systematic energy reconstruction bias while preserving rank-ordering.
"""
from typing import Literal
import numpy as np
from sklearn.isotonic import IsotonicRegression
from scipy.interpolate import PchipInterpolator


class EnergyCalibrator:
    """Calibrates reconstructed log10(E) to true log10(E) monotonically.

    When ``method="pchip"`` and ``debias_endpoints=True``, an optional Stage-2
    slope-bounded PCHIP spline further corrects residual tail bias caused by
    power-law Eddington scattering and regression-to-the-mean boundary compression.
    """

    def __init__(
        self,
        method: Literal["isotonic", "pchip"] = "pchip",
        min_samples_per_bin: int = 50,
        debias_endpoints: bool = True,
    ):
        """Initialize the energy calibrator.

        Args:
            method: Calibration method, either ``"isotonic"`` or ``"pchip"``.
            min_samples_per_bin: Minimum target samples per quantile bin for PCHIP.
            debias_endpoints: Enable Stage-2 slope-bounded endpoint de-biasing for
                PCHIP calibration to reduce spectrum-tail compression bias.
        """
        self.method = method
        self.min_samples_per_bin = min_samples_per_bin
        self.debias_endpoints = debias_endpoints
        self.iso_model: IsotonicRegression | None = None
        self.pchip_model: PchipInterpolator | None = None
        self.stage2_model: PchipInterpolator | None = None
        self._pchip_knots = None
        self._stage2_knots = None
        self.min_reco = -np.inf
        self.max_reco = np.inf
        self.is_fitted = False

    def __getstate__(self):
        state = self.__dict__.copy()
        if state.get("_pchip_knots") is not None:
            state["pchip_model"] = None
        if state.get("_stage2_knots") is not None:
            state["stage2_model"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault("_pchip_knots", None)
        self.__dict__.setdefault("_stage2_knots", None)
        if self._pchip_knots is not None and self.pchip_model is None:
            self.pchip_model = PchipInterpolator(*self._pchip_knots, extrapolate=True)
        if self._stage2_knots is not None and self.stage2_model is None:
            self.stage2_model = PchipInterpolator(*self._stage2_knots, extrapolate=False)

    def fit(self, pred_log10_e: np.ndarray, true_log10_e: np.ndarray):
        """Fit calibration mapping from predicted to true log10 energy.

        Args:
            pred_log10_e: 1D array of uncalibrated predicted log10(E/GeV).
            true_log10_e: 1D array of ground-truth log10(E/GeV).
        """
        valid = np.isfinite(pred_log10_e) & np.isfinite(true_log10_e)
        p = pred_log10_e[valid]
        t = true_log10_e[valid]

        self.min_reco = float(np.min(p))
        self.max_reco = float(np.max(p))
        self.stage2_model = None
        self._pchip_knots = None
        self._stage2_knots = None

        if self.method == "isotonic":
            self.iso_model = IsotonicRegression(increasing=True, out_of_bounds="clip")
            self.iso_model.fit(p, t)
        elif self.method == "pchip":
            # Form quantile bins to estimate monotonic median target mapping
            n_bins = max(8, min(40, len(p) // self.min_samples_per_bin))
            percentiles = np.linspace(1, 99, n_bins)
            bin_edges = np.percentile(p, percentiles)
            bin_edges = np.unique(bin_edges)

            p_knots = []
            t_knots = []
            for i in range(len(bin_edges) - 1):
                m = (p >= bin_edges[i]) & (p < bin_edges[i + 1])
                if np.sum(m) >= 10:
                    p_knots.append(np.median(p[m]))
                    t_knots.append(np.median(t[m]))

            p_knots = np.array(p_knots)
            t_knots = np.array(t_knots)

            # Ensure strict monotonicity for PchipInterpolator knots
            sort_idx = np.argsort(p_knots)
            p_knots = p_knots[sort_idx]
            t_knots = t_knots[sort_idx]

            # Monotonic filter on knot values
            clean_p = [p_knots[0]]
            clean_t = [t_knots[0]]
            for i in range(1, len(p_knots)):
                if p_knots[i] > clean_p[-1] and t_knots[i] > clean_t[-1]:
                    clean_p.append(p_knots[i])
                    clean_t.append(t_knots[i])

            self._pchip_knots = (
                np.asarray(clean_p, dtype=np.float64),
                np.asarray(clean_t, dtype=np.float64),
            )
            self.pchip_model = PchipInterpolator(*self._pchip_knots, extrapolate=True)
            if self.debias_endpoints and len(p) >= 100:
                # Data-driven, prior-independent inverse forward-response correction:
                # compute median(p1 | t) in true-energy quantile bins and invert
                # monotonically with bounded local slope, avoiding any hardcoded
                # energy knots or spectral-index bake-in.
                p1 = self.pchip_model(p)
                n_q = max(6, min(20, len(t) // max(20, self.min_samples_per_bin)))
                q_edges = np.unique(np.percentile(t, np.linspace(2, 98, n_q + 1)))
                m_knots: list[float] = []
                t_knots_s2: list[float] = []
                for idx in range(len(q_edges) - 1):
                    lo_e, hi_e = q_edges[idx], q_edges[idx + 1]
                    mask_k = (t >= lo_e) & (t <= hi_e if idx == len(q_edges) - 2 else t < hi_e)
                    if int(np.sum(mask_k)) >= 10:
                        m_knots.append(float(np.median(p1[mask_k])))
                        t_knots_s2.append(float(np.median(t[mask_k])))
                if len(m_knots) >= 4:
                    order = np.argsort(m_knots)
                    m_sorted = np.asarray(m_knots, dtype=np.float64)[order]
                    t_sorted = np.asarray(t_knots_s2, dtype=np.float64)[order]
                    clean_m = [float(m_sorted[0])]
                    clean_ts2 = [float(t_sorted[0])]
                    for idx in range(1, len(m_sorted)):
                        dm = float(m_sorted[idx]) - clean_m[-1]
                        dt = float(t_sorted[idx]) - clean_ts2[-1]
                        if dm > 1e-4 and dt > 1e-4:
                            slope = dt / dm
                            if 0.35 <= slope <= 2.8:
                                clean_m.append(float(m_sorted[idx]))
                                clean_ts2.append(float(t_sorted[idx]))
                    if len(clean_m) >= 4:
                        self._stage2_knots = (
                            np.asarray(clean_m, dtype=np.float64),
                            np.asarray(clean_ts2, dtype=np.float64),
                        )
                        self.stage2_model = PchipInterpolator(
                            *self._stage2_knots,
                            extrapolate=False,
                        )
                        self._stage2_bounds = (
                            float(clean_m[0]),
                            float(clean_m[-1]),
                            float(clean_ts2[0]),
                            float(clean_ts2[-1]),
                        )
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")

        self.is_fitted = True
        return self

    def predict(self, pred_log10_e: np.ndarray) -> np.ndarray:
        """Apply calibration mapping (including Stage-2 tail de-biasing when fitted).

        Args:
            pred_log10_e: Uncalibrated predicted log10(E/GeV) values.

        Returns:
            calibrated_log10_e: Calibrated log10(E/GeV).
        """
        if not self.is_fitted:
            raise RuntimeError("EnergyCalibrator is not fitted yet.")

        p_flat = np.asarray(pred_log10_e)
        if self.method == "isotonic":
            return self.iso_model.predict(p_flat)
        else:
            out = self.pchip_model(p_flat)
            if self.stage2_model is not None:
                x_lo, x_hi, y_lo, y_hi = self._stage2_bounds
                mid = self.stage2_model(np.clip(out, x_lo, x_hi))
                out = np.where(
                    out < x_lo,
                    y_lo + (out - x_lo),
                    np.where(out > x_hi, y_hi + (out - x_hi), mid),
                )
            return out
