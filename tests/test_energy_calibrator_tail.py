import io
import pickle
import numpy as np
import torch

from recon.energy_calibration import EnergyCalibrator


def test_default_tail_options_match_legacy():
    rng = np.random.default_rng(42)
    t = 2.0 + rng.exponential(0.5, 2000)
    p = t + 0.08 * rng.normal(size=t.size)

    cal_default = EnergyCalibrator(method="pchip", debias_endpoints=True).fit(p, t)
    cal_explicit = EnergyCalibrator(
        method="pchip",
        debias_endpoints=True,
        s2_upper_pct=98.0,
        tail_knot_min_events=0,
        linear_tail=False,
    ).fit(p, t)

    grid = np.linspace(1.5, 5.5, 200)
    assert np.allclose(cal_explicit.predict(grid), cal_default.predict(grid))


def test_tail_fix_reduces_or_matches_top_tail_bias_and_is_monotonic():
    rng = np.random.default_rng(7)
    t = np.clip(2.0 + rng.exponential(0.5, 3000), None, 4.5)
    p = t - 0.12 * np.clip(t - 3.5, 0.0, None) ** 2 * 3.0 + 0.08 * rng.normal(size=t.size)

    cal_default = EnergyCalibrator(method="pchip", debias_endpoints=True).fit(p, t)
    cal_tail = EnergyCalibrator(
        method="pchip",
        debias_endpoints=True,
        s2_upper_pct=99.5,
        tail_knot_min_events=15,
        linear_tail=True,
    ).fit(p, t)

    top_mask = t >= np.percentile(t, 98.0)
    e_true = 10.0 ** t[top_mask]
    bias_default = float(np.median((10.0 ** cal_default.predict(p[top_mask]) - e_true) / e_true))
    bias_tail = float(np.median((10.0 ** cal_tail.predict(p[top_mask]) - e_true) / e_true))
    assert abs(bias_tail) <= abs(bias_default) + 0.01

    grid = np.linspace(1.5, 5.5, 200)
    preds = cal_tail.predict(grid)
    assert np.all(np.isfinite(preds))
    assert np.all(np.diff(preds) >= -1e-12)


def test_tail_fix_pickle_and_torch_roundtrip():
    rng = np.random.default_rng(123)
    t = np.clip(2.0 + rng.exponential(0.5, 2000), None, 4.5)
    p = t + 0.1 * rng.normal(size=t.size)

    cal = EnergyCalibrator(
        method="pchip",
        debias_endpoints=True,
        s2_upper_pct=99.5,
        tail_knot_min_events=15,
        linear_tail=True,
    ).fit(p, t)
    assert cal.stage2_model is not None
    assert cal._stage1_tail is not None

    grid = np.linspace(1.0, 5.5, 101)
    expected = cal.predict(grid)

    cal_pickle = pickle.loads(pickle.dumps(cal))
    assert np.allclose(cal_pickle.predict(grid), expected)

    buf = io.BytesIO()
    torch.save(cal, buf)
    buf.seek(0)
    cal_torch = torch.load(buf, weights_only=False)
    assert np.allclose(cal_torch.predict(grid), expected)
