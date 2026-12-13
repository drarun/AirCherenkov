import io
import pickle
import numpy as np
import torch

from recon.energy_calibration import EnergyCalibrator


def test_energy_calibrator_pickle_and_torch_roundtrip():
    rng = np.random.default_rng(0)
    x = rng.uniform(1.5, 4.5, size=2000)
    t = x + 0.1 * rng.normal(size=2000)

    cal = EnergyCalibrator(method="pchip", debias_endpoints=True)
    cal.fit(x, t)
    assert cal.stage2_model is not None

    grid = np.linspace(1.0, 5.0, 101)
    expected = cal.predict(grid)

    cal_pickle = pickle.loads(pickle.dumps(cal))
    assert np.allclose(cal_pickle.predict(grid), expected)

    buf = io.BytesIO()
    torch.save(cal, buf)
    buf.seek(0)
    cal_torch = torch.load(buf, weights_only=False)
    assert np.allclose(cal_torch.predict(grid), expected)
