"""Parity and end-to-end tests for GPU-resident Cherenkov, ray-trace, and L3 trigger."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sim.fadc import FADCConfig
from sim.shower import ShowerSimulation
from sim.telescope import TelescopeArray
from sim.trigger import CameraTrigger, evaluate_array_trigger, evaluate_array_trigger_gpu


def test_gpu_array_trigger_matches_cpu_reference():
    rng = np.random.default_rng(1234)
    fadc = FADCConfig(nsb_rate=3.8, ac_coupled=True, spe_sigma=0.4, l3_pointing_sync=True)
    arr = TelescopeArray.veritas_array(fadc_config=fadc)
    cam = arr.telescopes[0].camera
    trig = CameraTrigger(
        cam.pixel_x,
        cam.pixel_y,
        threshold_pe=5.5,
        window_ns=5.0,
        min_pixels=3,
        pixel_size=cam.pixel_size,
        pattern_mode="connected",
        cfd_fraction=0.4,
    )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for trial in range(200):
        traces_np = rng.normal(0.0, 0.35, size=(4, cam.n_pixels, 16)).astype(np.float32)
        gains_np = np.zeros((4, cam.n_pixels), dtype=np.float32)
        # Inject realistic clusters around threshold and saturation
        if trial % 2 == 0:
            n_tels = rng.integers(1, 5)
            for t in range(n_tels):
                pix = int(rng.integers(0, cam.n_pixels))
                nbrs = np.where(trig.adj_matrix[pix].numpy())[0]
                chosen = [pix, *nbrs[:2].tolist()]
                t_bin = int(rng.integers(2, 11))
                amp = float(rng.choice([1.8, 3.0, 8.0, 35.0]))
                for p in chosen:
                    traces_np[t, p, t_bin : t_bin + 3] += amp
                if amp > 30.0:
                    gains_np[t, chosen[0]] = 1.0
                    traces_np[t, chosen[0], :] /= fadc.low_gain_factor

        img_outputs = [(traces_np[t], gains_np[t]) for t in range(4)]
        cpu_passed, cpu_count = evaluate_array_trigger(
            img_outputs,
            cam,
            threshold_pe=5.5,
            min_pixels=3,
            min_telescopes=2,
            bin_width_ns=fadc.bin_width_ns,
            low_gain_factor=fadc.low_gain_factor,
            camera_trigger=trig,
            pattern_mode="connected",
            cfd_fraction=0.4,
        )
        gpu_passed, gpu_count = evaluate_array_trigger_gpu(
            torch.as_tensor(traces_np, device=dev),
            torch.as_tensor(gains_np, device=dev),
            trig,
            min_telescopes=2,
            bin_width_ns=fadc.bin_width_ns,
            low_gain_factor=fadc.low_gain_factor,
        )
        assert (gpu_passed, gpu_count) == (cpu_passed, cpu_count), f"Mismatch at trial {trial}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_gpu_resident_shower_ray_trace_and_trigger_pipeline():
    fadc = FADCConfig(nsb_rate=3.8, ac_coupled=True, spe_sigma=0.4, l3_pointing_sync=True)
    arr = TelescopeArray.veritas_array(fadc_config=fadc)
    cam = arr.telescopes[0].camera
    trig = CameraTrigger(
        cam.pixel_x,
        cam.pixel_y,
        threshold_pe=5.5,
        window_ns=5.0,
        min_pixels=3,
        pixel_size=cam.pixel_size,
        pattern_mode="connected",
        cfd_fraction=0.4,
    )
    zen = np.radians(30.0)
    px, py, pz = float(np.sin(zen)), 0.0, float(-np.cos(zen))
    z0 = 50000.0
    x0 = (z0 - 1268.0) * (px / pz)

    with torch.inference_mode():
        sim = ShowerSimulation(
            ["gamma", "proton"],
            [300.0, 800.0],
            [z0, z0],
            x_init=[x0, x0],
            y_init=[0.0, 0.0],
            px_init=[px, px],
            py_init=[py, py],
            pz_init=[pz, pz],
        )
        sim.run(max_generations=400, verbose=False, keep_photons_on_device=True)
        for i in range(2):
            ph = sim.cherenkov_photons_by_event[i]
            assert isinstance(ph["x_ground"], torch.Tensor)
            assert ph["x_ground"].device.type == "cuda"
            traces_gpu, gains_gpu = arr.ray_trace_fast_gpu(
                ph, pointing_zenith=30.0, pointing_azimuth=180.0, shower_start_altitude=z0
            )
            assert traces_gpu.shape == (4, cam.n_pixels, 16)
            assert gains_gpu.shape == (4, cam.n_pixels)
            passed, count = evaluate_array_trigger_gpu(
                traces_gpu,
                gains_gpu,
                trig,
                min_telescopes=2,
                bin_width_ns=fadc.bin_width_ns,
                low_gain_factor=fadc.low_gain_factor,
            )
            assert isinstance(passed, bool)
            assert 0 <= count <= 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_iter_cherenkov_events_gpu_clears_segments_and_isolates_multitev():
    zen = np.radians(30.0)
    px, py, pz = float(np.sin(zen)), 0.0, float(-np.cos(zen))
    z0 = 50000.0
    x0 = (z0 - 1268.0) * (px / pz)

    with torch.inference_mode():
        sim = ShowerSimulation(
            ["gamma", "gamma", "proton"],
            [200.0, 6000.0, 300.0],
            [z0, z0, z0],
            x_init=[x0, x0, x0],
            y_init=[0.0, 0.0, 0.0],
            px_init=[px, px, px],
            py_init=[py, py, py],
            pz_init=[pz, pz, pz],
        )
        sim.run(max_generations=80, verbose=False, compute_cherenkov=False)
        streamed = list(sim.iter_cherenkov_events_gpu(event_chunk_size=4))

        assert sim.c_segs_start == []
        assert sim.c_segs_end == []
        assert sim.c_segs_p == []
        assert sim.c_segs_E == []
        assert sim.c_segs_event_id == []
        assert sim.c_segs_mass == []

        idxs = [idx for idx, _ in streamed]
        assert idxs == sorted(idxs)
        assert all(0 <= idx < 3 for idx in idxs)
        for _, ph in streamed:
            assert isinstance(ph["x_ground"], torch.Tensor)
            assert ph["x_ground"].device.type == "cuda"
