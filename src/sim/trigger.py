from __future__ import annotations

import torch
import numpy as np

from sim.fadc import restore_low_gain_traces

class CameraTrigger:
    def __init__(self, pixel_x, pixel_y, threshold_pe=5.0, window_ns=5.0,
                 min_pixels=3, pixel_size=None,
                 pattern_mode: str = "clique", cfd_fraction: float = 0.0):
        """
        Simulates a local coincidence Camera Level Trigger (CLT).
        
        Parameters
        ----------
        pixel_x, pixel_y : array-like
            Coordinates of the camera pixels.
        threshold_pe : float
            Discriminator threshold (in photoelectrons) each pixel must cross.
        window_ns : float
            Maximum arrival time difference between pixels in the coincidence cluster.
        min_pixels : int
            Number of adjacent pixels required to trigger (usually 3).
        """
        pixel_x = np.asarray(pixel_x, dtype=np.float64)
        pixel_y = np.asarray(pixel_y, dtype=np.float64)
        if not isinstance(min_pixels, (int, np.integer)) or isinstance(min_pixels, bool):
            raise TypeError("min_pixels must be an integer")
        if min_pixels != 3:
            raise ValueError(
                "Only compact three-pixel coincidence clusters are currently supported; "
                f"got min_pixels={min_pixels}"
            )
        if pixel_x.ndim != 1 or pixel_y.ndim != 1 or pixel_x.shape != pixel_y.shape:
            raise ValueError("pixel_x and pixel_y must be equally sized one-dimensional arrays")
        if len(pixel_x) < min_pixels:
            raise ValueError("camera geometry has fewer pixels than min_pixels")
        if not np.all(np.isfinite(pixel_x)) or not np.all(np.isfinite(pixel_y)):
            raise ValueError("camera pixel coordinates must be finite")
        if not np.isfinite(threshold_pe) or threshold_pe < 0:
            raise ValueError("threshold_pe must be finite and non-negative")
        if not np.isfinite(window_ns) or window_ns < 0:
            raise ValueError("window_ns must be finite and non-negative")
        if pattern_mode not in ("clique", "connected"):
            raise ValueError(f"pattern_mode must be 'clique' or 'connected', got {pattern_mode!r}")
        if not np.isfinite(cfd_fraction) or not (0.0 <= float(cfd_fraction) < 1.0):
            raise ValueError("cfd_fraction must lie in [0, 1)")
        self.threshold = float(threshold_pe)
        self.window = float(window_ns)
        self.min_pixels = int(min_pixels)
        self.pattern_mode = pattern_mode
        self.cfd_fraction = float(cfd_fraction)

        # Infer the nearest-neighbour separation from the actual geometry unless
        # the camera supplies it explicitly. This avoids coupling the trigger to
        # the 0.1-degree spacing of one particular camera model.
        pos = np.stack([pixel_x, pixel_y], axis=1)
        delta = pos[:, None, :] - pos[None, :, :]
        distances = np.sqrt(np.sum(delta * delta, axis=2))
        np.fill_diagonal(distances, np.inf)

        if pixel_size is None:
            nearest = np.min(distances, axis=1)
            finite_nearest = nearest[np.isfinite(nearest) & (nearest > 0)]
            if finite_nearest.size == 0:
                raise ValueError("cannot infer pixel spacing from the supplied geometry")
            spacing = float(np.median(finite_nearest))
        else:
            spacing = float(pixel_size)
            if not np.isfinite(spacing) or spacing <= 0:
                raise ValueError("pixel_size must be finite and greater than zero")

        tolerance = max(spacing * 0.05, np.finfo(np.float64).eps * 32)
        adjacency = np.abs(distances - spacing) <= tolerance
        self.pixel_size = spacing
        self.adj_matrix = torch.from_numpy(adjacency)
        
        # Precompute all valid "3-pixel compact clusters" (triangles of mutually adjacent pixels)
        self.clusters = self._find_trigger_clusters()
        self._clusters_gpu: dict[torch.device, torch.Tensor] = {}

    def clusters_tensor(self, device: torch.device) -> torch.Tensor:
        t = self._clusters_gpu.get(device)
        if t is None:
            t = torch.as_tensor(self.clusters, dtype=torch.int64, device=device)
            self._clusters_gpu[device] = t
        return t
        
    def _find_trigger_clusters(self):
        """
        Find all groups of `min_pixels` that are mutually adjacent (e.g. triangles for min_pixels=3).
        """
        clusters = []
        n_pixels = self.adj_matrix.shape[0]
        adj = self.adj_matrix.numpy()
        
        if self.min_pixels == 3:
            if self.pattern_mode == "clique":
                for i in range(n_pixels):
                    neighbors = np.where(adj[i])[0]
                    for j in neighbors:
                        if j > i:
                            common = np.where(adj[i] & adj[j])[0]
                            for k in common:
                                if k > j:
                                    clusters.append([i, j, k])
            else:
                # Connected 3-pixel subgraphs (triangles + bent + collinear 3-pixel chains)
                seen = set()
                for center in range(n_pixels):
                    nbrs = np.where(adj[center])[0]
                    for a_idx in range(len(nbrs)):
                        for b_idx in range(a_idx + 1, len(nbrs)):
                            triplet = tuple(sorted((center, int(nbrs[a_idx]), int(nbrs[b_idx]))))
                            if triplet not in seen:
                                seen.add(triplet)
                                clusters.append(list(triplet))
                clusters.sort()
        return np.array(clusters, dtype=np.int32)
        
    def evaluate(self, image, timing):
        """
        Evaluate if the camera triggers on the given event.
        
        Returns
        -------
        triggered : bool
            True if the camera triggered.
        t0 : float or None
            The precise nanosecond timestamp the trigger fired (average time of the first cluster).
        """
        image = self._as_numpy(image)
        timing = self._as_numpy(timing)
        if image.ndim != 1 or timing.ndim != 1:
            raise ValueError("image and timing must be one-dimensional arrays")
        if image.shape != timing.shape or image.shape[0] != self.adj_matrix.shape[0]:
            raise ValueError("image and timing must contain one value per camera pixel")

        # Step 1: Pixel discriminator check
        over_thresh = image > self.threshold
        
        # Step 2: Check each cluster
        if len(self.clusters) == 0:
            return False, None
            
        cluster_charges = over_thresh[self.clusters]
        # Cluster is active if ALL pixels in the cluster are over threshold
        active_clusters_mask = np.all(cluster_charges, axis=1)
        
        active_clusters = self.clusters[active_clusters_mask]
        
        if len(active_clusters) == 0:
            return False, None
            
        # Step 3: Check sliding time window coincidence
        valid_t0s = []
        for cluster in active_clusters:
            t = timing[cluster]
            if np.all(np.isfinite(t)) and np.max(t) - np.min(t) <= self.window:
                # The local trigger logic fires the exact moment the LAST pixel crosses the threshold.
                # Or for normalization purposes, the mean arrival time of the coincidence.
                valid_t0s.append(np.mean(t))
                
        if len(valid_t0s) == 0:
            return False, None
            
        # The camera triggers when the FIRST valid local coincidence cluster fires
        return True, np.min(valid_t0s)

    def evaluate_traces(self, traces, bin_width_ns=2.0):
        """Evaluate discriminator crossings directly from pixel waveforms.

        The threshold is applied to per-sample pulse amplitude rather than to
        charge integrated over the complete readout window. The crossing time
        is the first sample at which each pixel exceeds the discriminator.
        """
        traces = self._as_numpy(traces)
        if traces.ndim != 2 or traces.shape[0] != self.adj_matrix.shape[0]:
            raise ValueError(
                "traces must have shape (n_camera_pixels, n_time_bins)"
            )
        if not np.all(np.isfinite(traces)):
            raise ValueError("traces must contain only finite values")
        if not np.isfinite(bin_width_ns) or bin_width_ns <= 0:
            raise ValueError("bin_width_ns must be finite and greater than zero")

        over_threshold = traces > self.threshold
        peak_amplitude = np.max(traces, axis=1)
        first_crossing_bin = np.argmax(over_threshold, axis=1)
        crossing_time = first_crossing_bin.astype(np.float64) * float(bin_width_ns)
        crossing_time[~np.any(over_threshold, axis=1)] = np.nan
        return self.evaluate(peak_amplitude, crossing_time)

    def evaluate_traces_sliding_sum(self, traces, bin_width_ns=2.0, integration_bins=3):
        """Evaluate compact 3-pixel coincidence with a sliding-window charge sum.

        Integrates each pixel waveform over consecutive windows of width
        ``integration_bins`` (e.g. 3 bins = 6 ns, matching a fast VERITAS/IACT
        CFD pulse integration window) and enforces both compact 3-pixel
        adjacent cluster geometry and ``window_ns`` timing coincidence.
        """
        traces = self._as_numpy(traces)
        if traces.ndim != 2 or traces.shape[0] != self.adj_matrix.shape[0]:
            raise ValueError(
                "traces must have shape (n_camera_pixels, n_time_bins)"
            )
        if traces.shape[1] < 1:
            raise ValueError("traces must contain at least one time bin")
        if not np.all(np.isfinite(traces)):
            raise ValueError("traces must contain only finite values")
        if not np.isfinite(bin_width_ns) or bin_width_ns <= 0:
            raise ValueError("bin_width_ns must be finite and greater than zero")
        if isinstance(integration_bins, bool) or not isinstance(
            integration_bins, (int, np.integer)
        ):
            raise TypeError("integration_bins must be an integer")
        integration_bins = int(integration_bins)
        if integration_bins < 1:
            raise ValueError("integration_bins must be >= 1")

        traces_f64 = np.asarray(traces, dtype=np.float64)
        n_time_bins = traces_f64.shape[1]
        if n_time_bins <= integration_bins:
            peak_charge = np.sum(traces_f64, axis=1)
            crossing_time = np.argmax(traces_f64, axis=1).astype(np.float64) * float(
                bin_width_ns
            )
            crossing_time[peak_charge <= self.threshold] = np.nan
            return self.evaluate(peak_charge, crossing_time)

        window_sums = np.lib.stride_tricks.sliding_window_view(
            traces_f64, integration_bins, axis=1
        ).sum(axis=-1)
        peak_charge = np.max(window_sums, axis=1)
        if self.cfd_fraction > 0.0:
            targets = np.maximum(self.threshold, self.cfd_fraction * peak_charge)
            over_thresh = (peak_charge > self.threshold)[:, None] & (window_sums >= targets[:, None])
            first_cross_bin = np.argmax(over_thresh, axis=1)
            crossing_time = first_cross_bin.astype(np.float64)
            active_pix = peak_charge > self.threshold
            interp_mask = active_pix & (first_cross_bin > 0)
            if np.any(interp_mask):
                p_idx = np.flatnonzero(interp_mask)
                b_idx = first_cross_bin[interp_mask]
                prev_v = window_sums[p_idx, b_idx - 1]
                curr_v = window_sums[p_idx, b_idx]
                frac = (targets[p_idx] - prev_v) / np.maximum(curr_v - prev_v, 1e-6)
                crossing_time[p_idx] = (b_idx - 1) + np.clip(frac, 0.0, 1.0)
            crossing_time = crossing_time * float(bin_width_ns)
            crossing_time[~active_pix] = np.nan
        else:
            over_thresh = window_sums > self.threshold
            first_cross_bin = np.argmax(over_thresh, axis=1)
            crossing_time = first_cross_bin.astype(np.float64) * float(bin_width_ns)
            crossing_time[~np.any(over_thresh, axis=1)] = np.nan
        return self.evaluate(peak_charge, crossing_time)

    @staticmethod
    def _as_numpy(values):
        if isinstance(values, torch.Tensor):
            return values.detach().cpu().numpy()
        return np.asarray(values)


def evaluate_array_trigger(
    img_outputs,
    camera,
    *,
    threshold_pe: float = 8.0,
    min_pixels: int = 3,
    min_telescopes: int = 2,
    window_ns: float = 5.0,
    bin_width_ns: float = 2.0,
    integration_bins: int = 3,
    low_gain_factor: float = 10.0,
    camera_trigger: CameraTrigger | None = None,
    pattern_mode: str = "clique",
    cfd_fraction: float = 0.0,
) -> tuple[bool, int]:
    """Evaluate the stereo array hardware trigger across all telescope outputs.

    Restores low-gain waveforms for each ``(trace, gain)`` pair before testing
    each telescope. When ``min_pixels == 3``, enforces compact 3-pixel adjacent
    triangle coincidence and ``window_ns`` timing coincidence via
    :meth:`CameraTrigger.evaluate_traces_sliding_sum`. When a custom
    ``min_pixels != 3`` is requested, falls back to a pixel-count threshold.
    """
    cam_trig = None
    if min_pixels == 3:
        cam_trig = camera_trigger
        if cam_trig is None:
            cam_trig = CameraTrigger(
                camera.pixel_x,
                camera.pixel_y,
                threshold_pe=threshold_pe,
                window_ns=window_ns,
                min_pixels=3,
                pixel_size=camera.pixel_size,
                pattern_mode=pattern_mode,
                cfd_fraction=cfd_fraction,
            )

    trigger_count = 0
    for trace, gain in img_outputs:
        restored = restore_low_gain_traces(
            CameraTrigger._as_numpy(trace),
            CameraTrigger._as_numpy(gain),
            low_gain_factor=low_gain_factor,
        )
        if cam_trig is not None:
            triggered, _ = cam_trig.evaluate_traces_sliding_sum(
                restored,
                bin_width_ns=bin_width_ns,
                integration_bins=integration_bins,
            )
            if triggered:
                trigger_count += 1
        else:
            if int(np.sum(np.sum(restored, axis=1) > threshold_pe)) >= min_pixels:
                trigger_count += 1

    return bool(trigger_count >= min_telescopes), int(trigger_count)


def evaluate_array_trigger_gpu(
    traces_gpu: torch.Tensor,
    gains_gpu: torch.Tensor,
    camera_trigger: CameraTrigger,
    *,
    min_telescopes: int = 2,
    bin_width_ns: float = 2.0,
    integration_bins: int = 3,
    low_gain_factor: float = 10.0,
) -> tuple[bool, int]:
    """GPU-native array trigger matching ``evaluate_array_trigger`` exactly."""
    if len(camera_trigger.clusters) == 0:
        return False, 0

    scale = torch.where(gains_gpu > 0.5, float(low_gain_factor), 1.0).to(torch.float32)
    traces_f64 = (traces_gpu.to(torch.float32) * scale[:, :, None]).to(torch.float64)
    n_telescopes, _, n_time_bins = traces_f64.shape
    integ = int(integration_bins)
    bw = float(bin_width_ns)

    if n_time_bins <= integ:
        peak_charge = traces_f64.sum(dim=2)
        crossing_time = torch.argmax(traces_f64, dim=2).to(torch.float64) * bw
        active_pix = peak_charge > camera_trigger.threshold
    else:
        window_sums = traces_f64.unfold(2, integ, 1).sum(dim=-1)
        peak_charge = window_sums.max(dim=2).values
        active_pix = peak_charge > camera_trigger.threshold
        if camera_trigger.cfd_fraction > 0.0:
            targets = torch.clamp(
                camera_trigger.cfd_fraction * peak_charge,
                min=camera_trigger.threshold,
            )
            over = active_pix[:, :, None] & (window_sums >= targets[:, :, None])
            first_cross = torch.argmax(over.to(torch.int8), dim=2)
            crossing_time = first_cross.to(torch.float64)
            interp_mask = active_pix & (first_cross > 0)
            if bool(torch.any(interp_mask)):
                prev_idx = (first_cross - 1).clamp(min=0).unsqueeze(-1)
                curr_idx = first_cross.unsqueeze(-1)
                prev_v = torch.gather(window_sums, 2, prev_idx).squeeze(-1)
                curr_v = torch.gather(window_sums, 2, curr_idx).squeeze(-1)
                frac = ((targets - prev_v) / torch.clamp(curr_v - prev_v, min=1e-6)).clamp(0.0, 1.0)
                crossing_time = torch.where(interp_mask, (first_cross - 1).to(torch.float64) + frac, crossing_time)
            crossing_time = crossing_time * bw
        else:
            over = window_sums > camera_trigger.threshold
            first_cross = torch.argmax(over.to(torch.int8), dim=2)
            active_pix = torch.any(over, dim=2)
            crossing_time = first_cross.to(torch.float64) * bw

    clusters_t = camera_trigger.clusters_tensor(traces_gpu.device)
    cluster_active = active_pix[:, clusters_t].all(dim=2)
    cluster_times = crossing_time[:, clusters_t]
    cluster_dt = cluster_times.max(dim=2).values - cluster_times.min(dim=2).values
    valid_clusters = cluster_active & (cluster_dt <= camera_trigger.window)
    tel_triggered = valid_clusters.any(dim=1)
    trigger_count = int(tel_triggered.sum().item())
    return bool(trigger_count >= min_telescopes), trigger_count
