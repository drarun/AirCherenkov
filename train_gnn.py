"""
train_gnn.py – Fault-tolerant training loop for the Spatiotemporal GNN.

Features:
  • Full stateful checkpointing (model, optimizer, scheduler, RNG, epoch, best loss)
  • Automatic resume from latest checkpoint via --resume
  • CUDA OOM catch-and-recover (skips offending batch, clears cache)
  • Graceful shutdown on SIGINT / SIGTERM (saves emergency checkpoint)
  • Per-epoch memory cleanup (gc + torch.cuda.empty_cache)
  • Heteroscedastic Gaussian NLL + Smooth-L1 (Huber) energy loss for outlier robustness
"""

import os
import sys
import gc
import json
import time
import signal
import argparse

sys.path.insert(0, 'src')

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool
from recon.gnn import SpatiotemporalGNN
from analysis.dataset import CherenkovDataset


def compute_event_containment_weights(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    """Compute Plan #2 physical containment weights per event from loss1 (col 32) and reco_r_arr (col 36)."""
    if x.size(1) < 37:
        return torch.ones(int(batch.max().item()) + 1, device=x.device, dtype=torch.float32)
    xf = x.float()
    loss1_mean = global_mean_pool(xf[:, 32:33], batch).view(-1).clamp(min=0.0, max=1.0)
    reco_r_m = (global_mean_pool(xf[:, 36:37], batch).view(-1) * 200.0).clamp(min=0.0)
    w_leak = (1.0 - 0.85 * loss1_mean).clamp(min=0.15) ** 2
    w_core = torch.exp(-torch.clamp(reco_r_m - 180.0, min=0.0) / 120.0)
    return (w_leak * w_core).clamp(min=0.05, max=1.0)


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_val_loss,
                    is_emergency=False):
    """Atomically save a full training checkpoint including AMP scaler."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
        'best_val_loss': best_val_loss,
        'rng_state': torch.get_rng_state(),
        'cuda_rng_state': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }
    tag = " [EMERGENCY]" if is_emergency else ""
    tmp_path = path + ".tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)
    print(f"  >> Checkpoint saved{tag}: {path}  (epoch {epoch + 1})")


def load_checkpoint(path, model, optimizer, scheduler, scaler, device):
    """Restore training state from a checkpoint. Returns (start_epoch, best_val_loss)."""
    print(f"  >> Resuming from checkpoint: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    scheduler.load_state_dict(ckpt['scheduler_state_dict'])
    if scaler is not None and ckpt.get('scaler_state_dict') is not None:
        scaler.load_state_dict(ckpt['scaler_state_dict'])
    try:
        if 'rng_state' in ckpt and ckpt['rng_state'] is not None:
            torch.set_rng_state(ckpt['rng_state'].byte().cpu())
        if ckpt.get('cuda_rng_state') is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(ckpt['cuda_rng_state'].byte().cpu())
    except Exception as e:
        print(f"     [Warning] Could not restore exact RNG state ({e}), continuing with fresh RNG.")
    start_epoch = ckpt['epoch'] + 1
    best_val_loss = ckpt['best_val_loss']
    print(f"     Restored epoch {ckpt['epoch'] + 1}, best val loss = {best_val_loss:.4f}")
    return start_epoch, best_val_loss


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train_networks():
    parser = argparse.ArgumentParser(
        description="Train Spatiotemporal GNN for AirCherenkov (fault-tolerant)")
    parser.add_argument("--root", type=str, default="data/train_large",
                        help="Dataset root directory containing 'raw' folder")
    parser.add_argument("--extra_root", type=str, default="data/train_large_highE",
                        help="Optional supplementary dataset root directory to combine")
    parser.add_argument("--model_path", type=str, default="data/spatiotemporal_gnn_v8.pt",
                        help="Path to save the best model weights")
    parser.add_argument("--epochs", type=int, default=15,
                        help="Total number of training epochs")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Initial AdamW learning rate")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for DataLoader")
    parser.add_argument("--vram_fraction", type=float, default=0.70,
                        help="Fraction of GPU VRAM to cap per-process allocation")
    parser.add_argument("--preserve_split", action="store_true",
                        help="Preserve existing split_manifest.json chunk assignments and split only newly added chunks 60/20/20")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint if available")
    parser.add_argument("--finetune_from", type=str, default="data/spatiotemporal_gnn_v7.pt",
                        help="Path to model weights to initialize from (fine-tuning)")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    checkpoint_path = args.model_path.replace(".pt", "_checkpoint.pt")
    best_model_path = args.model_path

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    print(f"Loading base dataset from root: {args.root}...")
    dataset1 = CherenkovDataset(root=args.root)
    print(f"Base dataset loaded with {len(dataset1)} events.")

    if args.extra_root and os.path.exists(os.path.join(args.extra_root, 'processed', 'data.pt')):
        print(f"Loading supplementary high-E dataset from: {args.extra_root}...")
        dataset2 = CherenkovDataset(root=args.extra_root)
        print(f"Supplementary dataset loaded with {len(dataset2)} events.")
        from torch.utils.data import ConcatDataset
        dataset = ConcatDataset([dataset1, dataset2])
        all_energies = torch.cat([dataset1.y_energy.view(-1).float(), dataset2.y_energy.view(-1).float()])
        all_classes = torch.cat([dataset1.y_class.view(-1).long(), dataset2.y_class.view(-1).long()])
    else:
        dataset = dataset1
        all_energies = dataset1.y_energy.view(-1).float()
        all_classes = dataset1.y_class.view(-1).long()

    print(f"Total training pool: {len(dataset)} events.")

    if len(dataset) == 0:
        print("No events found. Please run the simulator first.")
        return

    # Chunk-disjoint 60 / 20 / 20 (train / cal / test) split when chunk_ids exist
    import json
    if hasattr(dataset, "chunk_id"):
        chunk_ids = dataset.chunk_id.view(-1).numpy()
    elif hasattr(dataset, "_data") and hasattr(dataset._data, "chunk_id"):
        chunk_ids = dataset._data.chunk_id.view(-1).numpy()
    else:
        chunk_ids = None

    unique_chunks = np.unique(chunk_ids) if chunk_ids is not None else np.array([], dtype=np.int64)
    rng_split = np.random.default_rng(42)
    split_manifest_path = os.path.join(args.root, "split_manifest.json")
    if len(unique_chunks) >= 5:
        if args.preserve_split and os.path.isfile(split_manifest_path):
            with open(split_manifest_path, "r", encoding="utf-8") as fh:
                prev_sm = json.load(fh)
            present_set = set(int(c) for c in unique_chunks)
            old_tr = [int(c) for c in prev_sm.get("train_chunks", []) if int(c) in present_set]
            old_cal = [int(c) for c in prev_sm.get("cal_chunks", []) if int(c) in present_set]
            old_te = [int(c) for c in prev_sm.get("test_chunks", []) if int(c) in present_set]
            assigned = set(old_tr) | set(old_cal) | set(old_te)
            new_chunks = np.array(sorted(present_set - assigned), dtype=np.int64)
            if len(new_chunks) > 0:
                perm_new = rng_split.permutation(new_chunks)
                n_new_tr = max(1, int(round(0.6 * len(perm_new)))) if len(perm_new) >= 3 else len(perm_new)
                n_new_cal = max(1, int(round(0.2 * len(perm_new)))) if len(perm_new) >= 3 else 0
                if n_new_tr + n_new_cal >= len(perm_new) and len(perm_new) >= 3:
                    n_new_tr = max(1, len(perm_new) - 2)
                    n_new_cal = 1
                new_tr = perm_new[:n_new_tr].tolist()
                new_cal = perm_new[n_new_tr : n_new_tr + n_new_cal].tolist()
                new_te = perm_new[n_new_tr + n_new_cal :].tolist()
            else:
                new_tr, new_cal, new_te = [], [], []
            train_chunks = np.array(old_tr + new_tr, dtype=np.int64)
            cal_chunks = np.array(old_cal + new_cal, dtype=np.int64)
            test_chunks = np.array(old_te + new_te, dtype=np.int64)
            print(
                f"Preserved existing split ({len(old_tr)}/{len(old_cal)}/{len(old_te)} chunks) "
                f"and appended +{len(new_tr)}/+{len(new_cal)}/+{len(new_te)} new chunks."
            )
        else:
            perm_chunks = rng_split.permutation(unique_chunks)
            n_tr_c = max(1, int(0.6 * len(perm_chunks)))
            n_cal_c = max(1, int(0.2 * len(perm_chunks)))
            train_chunks = perm_chunks[:n_tr_c]
            cal_chunks = perm_chunks[n_tr_c : n_tr_c + n_cal_c]
            test_chunks = perm_chunks[n_tr_c + n_cal_c :]
            if len(test_chunks) == 0:
                test_chunks = cal_chunks[-1:]
                cal_chunks = cal_chunks[:-1]
        train_idx = torch.as_tensor(np.flatnonzero(np.isin(chunk_ids, train_chunks)), dtype=torch.long)
        val_idx = torch.as_tensor(np.flatnonzero(np.isin(chunk_ids, cal_chunks)), dtype=torch.long)
        test_idx = torch.as_tensor(np.flatnonzero(np.isin(chunk_ids, test_chunks)), dtype=torch.long)
    else:
        perm = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(42))
        n_tr = max(1, int(0.6 * len(dataset)))
        n_cal = max(1, int(0.2 * len(dataset)))
        train_idx = perm[:n_tr]
        val_idx = perm[n_tr : n_tr + n_cal]
        test_idx = perm[n_tr + n_cal :]
        train_chunks = np.array([], dtype=np.int64)
        cal_chunks = np.array([], dtype=np.int64)
        test_chunks = np.array([], dtype=np.int64)

    split_manifest = {
        "train_chunks": [int(c) for c in train_chunks],
        "cal_chunks": [int(c) for c in cal_chunks],
        "test_chunks": [int(c) for c in test_chunks],
        "train_indices": [int(i) for i in train_idx.tolist()],
        "cal_indices": [int(i) for i in val_idx.tolist()],
        "test_indices": [int(i) for i in test_idx.tolist()],
    }
    os.makedirs(args.root, exist_ok=True)
    with open(os.path.join(args.root, "split_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(split_manifest, fh, indent=2)

    from torch.utils.data import Subset, WeightedRandomSampler
    train_data = Subset(dataset, train_idx)
    val_data = Subset(dataset, val_idx)

    train_energies = all_energies[train_idx]
    train_classes = all_classes[train_idx]

    print("Computing sqrt-weighted sampling weights...")
    n_bins = 10
    e_lo = float(train_energies.min().item())
    e_hi = max(e_lo + 0.1, float(train_energies.max().item()) + 1e-5)
    energy_bins = torch.clamp(((train_energies - e_lo) / (e_hi - e_lo) * n_bins).long(), min=0, max=n_bins - 1)

    gamma_mask = (train_classes == 1)
    gamma_bins = energy_bins[gamma_mask]
    gamma_counts = torch.bincount(gamma_bins, minlength=n_bins).float().clamp(min=1.0)
    gamma_w = 1.0 / (gamma_counts[gamma_bins] ** 0.70)
    gamma_w = gamma_w / gamma_w.sum()

    hadron_mask = (train_classes == 0)
    hadron_bins = energy_bins[hadron_mask]
    hadron_counts = torch.bincount(hadron_bins, minlength=n_bins).float().clamp(min=1.0)
    hadron_w = 1.0 / torch.sqrt(hadron_counts[hadron_bins])
    hadron_w = hadron_w / hadron_w.sum()

    sample_weights = torch.zeros_like(train_energies, dtype=torch.float32)
    sample_weights[gamma_mask] = 0.5 * gamma_w
    sample_weights[hadron_mask] = 0.5 * hadron_w
    
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(train_idx), replacement=True)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, sampler=sampler,
                              num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=False)

    # ------------------------------------------------------------------
    # Model, optimizer, scheduler, loss, AMP Scaler
    # ------------------------------------------------------------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.benchmark = False  # variable node counts per batch -> autotune thrash
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
        
    model = SpatiotemporalGNN().to(device)

    if args.finetune_from and os.path.exists(args.finetune_from):
        print(f"  >> Loading pre-trained weights from: {args.finetune_from}")
        pretrained = torch.load(args.finetune_from, map_location=device, weights_only=True)
        model.load_state_dict(pretrained, strict=False)
        print("     Loaded successfully.")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=1e-5)

    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    criterion_class = nn.BCEWithLogitsLoss()

    # ------------------------------------------------------------------
    # Resume from checkpoint
    # ------------------------------------------------------------------
    start_epoch = 0
    best_val_loss = float('inf')

    if args.resume and os.path.exists(checkpoint_path):
        start_epoch, best_val_loss = load_checkpoint(
            checkpoint_path, model, optimizer, scheduler, scaler, device)
    elif args.resume:
        print("  >> --resume requested but no checkpoint found. Starting fresh.")

    if start_epoch >= args.epochs:
        print(f"Already completed {start_epoch} epochs. Nothing to do.")
        return

    # ------------------------------------------------------------------
    # Graceful shutdown handler
    # ------------------------------------------------------------------
    shutdown_requested = [False]

    def handle_shutdown(signum, frame):
        sig_name = signal.Signals(signum).name
        print(f"\n[SHUTDOWN] Received {sig_name}. Saving emergency checkpoint...")
        save_checkpoint(checkpoint_path, model, optimizer, scheduler, scaler,
                        max(start_epoch, 0), best_val_loss, is_emergency=True)
        torch.save(model.state_dict(),
                    args.model_path.replace(".pt", "_emergency.pt"))
        shutdown_requested[0] = True
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    print(f"\nTraining on {device} (AMP: {use_amp}) for epochs {start_epoch + 1}..{args.epochs}"
          f" ({len(train_loader)} batches/epoch)")

    oom_count = 0

    for epoch in range(start_epoch, args.epochs):
        t_epoch = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        model.train()
        total_loss = 0.0
        batches_ok = 0

        for batch_idx, batch in enumerate(train_loader):
            try:
                batch = batch.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast('cuda', enabled=use_amp):
                    class_logits, energy_pred, energy_logvar = model(
                        batch.x, batch.edge_index, batch.batch, return_uncertainty=True)

                    loss_c = criterion_class(
                        class_logits.view(-1), batch.y_class.view(-1))

                    gamma_mask = (batch.y_class.view(-1) == 1.0)
                    if gamma_mask.any():
                        y_true = batch.y_energy.view(-1)[gamma_mask]
                        y_pred = energy_pred.view(-1)[gamma_mask]
                        log_var = energy_logvar.view(-1)[gamma_mask]

                        w_all = compute_event_containment_weights(batch.x, batch.batch)
                        w_gamma = w_all[gamma_mask]
                        w_gamma = w_gamma / w_gamma.mean().clamp(min=1e-6)

                        sq_err = (y_pred - y_true) ** 2
                        nll_e = 0.5 * torch.exp(-log_var) * sq_err + 0.5 * log_var
                        huber_e = nn.functional.smooth_l1_loss(
                            y_pred, y_true, reduction='none', beta=0.12)
                        loss_e = (w_gamma * (0.25 * nll_e + 2.0 * huber_e)).mean()
                        loss = loss_c + 5.0 * loss_e
                    else:
                        loss = loss_c

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()

                total_loss += loss.item()
                batches_ok += 1

            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" in str(e).lower() or "CUDA" in str(e):
                    oom_count += 1
                    print(f"\n  [OOM] Batch {batch_idx + 1} caused CUDA OOM "
                          f"(total OOMs: {oom_count}). Skipping...")
                    optimizer.zero_grad(set_to_none=True)
                    batch = class_logits = energy_pred = energy_logvar = loss = loss_c = loss_e = None
                    y_true = y_pred = log_var = None
                    
                    if hasattr(scaler, '_per_optimizer_states'):
                        scaler._per_optimizer_states.clear()
                        
                    torch.cuda.empty_cache()
                    gc.collect()
                    continue
                else:
                    raise

            if (batch_idx + 1) % 200 == 0:
                print(f"  Batch {batch_idx + 1}/{len(train_loader)} "
                      f"| Cur Loss: {loss.item():.4f}")

        train_loss = total_loss / max(batches_ok, 1)

        # ------------------------------------------------------------------
        # Validation loop
        # ------------------------------------------------------------------
        model.eval()
        val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for data in val_loader:
                data = data.to(device, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=use_amp):
                    class_logits, energy_pred = model(
                        data.x, data.edge_index, data.batch)
                    loss_c = criterion_class(
                        class_logits.view(-1), data.y_class.view(-1))
                    gamma_mask = (data.y_class.view(-1) == 1.0)
                    if gamma_mask.any():
                        w_all = compute_event_containment_weights(data.x, data.batch)
                        w_gamma = w_all[gamma_mask]
                        w_gamma = w_gamma / w_gamma.mean().clamp(min=1e-6)
                        huber_e = nn.functional.smooth_l1_loss(
                            energy_pred.view(-1)[gamma_mask],
                            data.y_energy.view(-1)[gamma_mask],
                            reduction='none',
                            beta=0.12)
                        loss = loss_c + 10.0 * (w_gamma * huber_e).mean()
                    else:
                        loss = loss_c
                val_loss += loss.item() * data.num_graphs
                val_count += data.num_graphs

        val_loss = val_loss / max(val_count, 1)

        epoch_dt = time.perf_counter() - t_epoch
        peak_res_mb = (torch.cuda.max_memory_reserved() / 1048576.0) if torch.cuda.is_available() else 0.0
        print(f"Epoch {epoch + 1:03d} | Train Loss: {train_loss:.4f} "
              f"| Val Loss: {val_loss:.4f} | Time: {epoch_dt:.1f}s "
              f"| Peak VRAM Reserved: {peak_res_mb:.0f} MB"
              + (f" | OOMs skipped: {oom_count}" if oom_count else ""))

        scheduler.step()

        # ------------------------------------------------------------------
        # Checkpointing
        # ------------------------------------------------------------------
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print(f"*** New best validation loss! Saving to {best_model_path}")
            os.makedirs(os.path.dirname(best_model_path) or '.', exist_ok=True)
            torch.save(model.state_dict(), best_model_path)

        save_checkpoint(checkpoint_path, model, optimizer, scheduler, scaler,
                        epoch, best_val_loss)

        pause_path = os.path.join(args.root, "PAUSE_TRAINING")
        if os.path.exists(pause_path):
            print(f"  >> Pause sentinel detected ({pause_path}). Stopping cleanly after epoch {epoch + 1}.")
            return

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nTraining complete! Best val loss: {best_val_loss:.4f}")
    if oom_count:
        print(f"  Total CUDA OOM batches recovered: {oom_count}")

    # Fit prior-independent EnergyCalibrator strictly on the Calibration split
    if os.path.isfile(best_model_path) and len(val_idx) >= 20:
        from recon.energy_calibration import EnergyCalibrator
        model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
        model.eval()
        cal_pe, cal_te, cal_c = [], [], []
        with torch.no_grad():
            for data in val_loader:
                data = data.to(device, non_blocking=True)
                _, e_pred = model(data.x, data.edge_index, data.batch)
                cal_pe.extend(e_pred.view(-1).cpu().numpy())
                cal_te.extend(data.y_energy.view(-1).cpu().numpy())
                cal_c.extend(data.y_class.view(-1).cpu().numpy())
        cal_g = np.asarray(cal_c) == 1.0
        if int(np.sum(cal_g)) >= 20:
            cal = EnergyCalibrator(method="pchip", debias_endpoints=True)
            cal.fit(np.asarray(cal_pe)[cal_g], np.asarray(cal_te)[cal_g])
            cal_path = os.path.splitext(best_model_path)[0] + "_calibrator.pt"
            torch.save(cal, cal_path)
            print(f"Saved calibration-split EnergyCalibrator to {cal_path}")


if __name__ == '__main__':
    train_networks()
