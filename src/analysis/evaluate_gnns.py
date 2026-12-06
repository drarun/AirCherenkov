import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from sklearn.metrics import roc_auc_score, roc_curve

import sys
sys.path.insert(0, 'src')

from recon.gnn import SpatiotemporalGNN
from analysis.dataset import CherenkovDataset
from torch_geometric.loader import DataLoader

def evaluate():
    import sys
    model_path = 'data/spatiotemporal_gnn_v6.pt'
    data_root = 'data/corsika_crab_30deg' if os.path.isdir('data/corsika_crab_30deg') else 'data/train_large'
    force_recompute = '--force' in sys.argv
    if '--model' in sys.argv:
        m_idx = sys.argv.index('--model')
        if m_idx + 1 < len(sys.argv):
            model_path = sys.argv[m_idx + 1]
    if '--root' in sys.argv:
        r_idx = sys.argv.index('--root')
        if r_idx + 1 < len(sys.argv):
            data_root = sys.argv[r_idx + 1]

    model_tag = os.path.splitext(os.path.basename(model_path))[0]
    cache_path = f'data/eval_predictions_{model_tag}.npz'

    if os.path.exists(cache_path) and not force_recompute:
        print(f"Loading predictions from cache: {cache_path}...")
        data = np.load(cache_path)
        true_e = data['true_e']
        pred_e = data['pred_e']
        true_c = data['true_c']
        pred_c = data['pred_c']
    else:
        import json
        from torch.utils.data import Subset
        print(f"Running GNN inference on {data_root} with model: {model_path}...")
        dataset = CherenkovDataset(root=data_root)
        split_manifest = os.path.join(data_root, 'split_manifest.json')
        if os.path.isfile(split_manifest):
            with open(split_manifest, 'r', encoding='utf-8') as fh:
                test_indices = json.load(fh).get('test_indices', [])
            if test_indices:
                dataset = Subset(dataset, test_indices)
        loader = DataLoader(dataset, batch_size=64, shuffle=False, pin_memory=torch.cuda.is_available())
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        use_amp = torch.cuda.is_available()
        model = SpatiotemporalGNN().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.eval()
        
        true_e, pred_e = [], []
        true_c, pred_c = [], []
        
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=use_amp):
                    c_out, e_out = model(batch.x, batch.edge_index, batch.batch)
                
                true_e.extend(batch.y_energy.cpu().numpy())
                pred_e.extend(e_out.view(-1).float().cpu().numpy())
                
                true_c.extend(batch.y_class.cpu().numpy())
                pred_c.extend(torch.sigmoid(c_out).view(-1).float().cpu().numpy())
                
        true_e = np.array(true_e)
        pred_e = np.array(pred_e)
        true_c = np.array(true_c)
        pred_c = np.array(pred_c)
        
        os.makedirs('data', exist_ok=True)
        np.savez(cache_path, true_e=true_e, pred_e=pred_e, true_c=true_c, pred_c=pred_c)
        print(f"Saved predictions to cache: {cache_path}")

    cal_path = os.path.splitext(model_path)[0] + '_calibrator.pt'
    if os.path.isfile(cal_path):
        cal = torch.load(cal_path, map_location='cpu', weights_only=False)
        if getattr(cal, 'is_fitted', False):
            pred_e = np.asarray(cal.predict(pred_e), dtype=np.float64)

    # Filter to gamma-only events for energy analysis
    gamma_mask = (true_c == 1.0)
    te = true_e[gamma_mask]  # log10(E_true / GeV)
    pe = pred_e[gamma_mask]  # log10(E_reco / GeV)
    
    # Convert to linear energy for resolution/bias calculations
    E_true = 10**te  # GeV
    E_reco = 10**pe  # GeV
    
    # ========================================================================
    # Figure 1: Energy Reconstruction + ROC (existing, polished)
    # ========================================================================
    fig1, axes1 = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1a. Energy Migration (log-log scatter)
    ax = axes1[0]
    h = ax.hist2d(te, pe, bins=60, cmap='inferno', norm=LogNorm(), cmin=1)
    ax.plot([1.5, 5.0], [1.5, 5.0], 'w--', lw=2, alpha=0.8, label='Perfect reconstruction')
    ax.set_xlabel(r'True $\log_{10}(E\,/\,\mathrm{GeV})$', fontsize=13)
    ax.set_ylabel(r'Reconstructed $\log_{10}(E\,/\,\mathrm{GeV})$', fontsize=13)
    ax.set_title('Energy Migration Matrix (Gamma only)', fontsize=14)
    ax.legend(fontsize=11)
    fig1.colorbar(h[3], ax=ax, label='Counts')
    
    # 1b. ROC Curve
    ax = axes1[1]
    try:
        fpr, tpr, thresholds = roc_curve(true_c, pred_c)
        auc = roc_auc_score(true_c, pred_c)
        ax.plot(fpr, tpr, 'c-', lw=2, label=f'SpatiotemporalGNN (AUC = {auc:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        ax.set_xlabel('False Positive Rate (Hadron Leakage)', fontsize=13)
        ax.set_ylabel('True Positive Rate (Gamma Efficiency)', fontsize=13)
        ax.set_title('Gamma/Hadron Classification ROC', fontsize=14)
        ax.legend(fontsize=12)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.grid(True, alpha=0.3)
    except Exception as e:
        ax.set_title(f'ROC Failed: {str(e)}')
        
    fig1.tight_layout()
    fig1.savefig('data/evaluation.png', dpi=300)
    print("Saved data/evaluation.png")
    
    # ========================================================================
    # Figure 2: Energy Resolution & Bias vs True Energy
    # ========================================================================
    # Define energy bins (logarithmic)
    log_e_bins = np.linspace(np.min(te) - 0.05, np.max(te) + 0.05, 12)
    bin_centers = 0.5 * (log_e_bins[:-1] + log_e_bins[1:])
    
    # Fractional energy error: (E_reco - E_true) / E_true
    frac_error = (E_reco - E_true) / E_true
    
    resolutions = []
    biases = []
    res_errs = []
    bias_errs = []
    valid_centers = []
    
    for i in range(len(log_e_bins) - 1):
        mask = (te >= log_e_bins[i]) & (te < log_e_bins[i+1])
        if mask.sum() < 10:
            continue
        
        errors_in_bin = frac_error[mask]
        
        # Resolution: 68% containment half-width (robust to outliers and bias)
        q84 = np.percentile(errors_in_bin, 84)
        q16 = np.percentile(errors_in_bin, 16)
        resolution_68 = 0.5 * (q84 - q16)
        
        # Bias: median fractional error
        bias = np.median(errors_in_bin)
        
        # Bootstrap error estimates
        n_bootstrap = 200
        res_boot = []
        bias_boot = []
        for _ in range(n_bootstrap):
            sample = np.random.choice(errors_in_bin, size=len(errors_in_bin), replace=True)
            sorted_s = np.sort(np.abs(sample))
            idx_68_s = int(0.68 * len(sorted_s))
            res_boot.append(sorted_s[idx_68_s] if idx_68_s < len(sorted_s) else sorted_s[-1])
            bias_boot.append(np.median(sample))
        
        resolutions.append(resolution_68)
        biases.append(bias)
        res_errs.append(np.std(res_boot))
        bias_errs.append(np.std(bias_boot))
        valid_centers.append(bin_centers[i])
    
    valid_centers = np.array(valid_centers)
    resolutions = np.array(resolutions)
    biases = np.array(biases)
    res_errs = np.array(res_errs)
    bias_errs = np.array(bias_errs)
    
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))
    
    # 2a. Energy Resolution vs True Energy
    ax = axes2[0]
    ax.errorbar(10**valid_centers / 1000.0, resolutions * 100, yerr=res_errs * 100,
                fmt='o-', color='dodgerblue', capsize=4, markersize=6, lw=2,
                label='68% containment')
    ax.set_xscale('log')
    ax.set_xlabel(r'True Energy [TeV]', fontsize=13)
    ax.set_ylabel(r'Energy Resolution [%]', fontsize=13)
    ax.set_title('Energy Resolution vs True Energy', fontsize=14)
    # Realistic energy-dependent VERITAS benchmark curve
    # (Typically ~35% at 80 GeV, improving to ~15-17% in the TeV regime)
    benchmark_energies_tev = np.logspace(-1, 1.5, 50)
    # Simple parameterized fit representing VERITAS performance
    benchmark_res = np.sqrt(15.0**2 + (10.0 / np.sqrt(benchmark_energies_tev))**2)
    ax.plot(benchmark_energies_tev, benchmark_res, color='gray', linestyle='--', alpha=0.7, label='VERITAS benchmark')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, max(resolutions * 100) * 1.3])
    
    # 2b. Energy Bias vs True Energy
    ax = axes2[1]
    ax.errorbar(10**valid_centers / 1000.0, biases * 100, yerr=bias_errs * 100,
                fmt='s-', color='coral', capsize=4, markersize=6, lw=2,
                label='Median bias')
    ax.set_xscale('log')
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel(r'True Energy [TeV]', fontsize=13)
    ax.set_ylabel(r'Energy Bias [%]', fontsize=13)
    ax.set_title('Energy Bias vs True Energy', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    fig2.tight_layout()
    fig2.savefig('data/energy_performance.png', dpi=300)
    print("Saved data/energy_performance.png")
    
    # ========================================================================
    # Print Summary Statistics
    # ========================================================================
    overall_rmse = np.sqrt(np.mean((te - pe)**2))
    q84_overall = np.percentile(frac_error, 84)
    q16_overall = np.percentile(frac_error, 16)
    overall_res = 0.5 * (q84_overall - q16_overall) * 100
    overall_bias = np.median(frac_error) * 100
    
    print(f"\n{'='*50}")
    print(f"  Evaluation Summary")
    print(f"{'='*50}")
    print(f"  Gamma events evaluated:  {gamma_mask.sum()}")
    print(f"  Total events evaluated:  {len(true_c)}")
    print(f"  Energy RMSE (log10):     {overall_rmse:.3f}")
    print(f"  Median Energy Resolution: {overall_res:.1f}%")
    print(f"  Median Energy Bias:       {overall_bias:+.1f}%")
    try:
        print(f"  Classification AUC:      {auc:.3f}")
    except:
        pass
    print(f"{'='*50}")

if __name__ == '__main__':
    evaluate()
