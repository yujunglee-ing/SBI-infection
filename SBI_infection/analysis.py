"""
analysis.py
===========
Generate all figures used in the report.

Run AFTER abc_rejection.py and abc_advanced.py have produced their outputs.

Figures produced
----------------
  fig_observed_data.png       – infected fraction, rewiring counts, degree dist
  fig_summary_sensitivity.png – which stats are informative for which params
  fig_stats_comparison.png    – posterior under different summary stat sets
  fig_method_comparison.png   – rejection vs regression adj vs SMC
"""

import os, sys, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import load_raw_data, DATA_DIR
from summary_stats import summarise_sim, STAT_NAMES
from abc_rejection import PARAM_NAMES

os.makedirs('results', exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════
# Figure 1 – Observed data
# ══════════════════════════════════════════════════════════════════════════

def fig_observed_data():
    inf_mat, rew_mat, deg_mat = load_raw_data()
    T  = inf_mat.shape[1] - 1   # 200
    ts = np.arange(T + 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Panel A: infected fraction
    ax = axes[0]
    for r in range(inf_mat.shape[0]):
        ax.plot(ts, inf_mat[r], alpha=0.2, color='steelblue', lw=0.8)
    ax.plot(ts, inf_mat.mean(axis=0), color='navy', lw=2.5, label='Mean')
    ax.set_xlabel('Time step', fontsize=11)
    ax.set_ylabel('Infected fraction', fontsize=11)
    ax.set_title('(A) Infected fraction', fontsize=12)
    ax.legend()

    # Panel B: rewiring counts
    ax = axes[1]
    for r in range(rew_mat.shape[0]):
        ax.plot(ts, rew_mat[r], alpha=0.2, color='darkorange', lw=0.8)
    ax.plot(ts, rew_mat.mean(axis=0), color='saddlebrown', lw=2.5, label='Mean')
    ax.set_xlabel('Time step', fontsize=11)
    ax.set_ylabel('Rewire count', fontsize=11)
    ax.set_title('(B) Rewiring counts', fontsize=12)
    ax.legend()

    # Panel C: degree histograms
    ax = axes[2]
    degrees = np.arange(31)
    for r in range(deg_mat.shape[0]):
        ax.plot(degrees, deg_mat[r] / deg_mat[r].sum(),
                alpha=0.2, color='seagreen', lw=0.8)
    mean_hist = deg_mat.mean(axis=0)
    ax.plot(degrees, mean_hist / mean_hist.sum(),
            color='darkgreen', lw=2.5, label='Mean')
    ax.set_xlabel('Degree', fontsize=11)
    ax.set_ylabel('Fraction of nodes', fontsize=11)
    ax.set_title('(C) Final degree distribution', fontsize=12)
    ax.legend()

    plt.tight_layout()
    path = 'results/fig_observed_data.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════
# Figure 2 – Summary statistic sensitivity
# ══════════════════════════════════════════════════════════════════════════

def fig_summary_sensitivity(n_pilot=150, r_sim=3, seed=1):
    """
    Absolute Pearson correlation between each summary stat and each param.
    Vary one param at a time, fix others at mid-prior values.
    """
    rng = np.random.default_rng(seed)
    rng_b = np.random.default_rng(seed + 10)
    rng_g = np.random.default_rng(seed + 20)
    rng_r = np.random.default_rng(seed + 30)

    betas  = np.random.default_rng(seed+1).uniform(0.05, 0.50, n_pilot)
    gammas = np.random.default_rng(seed+2).uniform(0.02, 0.20, n_pilot)
    rhos   = np.random.default_rng(seed+3).uniform(0.00, 0.80, n_pilot)

    print("  Varying beta ...")
    stats_b = np.array([summarise_sim(betas[i],  0.08, 0.30, R_sim=r_sim, rng=rng_b)
                        for i in range(n_pilot)])
    print("  Varying gamma ...")
    stats_g = np.array([summarise_sim(0.20, gammas[i], 0.30, R_sim=r_sim, rng=rng_g)
                        for i in range(n_pilot)])
    print("  Varying rho ...")
    stats_r = np.array([summarise_sim(0.20,  0.08, rhos[i], R_sim=r_sim, rng=rng_r)
                        for i in range(n_pilot)])

    # Use only the first 19 (means)
    corr_b = np.array([np.corrcoef(betas,  stats_b[:, k])[0, 1] for k in range(19)])
    corr_g = np.array([np.corrcoef(gammas, stats_g[:, k])[0, 1] for k in range(19)])
    corr_r = np.array([np.corrcoef(rhos,   stats_r[:, k])[0, 1] for k in range(19)])

    x = np.arange(19)
    w = 0.28
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x - w, np.abs(corr_b), w, label=r'|corr with $\beta$|',  color='#1976D2')
    ax.bar(x,     np.abs(corr_g), w, label=r'|corr with $\gamma$|', color='#388E3C')
    ax.bar(x + w, np.abs(corr_r), w, label=r'|corr with $\rho$|',   color='#F57C00')
    ax.set_xticks(x)
    ax.set_xticklabels(STAT_NAMES, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('|Pearson correlation|', fontsize=11)
    ax.set_title('Summary Statistic Sensitivity to Each Parameter', fontsize=12)
    ax.legend(fontsize=10)
    plt.tight_layout()

    path = 'results/fig_summary_sensitivity.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════
# Figure 3 – Effect of summary statistic choice on posterior
# ══════════════════════════════════════════════════════════════════════════

def fig_stats_comparison():
    """
    Compare posteriors when using different subsets of summary statistics.
    Requires abc_rejection_samples.npy to already exist.
    """
    # This figure is generated inside abc_rejection.py when run with
    # different stat subsets. Here we just show a placeholder or
    # load results if they exist.
    paths = {
        'All stats (38)':         'results/abc_rejection_samples.npy',
        'No rewiring stats':      'results/abc_no_rewiring.npy',
        'No degree stats':        'results/abc_no_degree.npy',
    }
    available = {k: v for k, v in paths.items() if os.path.exists(v)}
    if not available:
        print("  Skipping stats comparison (run abc_rejection.py first)")
        return

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    colors = ['#1976D2', '#E53935', '#FF6F00']
    for c_idx, (label, fpath) in enumerate(available.items()):
        samps = np.load(fpath)
        for k, ax in enumerate(axes):
            ax.hist(samps[:, k], bins=25, density=True,
                    alpha=0.55, color=colors[c_idx], label=label)

    for k, ax in enumerate(axes):
        ax.set_xlabel(PARAM_NAMES[k], fontsize=12)
        ax.set_ylabel('Density', fontsize=10)
        ax.set_title(f'Posterior: {PARAM_NAMES[k]}', fontsize=11)
        ax.legend(fontsize=8)

    plt.suptitle('Effect of Summary Statistic Choice on Posterior',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    path = 'results/fig_stats_comparison.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=== Generating analysis figures ===\n")

    print("1. Observed data ...")
    fig_observed_data()

    print("\n2. Summary statistic sensitivity ...")
    fig_summary_sensitivity(n_pilot=150, r_sim=3)

    print("\n3. Stats comparison ...")
    fig_stats_comparison()

    print("\nDone. All figures saved to results/")
