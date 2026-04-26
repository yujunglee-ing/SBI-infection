"""
abc_rejection.py
================
Rejection ABC for the adaptive-network SIR model.

Algorithm
---------
1. Draw (beta, gamma, rho) ~ Uniform prior
2. Simulate R_sim replicates; compute summary statistics s_sim
3. Compute normalised distance: d = mean_k { |s_sim[k] - s_obs[k]| / sigma[k] }
4. Accept if d is in the top `acceptance_rate` fraction of all draws

Usage
-----
    python abc_rejection.py
"""

import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summary_stats import summarise_sim
from data_loader import load_observed_summaries

os.makedirs('results', exist_ok=True)

# ── Prior bounds ───────────────────────────────────────────────────────────
PRIOR_BOUNDS = [
    (0.05, 0.50),   # beta
    (0.02, 0.20),   # gamma
    (0.00, 0.80),   # rho
]
PARAM_NAMES = [r'$\beta$', r'$\gamma$', r'$\rho$']


def sample_prior(rng):
    return np.array([rng.uniform(lo, hi) for lo, hi in PRIOR_BOUNDS])


def normalised_distance(s_sim, s_obs, s_std):
    mask = s_std > 1e-10
    return np.mean(np.abs(s_sim[mask] - s_obs[mask]) / s_std[mask])


def run_abc_rejection(s_obs, s_std,
                      n_sim=5000,
                      acceptance_rate=0.10,
                      r_sim=5,
                      seed=42,
                      verbose=True):
    """
    Run rejection ABC.

    Returns
    -------
    accepted : np.ndarray shape (n_accept, 4)
               columns: [beta, gamma, rho, distance]
    """
    rng = np.random.default_rng(seed)
    thetas, dists = [], []

    t0 = time.time()
    for i in range(n_sim):
        theta = sample_prior(rng)
        s_sim = summarise_sim(*theta, R_sim=r_sim, rng=rng)
        d = normalised_distance(s_sim, s_obs, s_std)
        thetas.append(theta)
        dists.append(d)
        if verbose and (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            print(f"  [{i+1:5d}/{n_sim}]  elapsed: {elapsed:.0f}s")

    thetas = np.array(thetas)   # (n_sim, 3)
    dists  = np.array(dists)    # (n_sim,)

    # Accept top `acceptance_rate` fraction
    n_accept  = max(1, int(n_sim * acceptance_rate))
    threshold = np.percentile(dists, 100 * acceptance_rate)
    idx       = np.argsort(dists)[:n_accept]

    accepted = np.column_stack([thetas[idx], dists[idx]])

    if verbose:
        print(f"\n  Threshold epsilon = {threshold:.4f}")
        print(f"  Accepted {len(accepted)} / {n_sim} samples")
        print(f"  Posterior means: "
              f"beta={accepted[:,0].mean():.4f}  "
              f"gamma={accepted[:,1].mean():.4f}  "
              f"rho={accepted[:,2].mean():.4f}")

    return accepted


def plot_posterior(samples, title='ABC Posterior',
                   true_params=None, save_path=None):
    """
    Marginal histograms + pairwise scatter plots.
    samples : shape (n, 4) – columns [beta, gamma, rho, dist]
    """
    params = samples[:, :3]
    fig = plt.figure(figsize=(11, 9))
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.4)

    for i in range(3):
        for j in range(3):
            ax = fig.add_subplot(gs[i, j])
            if i == j:
                ax.hist(params[:, i], bins=30, color='#2196F3',
                        edgecolor='white', alpha=0.85, density=True)
                ax.set_xlabel(PARAM_NAMES[i], fontsize=11)
                ax.set_ylabel('Density', fontsize=9)
                if true_params is not None:
                    ax.axvline(true_params[i], color='#E53935',
                               lw=2, ls='--', label='True')
                    ax.legend(fontsize=8)
            elif j < i:
                ax.scatter(params[:, j], params[:, i],
                           alpha=0.3, s=8, color='#1565C0')
                ax.set_xlabel(PARAM_NAMES[j], fontsize=10)
                ax.set_ylabel(PARAM_NAMES[i], fontsize=10)
                if true_params is not None:
                    ax.axvline(true_params[j], color='#E53935', lw=1.5, ls='--')
                    ax.axhline(true_params[i], color='#E53935', lw=1.5, ls='--')
            else:
                ax.axis('off')

    fig.suptitle(title, fontsize=13, fontweight='bold')
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    plt.close(fig)


if __name__ == '__main__':
    print("=== Rejection ABC ===\n")
    print("Loading observed data and computing normalisation ...")
    s_obs, s_std = load_observed_summaries()

    print("\nRunning rejection ABC (n_sim=5000, acceptance=10%) ...")
    accepted = run_abc_rejection(s_obs, s_std,
                                 n_sim=5000,
                                 acceptance_rate=0.10,
                                 r_sim=5,
                                 seed=42)

    np.save('results/abc_rejection_samples.npy', accepted)
    print("Saved: results/abc_rejection_samples.npy")

    plot_posterior(accepted,
                   title='Rejection ABC Posterior',
                   save_path='results/fig_rejection_posterior.png')
    print("Done.")
