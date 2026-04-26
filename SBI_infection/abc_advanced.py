"""
abc_advanced.py
===============
Advanced ABC methods for the adaptive-network SIR model.

1. Regression Adjustment  (Beaumont, Zhang & Balding 2002)
2. SMC-ABC                (Sisson, Fan & Tanaka 2007)

Usage
-----
    python abc_advanced.py
"""

import os, sys, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summary_stats import summarise_sim
from data_loader import load_observed_summaries
from abc_rejection import (sample_prior, normalised_distance,
                           plot_posterior, PRIOR_BOUNDS, PARAM_NAMES)

os.makedirs('results', exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════
# 1. REGRESSION ADJUSTMENT
# ══════════════════════════════════════════════════════════════════════════

def regression_adjustment(accepted, s_sims_accepted, s_obs, s_std):
    """
    Post-process ABC samples with local linear regression.

    For each parameter theta_k, fit:
        theta_k = alpha_k + B_k . (s_sim - s_obs) / s_std
    then adjust:
        theta_k* = theta_k - B_k . (s_sim - s_obs) / s_std

    Parameters
    ----------
    accepted           : (n, 4)  – [beta, gamma, rho, dist]
    s_sims_accepted    : (n, 38) – simulated summaries for accepted particles
    s_obs, s_std       : (38,)

    Returns
    -------
    adjusted : (n, 4)
    """
    n = len(accepted)
    adjusted = accepted.copy()

    mask = s_std > 1e-10
    X = (s_sims_accepted[:, mask] - s_obs[mask]) / s_std[mask]  # (n, d)
    X_aug = np.column_stack([np.ones(n), X])                     # (n, d+1)

    for k in range(3):
        y = accepted[:, k]
        coeff, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
        correction = X_aug @ coeff - coeff[0]    # fitted effect (no intercept)
        adjusted[:, k] = y - correction

        # Clip to prior support
        lo, hi = PRIOR_BOUNDS[k]
        adjusted[:, k] = np.clip(adjusted[:, k], lo, hi)

    return adjusted


def run_regression_adjustment(s_obs, s_std,
                               n_sim=5000, acceptance_rate=0.10,
                               r_sim=5, seed=42, verbose=True):
    """Run rejection ABC and apply regression adjustment."""
    rng = np.random.default_rng(seed)
    thetas, s_sims, dists = [], [], []

    t0 = time.time()
    print(f"  Collecting {n_sim} simulations ...")
    for i in range(n_sim):
        theta = sample_prior(rng)
        s_sim = summarise_sim(*theta, R_sim=r_sim, rng=rng)
        d = normalised_distance(s_sim, s_obs, s_std)
        thetas.append(theta)
        s_sims.append(s_sim)
        dists.append(d)
        if verbose and (i + 1) % 500 == 0:
            print(f"    [{i+1}/{n_sim}]  {time.time()-t0:.0f}s")

    thetas = np.array(thetas)
    s_sims = np.array(s_sims)
    dists  = np.array(dists)

    n_accept  = max(1, int(n_sim * acceptance_rate))
    idx       = np.argsort(dists)[:n_accept]

    raw      = np.column_stack([thetas[idx], dists[idx]])
    s_acc    = s_sims[idx]
    adjusted = regression_adjustment(raw, s_acc, s_obs, s_std)

    if verbose:
        print(f"\n  Raw      means: beta={raw[:,0].mean():.4f}  "
              f"gamma={raw[:,1].mean():.4f}  rho={raw[:,2].mean():.4f}")
        print(f"  Adjusted means: beta={adjusted[:,0].mean():.4f}  "
              f"gamma={adjusted[:,1].mean():.4f}  rho={adjusted[:,2].mean():.4f}")

    return raw, adjusted


# ══════════════════════════════════════════════════════════════════════════
# 2. SMC-ABC
# ══════════════════════════════════════════════════════════════════════════

def _prior_in_bounds(theta):
    for k, (lo, hi) in enumerate(PRIOR_BOUNDS):
        if not (lo <= theta[k] <= hi):
            return False
    return True


def run_smc_abc(s_obs, s_std,
                n_particles=300, n_gen=6,
                r_sim=5, seed=42,
                alpha=0.5, verbose=True):
    """
    Sequential Monte Carlo ABC with adaptive tolerance schedule.

    At each generation, epsilon is set as the alpha-quantile of the
    previous generation's distances. Particles are perturbed with a
    Gaussian kernel (bandwidth = 2 * std of current particles).

    Returns
    -------
    history : list of np.ndarray, each shape (n_particles, 4)
              [beta, gamma, rho, distance] per generation
    """
    rng = np.random.default_rng(seed)

    def dist(s_sim):
        return normalised_distance(s_sim, s_obs, s_std)

    # ── Generation 0: sample from prior ──────────────────────────────────
    if verbose:
        print("  Generation 0 (prior) ...")
    particles = np.array([sample_prior(rng) for _ in range(n_particles)])
    dists     = np.array([dist(summarise_sim(*p, R_sim=r_sim, rng=rng))
                          for p in particles])
    weights   = np.ones(n_particles) / n_particles
    epsilon   = np.percentile(dists, 100 * alpha)

    history = [np.column_stack([particles, dists])]
    if verbose:
        print(f"    epsilon = {epsilon:.4f}")

    # ── Subsequent generations ─────────────────────────────────────────
    for gen in range(1, n_gen):
        sigma = 2.0 * particles.std(axis=0) + 1e-8

        new_particles = np.empty_like(particles)
        new_dists     = np.empty(n_particles)
        n_tries_total = 0

        for i in range(n_particles):
            accepted = False
            while not accepted:
                n_tries_total += 1
                anc = rng.choice(n_particles, p=weights)
                theta_star = particles[anc] + rng.normal(0, sigma)

                if not _prior_in_bounds(theta_star):
                    continue

                d = dist(summarise_sim(*theta_star, R_sim=r_sim, rng=rng))
                if d < epsilon:
                    new_particles[i] = theta_star
                    new_dists[i]     = d
                    accepted = True

        # Update importance weights
        log_kernel = -0.5 * ((new_particles[:, None, :] - particles[None, :, :]) / sigma) ** 2
        log_kernel = log_kernel.sum(axis=2)           # (n_new, n_old)
        denom = (weights * np.exp(log_kernel - log_kernel.max(axis=1, keepdims=True))).sum(axis=1)
        new_weights = 1.0 / (denom + 1e-300)
        new_weights /= new_weights.sum()

        ess     = 1.0 / (new_weights ** 2).sum()
        epsilon = np.percentile(new_dists, 100 * alpha)

        particles = new_particles
        weights   = new_weights
        dists     = new_dists

        history.append(np.column_stack([particles, dists]))

        if verbose:
            print(f"  Generation {gen}: epsilon={epsilon:.4f}  "
                  f"ESS={ess:.0f}/{n_particles}  "
                  f"tries/particle={n_tries_total/n_particles:.1f}")

    return history


def plot_smc_convergence(history, save_path=None):
    """Show posterior concentration across SMC generations."""
    n_gen = len(history)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    cmap = plt.cm.Blues
    for g, samples in enumerate(history):
        color = cmap(0.3 + 0.7 * g / max(n_gen - 1, 1))
        for k, ax in enumerate(axes):
            ax.hist(samples[:, k], bins=25, density=True,
                    alpha=0.45, color=color, label=f'Gen {g}')
            ax.set_xlabel(PARAM_NAMES[k], fontsize=12)
            ax.set_ylabel('Density', fontsize=10)

    for k, ax in enumerate(axes):
        ax.set_title(f'SMC: {PARAM_NAMES[k]}', fontsize=11)
        ax.legend(fontsize=7, ncol=2)

    plt.suptitle('SMC-ABC: Posterior Concentration Across Generations',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_method_comparison(rejection, adjusted, smc_final, save_path=None):
    """Overlay posteriors from all three methods."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    colors  = ['#1976D2', '#388E3C', '#F57C00']
    methods = ['Rejection ABC', 'Regression Adj.', 'SMC-ABC (final)']
    samples_list = [rejection, adjusted, smc_final]

    for ax_idx, ax in enumerate(axes):
        for m_idx, (samps, color, method) in enumerate(
                zip(samples_list, colors, methods)):
            ax.hist(samps[:, ax_idx], bins=30, density=True,
                    alpha=0.55, color=color, label=method)
        ax.set_xlabel(PARAM_NAMES[ax_idx], fontsize=12)
        ax.set_ylabel('Density', fontsize=10)
        ax.set_title(f'Posterior: {PARAM_NAMES[ax_idx]}', fontsize=11)
        ax.legend(fontsize=8)

    plt.suptitle('Comparison of ABC Methods', fontsize=13, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    plt.close(fig)


if __name__ == '__main__':
    print("=== Advanced ABC Methods ===\n")
    print("Loading observed data ...")
    s_obs, s_std = load_observed_summaries()

    # ── 1. Regression Adjustment ─────────────────────────────────────────
    print("\n--- Regression Adjustment ABC ---")
    raw, adj = run_regression_adjustment(s_obs, s_std,
                                         n_sim=5000,
                                         acceptance_rate=0.10,
                                         r_sim=5, seed=42)
    np.save('results/abc_regression_raw.npy', raw)
    np.save('results/abc_regression_adjusted.npy', adj)
    plot_posterior(adj, title='Regression-Adjusted Posterior',
                   save_path='results/fig_regression_posterior.png')

    # ── 2. SMC-ABC ───────────────────────────────────────────────────────
    print("\n--- SMC-ABC ---")
    history = run_smc_abc(s_obs, s_std,
                          n_particles=300, n_gen=6,
                          r_sim=5, seed=42)
    for g, samp in enumerate(history):
        np.save(f'results/smc_gen{g}.npy', samp)

    plot_smc_convergence(history,
                         save_path='results/fig_smc_convergence.png')

    # ── 3. Comparison plot ───────────────────────────────────────────────
    rejection = np.load('results/abc_rejection_samples.npy')
    plot_method_comparison(rejection, adj, history[-1],
                           save_path='results/fig_method_comparison.png')

    print("\nFinal SMC posterior:")
    final = history[-1]
    for k, name in enumerate(['beta', 'gamma', 'rho']):
        print(f"  {name}: {final[:,k].mean():.4f} ± {final[:,k].std():.4f}")

    print("\nDone.")
