"""
data_loader.py
==============
Load the observed CSV data from the professor's repository and compute
observed summary statistics + normalisation constants.

Data files (from https://github.com/alexxthiery/SBI_infection):
  infected_timeseries.csv    : replicate_id, time, infected_fraction
  rewiring_timeseries.csv    : replicate_id, time, rewire_count
  final_degree_histograms.csv: replicate_id, degree (0-30), count

Observed data dimensions:
  - 40 replicates
  - 201 time steps (t = 0 .. 200)
  - 31 degree bins (d = 0 .. 30)
"""

import os
import numpy as np
import pandas as pd

# Data directory: supports two layouts
#   Layout A (cloned professor repo inside this repo): SBI_infection/data/
#   Layout B (data folder at repo root):               data/
_here = os.path.dirname(os.path.abspath(__file__))
_layout_a = os.path.join(_here, 'SBI_infection', 'data')
_layout_b = os.path.join(_here, 'data')
DATA_DIR = _layout_a if os.path.isdir(_layout_a) else _layout_b

T = 200   # time steps
N = 200   # population size
R = 40    # number of observed replicates
D = 31    # degree bins (0..30)


def load_raw_data(data_dir: str = DATA_DIR):
    """
    Load all three CSV files into numpy arrays.

    Returns
    -------
    infected_matrix    : np.ndarray shape (40, 201)
    rewire_matrix      : np.ndarray shape (40, 201)
    degree_hist_matrix : np.ndarray shape (40, 31)
    """
    inf_df = pd.read_csv(os.path.join(data_dir, 'infected_timeseries.csv'))
    rew_df = pd.read_csv(os.path.join(data_dir, 'rewiring_timeseries.csv'))
    deg_df = pd.read_csv(os.path.join(data_dir, 'final_degree_histograms.csv'))

    n_reps = inf_df['replicate_id'].nunique()  # 40

    # ── infected fraction matrix (40, 201) ───────────────────────────────
    infected_matrix = np.zeros((n_reps, T + 1), dtype=np.float64)
    for rep_id, grp in inf_df.groupby('replicate_id'):
        grp = grp.sort_values('time')
        infected_matrix[int(rep_id)] = grp['infected_fraction'].values

    # ── rewiring count matrix (40, 201) ──────────────────────────────────
    rewire_matrix = np.zeros((n_reps, T + 1), dtype=np.float64)
    for rep_id, grp in rew_df.groupby('replicate_id'):
        grp = grp.sort_values('time')
        rewire_matrix[int(rep_id)] = grp['rewire_count'].values

    # ── degree histogram matrix (40, 31) ─────────────────────────────────
    # Each CSV row: replicate_id, degree (0-30), count
    degree_hist_matrix = np.zeros((n_reps, D), dtype=np.float64)
    for rep_id, grp in deg_df.groupby('replicate_id'):
        grp = grp.sort_values('degree')
        for _, row in grp.iterrows():
            degree_hist_matrix[int(rep_id), int(row['degree'])] = row['count']

    return infected_matrix, rewire_matrix, degree_hist_matrix


def load_observed_summaries(data_dir: str = DATA_DIR,
                             n_pilot: int = 200,
                             r_pilot: int = 3,
                             seed: int = 0):
    """
    Compute observed summary statistics and pilot-based normalisation.

    Parameters
    ----------
    n_pilot : number of prior draws for pilot run
    r_pilot : simulator replicates per pilot draw
    seed    : random seed for pilot run

    Returns
    -------
    s_obs : np.ndarray shape (38,) – observed summary statistics
    s_std : np.ndarray shape (38,) – std of each stat under prior
                                     (used for distance normalisation)
    """
    from summary_stats import summarise_multi, summarise_sim

    inf_mat, rew_mat, deg_mat = load_raw_data(data_dir)
    s_obs = summarise_multi(inf_mat, rew_mat, deg_mat)

    # Pilot simulations to estimate the spread of each summary under prior
    rng = np.random.default_rng(seed)
    pilot_stats = []
    print(f"Running {n_pilot} pilot simulations for normalisation ...")
    for i in range(n_pilot):
        beta  = rng.uniform(0.05, 0.50)
        gamma = rng.uniform(0.02, 0.20)
        rho   = rng.uniform(0.00, 0.80)
        s = summarise_sim(beta, gamma, rho, R_sim=r_pilot, rng=rng)
        pilot_stats.append(s)
        if (i + 1) % 50 == 0:
            print(f"  pilot {i+1}/{n_pilot}")

    pilot_stats = np.array(pilot_stats)           # (n_pilot, 38)
    s_std = pilot_stats.std(axis=0)
    s_std = np.where(s_std < 1e-10, 1.0, s_std)  # avoid division by zero

    return s_obs, s_std
