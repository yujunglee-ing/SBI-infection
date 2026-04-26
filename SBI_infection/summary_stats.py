"""
summary_stats.py
================
Summary statistics for the adaptive-network SIR model.

Based on the official simulator from:
  https://github.com/alexxthiery/SBI_infection

Simulator output format (per replicate):
  - infected_fraction : np.ndarray shape (201,)
  - rewire_counts     : np.ndarray shape (201,)
  - degree_histogram  : np.ndarray shape (31,)
      degree_histogram[d] = number of nodes with degree d, for d=0..29
      degree_histogram[30] = nodes with degree >= 30

Design rationale
----------------
beta & gamma  are mainly identifiable from the infected-fraction time series.
rho           is mainly identifiable from rewiring counts + degree histogram.
Combining all three sources is essential to separate beta from rho:
  - beta low  → epidemic small, few S-I edges → few rewires
  - rho high  → epidemic suppressed, but many rewires occur in the process
"""

import numpy as np

STAT_NAMES = [
    'peak_frac', 'peak_time', 'final_frac', 'mean_frac', 'auc',
    'inf_p10', 'inf_p25', 'inf_p50', 'inf_p75', 'inf_p90',
    'growth_rate',
    'total_rewires', 'max_rewires', 'mean_rewires', 'rw_peak_time',
    'mean_deg', 'std_deg', 'skew_deg', 'frac_low_deg'
]


def summarise_one(infected_ts: np.ndarray,
                  rewire_ts: np.ndarray,
                  degree_hist: np.ndarray) -> np.ndarray:
    """
    Compute 19 summary statistics for a SINGLE replicate.

    Parameters
    ----------
    infected_ts  : shape (201,) – infected fraction at each time step
    rewire_ts    : shape (201,) – rewiring count at each time step
    degree_hist  : shape (31,)  – degree histogram at final time step

    Returns
    -------
    stats : np.ndarray of shape (19,)
    """
    T = len(infected_ts) - 1   # 200
    N = degree_hist.sum()      # 200

    # ── Infected fraction features (11) ───────────────────────────────────
    peak_frac  = infected_ts.max()
    peak_idx   = infected_ts.argmax()
    peak_time  = float(peak_idx) / T
    final_frac = infected_ts[-1]
    mean_frac  = infected_ts.mean()
    auc        = np.trapezoid(infected_ts) / T

    inf_pcts   = np.percentile(infected_ts, [10, 25, 50, 75, 90])

    growth_rate = (peak_frac - infected_ts[0]) / peak_idx if peak_idx > 0 else 0.0

    # ── Rewiring features (4) ─────────────────────────────────────────────
    total_rewires = float(rewire_ts.sum())
    max_rewires   = float(rewire_ts.max())
    mean_rewires  = float(rewire_ts.mean())
    rw_peak_time  = float(rewire_ts.argmax()) / T

    # ── Degree histogram features (4) ─────────────────────────────────────
    degrees  = np.arange(31)
    weights  = degree_hist / N

    mean_deg = float(np.dot(degrees, weights))
    var_deg  = float(np.dot((degrees - mean_deg) ** 2, weights))
    std_deg  = float(np.sqrt(var_deg))
    skew_deg = float(np.dot(((degrees - mean_deg) / std_deg) ** 3, weights)) \
               if std_deg > 1e-8 else 0.0
    frac_low_deg = float(degree_hist[:6].sum() / N)  # degree <= 5

    return np.array([
        peak_frac, peak_time, final_frac, mean_frac, auc,
        *inf_pcts,
        growth_rate,
        total_rewires, max_rewires, mean_rewires, rw_peak_time,
        mean_deg, std_deg, skew_deg, frac_low_deg
    ], dtype=np.float64)


def summarise_multi(infected_matrix: np.ndarray,
                    rewire_matrix: np.ndarray,
                    degree_hist_matrix: np.ndarray) -> np.ndarray:
    """
    Aggregate summary statistics over R replicates.

    Parameters
    ----------
    infected_matrix    : shape (R, 201)
    rewire_matrix      : shape (R, 201)
    degree_hist_matrix : shape (R, 31)

    Returns
    -------
    stats : np.ndarray of shape (38,)
            = [mean of 19 per-rep stats, std of 19 per-rep stats]
    """
    R = infected_matrix.shape[0]
    per_rep = np.stack([
        summarise_one(infected_matrix[r], rewire_matrix[r], degree_hist_matrix[r])
        for r in range(R)
    ])  # (R, 19)
    return np.concatenate([per_rep.mean(axis=0), per_rep.std(axis=0)])


def summarise_sim(beta: float, gamma: float, rho: float,
                  R_sim: int = 10,
                  rng: np.random.Generator = None) -> np.ndarray:
    """
    Run R_sim replicates with the official simulator and return
    aggregated summary statistics (shape 38).
    """
    import sys, os
    # Support simulator.py at repo root OR inside SBI_infection/ subfolder
    _here = os.path.dirname(os.path.abspath(__file__))
    for _candidate in [_here, os.path.join(_here, 'SBI_infection')]:
        if _candidate not in sys.path:
            sys.path.insert(0, _candidate)
    from simulator import simulate

    if rng is None:
        rng = np.random.default_rng()

    inf_list, rw_list, deg_list = [], [], []
    for _ in range(R_sim):
        inf_ts, rw_ts, deg_hist = simulate(beta, gamma, rho, rng=rng)
        inf_list.append(inf_ts)
        rw_list.append(rw_ts)
        deg_list.append(deg_hist)

    return summarise_multi(
        np.array(inf_list),
        np.array(rw_list),
        np.array(deg_list)
    )
