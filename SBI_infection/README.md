# SBI for Epidemic Parameter Inference on Adaptive Networks

Final project for **ST3247 Simulation**, National University of Singapore.  
Instructor: Alexandre Thiéry

## Overview

This repository implements Simulation-Based Inference (SBI) to estimate the unknown parameters (β, γ, ρ) of a stochastic SIR epidemic model on an adaptive (rewiring) contact network. The likelihood of this model is intractable due to the exponentially large latent network state space, making classical inference methods infeasible. Three ABC (Approximate Bayesian Computation) methods are implemented and compared.

## Model

A population of N = 200 agents on an Erdős–Rényi network G(200, 0.05), simulated for T = 200 discrete time steps. At each step:

1. **Infection**: each susceptible neighbour of an infected agent becomes infected with probability β
2. **Recovery**: each infected agent (excluding those just infected this step) recovers with probability γ  
3. **Rewiring**: for each S–I edge, with probability ρ the susceptible agent breaks the link and reconnects to a random non-neighbour

| Parameter | Meaning | Prior |
|-----------|---------|-------|
| β | Infection probability per S–I edge per step | Uniform(0.05, 0.50) |
| γ | Recovery probability per infected agent per step | Uniform(0.02, 0.20) |
| ρ | Rewiring probability per S–I edge per step | Uniform(0.00, 0.80) |

## Results

Posterior estimates from three methods (posterior mean ± std, 90% credible interval):

| Parameter | Rejection ABC | Regression Adj. | SMC-ABC |
|-----------|--------------|-----------------|---------|
| β | 0.219 ± 0.075 [0.107, 0.355] | 0.142 ± 0.011 [0.120, 0.157] | 0.150 ± 0.018 [0.125, 0.181] |
| γ | 0.098 ± 0.027 [0.066, 0.157] | 0.079 ± 0.004 [0.073, 0.085] | 0.079 ± 0.007 [0.070, 0.090] |
| ρ | 0.340 ± 0.134 [0.094, 0.533] | 0.293 ± 0.011 [0.273, 0.312] | 0.293 ± 0.022 [0.256, 0.332] |

## Repository Structure

```
├── simulator.py         # Official simulator (from alexxthiery/SBI_infection)
├── summary_stats.py     # 19 summary statistics per replicate (38 total)
├── data_loader.py       # Load observed CSVs + compute normalisation constants
├── abc_rejection.py     # Section 2: Rejection ABC
├── abc_advanced.py      # Section 4: Regression Adjustment + SMC-ABC
├── analysis.py          # All report figures
└── data/
    ├── infected_timeseries.csv
    ├── rewiring_timeseries.csv
    └── final_degree_histograms.csv
```

## Setup

```bash
pip install numpy scipy matplotlib pandas
```

Python 3.8+ required. No additional dependencies.

## Reproducing the Analysis

### Step 1 — Rejection ABC

```bash
python abc_rejection.py
```

Runs 1,100 prior simulations (R_sim=5 replicates each), accepts top 10%.  
Output: `results/abc_rejection_samples.npy`, `results/fig_rejection_posterior.png`

### Step 2 — Advanced Methods

```bash
python abc_advanced.py
```

Runs Regression Adjustment (post-processing of Step 1) and SMC-ABC.  
Output: `results/abc_regression_adjusted.npy`, `results/smc_final.npy`, comparison figures

### Step 3 — All Report Figures

```bash
python analysis.py
```

Generates all figures used in the report. Output saved to `results/`.

## Summary Statistics

19 summary statistics are computed per replicate and aggregated (mean + std) across R_sim replicates, giving 38 statistics total:

| Group | Statistics | Informative for |
|-------|-----------|-----------------|
| Infected fraction | Peak fraction, peak time, final fraction, mean, AUC, quantiles (10/25/50/75/90th), growth rate | β, γ |
| Rewiring counts | Total rewires, max rewires, mean rewires, peak timing | ρ (strongly) |
| Final degree dist. | Mean degree, std, skewness, fraction low-degree nodes | ρ, β |

**Key design choice**: rewiring and degree statistics are essential for separating β from ρ, since both can suppress the epidemic but through different mechanisms.

## Distance Function

Normalised mean absolute distance:

```
d(s_sim, s_obs) = mean_k { |s_sim[k] - s_obs[k]| / σ[k] }
```

where σ[k] is estimated from 200 pilot simulations under the prior.

## References

- Beaumont, Zhang & Balding (2002). *Genetics* 162(4).
- Marjoram et al. (2003). *PNAS* 100(26).
- Sisson, Fan & Tanaka (2007). *PNAS* 104(6).
- Beaumont et al. (2009). *Biometrika* 96(4).
- Wood (2010). *Nature* 466(7310).
- Anthropic (2025). Claude Sonnet 4.5 [Large language model]. https://claude.ai
