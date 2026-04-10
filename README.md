# 2D Ising Model & Random Field Ising Model Simulation

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy)](https://numpy.org)
[![Numba](https://img.shields.io/badge/Numba-JIT_accelerated-00A3E0)](https://numba.pydata.org)
[![SciPy](https://img.shields.io/badge/SciPy-1.11%2B-8CAAE6?logo=scipy)](https://scipy.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Monte Carlo simulations and brute-force exact enumeration for the **2D Ising model** and the **Random Field Ising Model (RFIM)** on square lattices. Implemented in Python with Numba JIT-compiled hot loops for performance.

---

## Key Results

| Experiment | Key Finding |
|---|---|
| **2D Ising — finite-size scaling** | Phase transition sharpens and T_c converges toward Onsager's exact value (≈ 2.269 J/k_B) as L increases |
| **RFIM — disorder strength** | Critical temperature decreases monotonically with σ; for σ ≥ 1.1 the transition is strongly broadened |
| **RFIM — initialization dependence** | Field-aligned (Approach 1) and ferromagnetic (Approach 3) initializations find deeper energy minima at low T than random initialization (Approach 2), revealing metastable trapping |
| **Exact enumeration (5×5)** | Energy distribution of all 2²⁵ ≈ 33.5 M configurations is symmetric and near-Gaussian; random field breaks this symmetry and shifts the mean |

---

## Results Gallery

### 2D Ising Model

| Energy vs Temperature | Susceptibility vs Temperature |
|:---:|:---:|
| ![Energy vs T](figures/ising_2d/48N_energy_vs_temperature.png) | ![Susceptibility vs T](figures/ising_2d/48N_magnetic_susceptibility_vs_temperature.png) |

*Energy and susceptibility for a 48×48 lattice. The susceptibility peak marks T_c.*

### Random Field Ising Model

| Magnetization vs Temperature | Spin Configuration (σ = 1.1) |
|:---:|:---:|
| ![Magnetization vs T](figures/rfim/first_magnetization_v_temperature_sigma_comparison.png) | ![Spin Config σ=1.1](figures/rfim/first_spin_model_sigma_1.1.png) |

*Left: All three initialization approaches for multiple σ values. Right: Domain structure at T = 1.0, σ = 1.1 showing disorder-induced fragmentation.*

### Exact Enumeration

| Pure Energy Distribution | RFIM Energy Distribution (σ = 0.1) |
|:---:|:---:|
| ![Pure Energy](figures/exact_enumeration/pure_energy_distribution.png) | ![RFIM Energy](figures/exact_enumeration/sig_0.1_energy_dist_sing_realiz.png) |

*Complete energy density of states for the 5×5 lattice computed by brute force over all 2²⁵ configurations.*

---

## Project Structure

```
.
├── src/
│   └── ising/                 # Core library (logic, I/O, plotting)
│       ├── core.py            # Metropolis, Energy, JIT-loops
│       ├── thermodynamics.py  # Onsager exact solutions
│       ├── io.py              # Path and data management
│       └── plotting.py        # Reusable visualization functions
├── simulations/
│   ├── ising_2d/
│   │   └── monte_carlo_2d.py  # Pure 2D Ising MC sweep
│   └── rfim/                  # Standardized RFIM experiments
│       └── run_field_init.py  # Example of the new standardized script
├── exact_enumeration/
│   ├── pure_exact_calculation.py     # Pure Ising enumeration
│   ├── random_exact_calculation.py   # RFIM enumeration
│   └── generate_gaussian_dataset.py # Generate disorder datasets
├── data/
│   ├── gaussian_fields/       # Raw input datasets
│   └── results/               # Simulation Registry (organized by run)
│       └── rfim/
│           └── <sim_id>/      # Data and plots for a specific run
├── figures/                   # Curated result plots
├── requirements.txt
└── README.md
```

---

## Methodology

### Monte Carlo (Metropolis Algorithm)
Single-spin-flip Metropolis updates on a periodic L×L lattice. Each temperature point uses:
- **200 000** thermalization sweeps (discarded)
- **1 000 000–1 400 000** production sweeps for statistics

Observables are computed via fluctuation-dissipation relations:

```
C = Var(E) / (k_B T²)        # specific heat
χ = Var(|m|) / (k_B T)       # magnetic susceptibility
```

The inner loop is JIT-compiled with **Numba** (`@njit`), giving ~10× speedup over pure Python.

### Three RFIM Initialization Approaches
The equilibrium state of the RFIM depends on the initial condition due to the rugged energy landscape:

| Approach | Initial State | Physical Question |
|---|---|---|
| 1 — Field-aligned | s_i = sign(h_i) | Does the system find the field-preferred ground state? |
| 2 — Random | s_i ~ Uniform{±1} | Can an unbiased state reach equilibrium? |
| 3 — Ferromagnetic | s_i = +1 (all) | How strong must disorder be to break ferromagnetic order? |

### Exact Enumeration
For a **5×5 lattice** (2²⁵ = 33,554,432 configs), every spin state is iterated via `itertools.product` and its energy computed exactly. This gives the true density of states, from which moments (skewness, excess kurtosis) and tail probabilities are derived without sampling error.

---

## Setup

```bash
git clone https://github.com/matthew-ju/2D-Ising-Model-Simulation.git
cd 2D-Ising-Model-Simulation
pip install -r requirements.txt
```

---

## Running the Experiments

### Pure 2D Ising Model

```bash
python simulations/ising_2d/monte_carlo_2d.py
```

Runs a temperature sweep (T ∈ [0.5, 7.0], 250 points) for a 48×48 lattice and saves four plots.

### RFIM — Standardized Simulations
The new simulation scripts use the `ising` core library and organize results into a unique timestamped directory under `data/results/rfim/<sim_id>/`.

```bash
# Run the field-aligned initialization experiment
python simulations/rfim/run_field_init.py
```

Each run generates:
- `sim_data.xlsx`: Full tabular thermodynamic data.
- `configs/*.png`: Final spin configurations for each realization.
- `magnetization_v_T.png`: Summary plot for the entire simulation run.

### Exact Enumeration

```bash
# Pure Ising (no field)
python exact_enumeration/pure_exact_calculation.py

# RFIM — specify disorder realization and strength
python exact_enumeration/random_exact_calculation.py --sigma 1.0 --col 3 --input data/gaussian_fields/rfim_gaussian_data.xlsx
```

### Generating Datasets

```bash
# Generate 100 disorder realizations for a 5×5 lattice (25 sites × 100 cols)
python exact_enumeration/generate_gaussian_dataset.py --rows 25 --cols 100 --output data/gaussian_fields/rfim_gaussian_data.xlsx

# Reproducible with a fixed seed
python exact_enumeration/generate_gaussian_dataset.py --seed 42
```

---

## Dependencies

| Package | Role |
|---|---|
| `numpy` | Array operations, random number generation |
| `numba` | JIT compilation of Metropolis hot loops |
| `matplotlib` | Plotting simulation results |
| `scipy` | Statistical moments (skewness, kurtosis) |
| `pandas` | Data I/O (Excel read/write) |
| `openpyxl` | Excel backend for pandas |
