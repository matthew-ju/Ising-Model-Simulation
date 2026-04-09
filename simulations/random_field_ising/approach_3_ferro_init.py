"""approach_3_ferro_init.py — RFIM Monte Carlo with ferromagnetic spin initialization.

Runs the Metropolis algorithm on a 48×48 Random Field Ising Model (RFIM)
lattice where all spins start in the fully ferromagnetic (all +1) state.
This "ferromagnetic quench" tests whether the system escapes the ferromagnetic
metastable basin or remains trapped there at low temperatures.

Multiple σ values (1.0, 1.05, 1.1, 2.0) are simulated.  Magnetization vs.
temperature curves and final spin configurations are saved as PNG files.

Usage
-----
    python approach_3_ferro_init.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numba import njit


# ── Simulation parameters ────────────────────────────────────────────────────
LATTICE_SIZE: int = 48
N_STEPS: int = 1_200_000
THERMALIZATION_STEPS: int = 200_000
DATA_FILE: str = "gaussian_data.xlsx"

# (sigma, gaussian_data column index) pairs to simulate
SIGMA_COL_PAIRS: list[tuple[float, int]] = [(2.0, 11), (1.1, 8), (1.05, 10), (1.0, 1)]
TEMPERATURE_HEATMAPS: list[float] = [1.2, 1.8, 2.0, 3.0]

T_RANGE_CRITICAL = np.linspace(2.0, 2.4, 80)
T_RANGE_NON_CRITICAL = np.concatenate(
    (np.linspace(1.0, 2.0, 90), np.linspace(2.4, 6.0, 45))
)
# ─────────────────────────────────────────────────────────────────────────────


def onsager_specific_heat(T: float) -> float:
    """Return Onsager's exact specific heat for the 2D Ising model.

    Valid in the thermodynamic limit on a square lattice with J = k_B = 1.
    Returns a finite sentinel of 1.0 exactly at the critical temperature.

    Args:
        T: Temperature in units where J = k_B = 1.

    Returns:
        Specific heat C per site.
    """
    Tc = 2 / np.log(1 + np.sqrt(2))
    if T < Tc:
        sinh_val = np.sinh(2 / T)
        return (
            (2 * (2 / T) ** 2)
            / (np.pi * sinh_val ** 4)
            * (np.log(1 + np.sqrt(2))) ** 2
        )
    elif T == Tc:
        return 1.0
    return 0.0


def onsager_magnetization(T: float) -> float:
    """Return Onsager's exact spontaneous magnetization for the 2D Ising model.

    Returns zero above the critical temperature T_c ≈ 2.269 (J = k_B = 1).

    Args:
        T: Temperature in units where J = k_B = 1.

    Returns:
        Average magnetization per site ⟨|m|⟩ ∈ [0, 1].
    """
    if T < 2.269185:
        return (1 - (1 / np.sinh(2 / T) ** 4)) ** (1 / 8)
    return 0.0


@njit
def initialize_lattice(L: int) -> np.ndarray:
    """Create a fully ferromagnetic initial spin configuration (all spins +1).

    This "ferromagnetic quench" biases the initial state toward the highest-
    magnetization configuration.  It reveals whether the random field can
    disorder the system or whether it remains trapped near the ferromagnetic
    ground state.

    Args:
        L: Linear lattice size; the returned array has shape (L, L).

    Returns:
        2-D integer array of shape (L, L) with all values set to +1.
    """
    return np.ones((L, L), dtype=np.int32)


@njit
def calculate_energy(config: np.ndarray, L: int, random_field: np.ndarray) -> float:
    """Compute the total RFIM energy of a spin configuration.

    H = -J Σ_{⟨i,j⟩} s_i s_j  -  Σ_i h_i s_i,

    with J = 1 and periodic boundary conditions.

    Args:
        config: 2-D spin array of shape (L, L) with values in {-1, +1}.
        L: Linear lattice size.
        random_field: Flat 1-D field array of length L².

    Returns:
        Total energy of the configuration in units of J.
    """
    E = 0.0
    for i in range(L):
        for j in range(L):
            spin = config[i, j]
            neighbors = (
                config[(i + 1) % L, j]
                + config[i, (j + 1) % L]
                + config[(i - 1) % L, j]
                + config[i, (j - 1) % L]
            )
            E -= spin * neighbors
            E -= random_field[i * L + j] * spin
    return E / 4.0


@njit
def calculate_magnetization(config: np.ndarray) -> float:
    """Compute the total (extensive) magnetization of a spin configuration.

    Args:
        config: 2-D spin array with values in {-1, +1}.

    Returns:
        Sum of all spins (not normalized by system size).
    """
    return np.sum(config)


@njit
def metropolis_step(
    config: np.ndarray,
    beta: float,
    L: int,
    random_field: np.ndarray,
) -> np.ndarray:
    """Perform one Monte Carlo sweep of the RFIM Metropolis algorithm.

    Attempts L² single-spin flip proposals, accepting each with probability
    min(1, exp(-ΔE · β)).

    Args:
        config: Current 2-D spin configuration, shape (L, L).
        beta: Inverse temperature 1/T (with k_B = J = 1).
        L: Linear lattice size.
        random_field: Flat 1-D field array of length L².

    Returns:
        Updated spin configuration (modified in-place by Numba).
    """
    for _ in range(L * L):
        x = np.random.randint(0, L)
        y = np.random.randint(0, L)
        spin = config[x, y]
        neighbors = (
            config[(x + 1) % L, y]
            + config[x, (y + 1) % L]
            + config[(x - 1) % L, y]
            + config[x, (y - 1) % L]
        )
        delta_E = 2 * spin * neighbors + 2 * random_field[x * L + y] * spin
        if delta_E < 0 or np.random.rand() < np.exp(-delta_E * beta):
            config[x, y] *= -1
    return config


def monte_carlo_collect_stats(
    L: int,
    T: float,
    n_steps: int,
    thermalization_steps: int,
    random_field: np.ndarray,
) -> tuple[float, float, float, float, np.ndarray]:
    """Thermalise the RFIM and collect thermodynamic observables.

    Args:
        L: Linear lattice size.
        T: Temperature (k_B = J = 1).
        n_steps: Total sweep count (thermalization + production).
        thermalization_steps: Number of warm-up sweeps to discard.
        random_field: Flat 1-D quenched field array of length L².

    Returns:
        Tuple of (mean_energy_per_site, mean_|m|_per_site, specific_heat,
        susceptibility, final_config).
    """
    beta = 1.0 / T
    config = initialize_lattice(L)
    production_steps = n_steps - thermalization_steps

    for _ in range(thermalization_steps):
        config = metropolis_step(config, beta, L, random_field)

    energy_acc = np.zeros(production_steps)
    magnetization_acc = np.zeros(production_steps)

    for step in range(production_steps):
        config = metropolis_step(config, beta, L, random_field)
        energy_acc[step] = calculate_energy(config, L, random_field) / L**2
        magnetization_acc[step] = np.abs(calculate_magnetization(config)) / L**2

        if (step + 1) % 100_000 == 0:
            print(
                f"  Step {step + 1}/{production_steps} | T={T:.2f}"
                f" | <E>={np.mean(energy_acc[:step+1]):.4f}"
                f" | <|m|>={np.mean(magnetization_acc[:step+1]):.4f}"
            )

    mean_energy = np.mean(energy_acc)
    mean_magnetization = np.mean(magnetization_acc)
    specific_heat = np.var(energy_acc) / T**2 * L**2
    susceptibility = np.var(magnetization_acc) / T * L**2

    return mean_energy, mean_magnetization, specific_heat, susceptibility, config


def monte_carlo_simulation(
    L: int,
    T: float,
    n_steps: int,
    thermalization_steps: int = 2000,
    random_field: np.ndarray | None = None,
) -> tuple[float, float, float, float, np.ndarray]:
    """Thin wrapper around :func:`monte_carlo_collect_stats`.

    Args:
        L: Linear lattice size.
        T: Temperature (k_B = J = 1).
        n_steps: Total sweep count (thermalization + production).
        thermalization_steps: Warm-up sweeps to discard (default 2 000).
        random_field: Flat 1-D quenched field array of length L².

    Returns:
        Same 5-tuple as :func:`monte_carlo_collect_stats`.
    """
    return monte_carlo_collect_stats(L, T, n_steps, thermalization_steps, random_field)


def run_simulation() -> None:
    """Execute the full temperature sweep for all σ values and save results."""
    random_field_data = pd.read_excel(DATA_FILE, header=None).values
    T_range = np.sort(np.concatenate((T_RANGE_NON_CRITICAL, T_RANGE_CRITICAL)))

    results: dict[float, dict] = {}

    for sigma, col in SIGMA_COL_PAIRS:
        random_field_sigma = random_field_data[:, col] * sigma
        all_energy, all_magnetization, all_specific_heat, all_susceptibility, all_order = (
            [], [], [], [], []
        )

        for T in T_range:
            e, m, c, chi, final_config = monte_carlo_simulation(
                LATTICE_SIZE, T, N_STEPS, THERMALIZATION_STEPS,
                random_field_sigma.flatten(),
            )
            all_energy.append(e)
            all_magnetization.append(m)
            all_specific_heat.append(c)
            all_susceptibility.append(chi)
            all_order.append(m)

        results[sigma] = {
            "energy": all_energy,
            "magnetization": all_magnetization,
            "specific_heat": all_specific_heat,
            "susceptibility": all_susceptibility,
            "final_config": final_config,
        }
        print(f"Simulation completed: σ = {sigma}")

    for sigma in [2.0, 1.1, 1.05, 1.0]:
        final_config = results[sigma]["final_config"]
        plt.imshow(final_config, cmap="bwr", vmin=-1, vmax=1)
        plt.title(f"Final Spin Config (48×48) | σ={sigma}, T={T_range[0]:.1f}")
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(f"third_spin_model_sigma_{sigma}.png", dpi=150)
        plt.close()

    for T_heatmap in TEMPERATURE_HEATMAPS:
        _, _, _, _, final_config = monte_carlo_simulation(
            LATTICE_SIZE, T_heatmap, N_STEPS, THERMALIZATION_STEPS,
            random_field_data[:, 1].flatten() * 1.0,
        )
        plt.imshow(final_config, cmap="bwr", vmin=-1, vmax=1)
        plt.title(f"Final Spin Config (48×48) | σ=1, T={T_heatmap}")
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(f"third_spin_model_sigma_1_T_{T_heatmap}.png", dpi=150)
        plt.close()

    plt.figure()
    colors = {2.0: "b", 1.1: "m", 1.05: "g", 1.0: "r"}
    for sigma in [2.0, 1.1, 1.05, 1.0]:
        plt.plot(T_range, results[sigma]["magnetization"], colors[sigma], label=f"σ={sigma}")
    plt.xlabel("Temperature (k_B T / J)")
    plt.ylabel("Magnetization ⟨|m|⟩")
    plt.title("RFIM Magnetization vs Temperature — Approach 3 (Ferromagnetic Init)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("third_magnetization_v_temperature_sigma_comparison.png", dpi=150)
    plt.close()
    print("All plots saved.")


if __name__ == "__main__":
    run_simulation()
