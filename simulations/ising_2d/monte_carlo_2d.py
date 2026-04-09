"""monte_carlo_2d.py — Metropolis Monte Carlo simulation of the 2D Ising model.

Runs a single-spin-flip Metropolis algorithm on a square lattice of linear
size L across a range of temperatures, collecting thermodynamic observables
(energy, magnetization, specific heat, magnetic susceptibility).  Results are
compared against Onsager's exact analytic solution.

The hot Monte Carlo kernel (``metropolis_step``) is JIT-compiled with Numba
for performance.  Typical wall-clock time for L=48 with 1.6 M sweeps is
several hours on a modern laptop.

Usage
-----
    python monte_carlo_2d.py
"""

import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange


# ── Simulation parameters ────────────────────────────────────────────────────
LATTICE_SIZES: list[int] = [48]
N_STEPS: int = 1_600_000
THERMALIZATION_STEPS: int = 200_000

T_RANGE_CRITICAL = np.linspace(2.0, 2.4, 80)
T_RANGE_NON_CRITICAL = np.concatenate(
    (np.linspace(0.5, 2.0, 90), np.linspace(2.4, 7.0, 80))
)
# ─────────────────────────────────────────────────────────────────────────────


# ── Analytic (Onsager) reference solutions ───────────────────────────────────

def onsager_specific_heat(T: float) -> float:
    """Return Onsager's exact specific heat for the 2D Ising model.

    Valid in the thermodynamic limit on a square lattice with J = k_B = 1.
    The expression diverges logarithmically at T_c; a finite sentinel of 1.0
    is returned exactly at criticality.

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
    else:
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


# ── Numba-accelerated simulation kernels ─────────────────────────────────────

@njit
def initialize_lattice(L: int) -> np.ndarray:
    """Create a random initial spin configuration.

    Args:
        L: Linear lattice size.  The returned array has shape (L, L).

    Returns:
        2-D integer array with values drawn uniformly from {-1, +1}.
    """
    return np.random.choice(np.array([1, -1]), size=(L, L))


@njit
def calculate_energy(config: np.ndarray, L: int) -> float:
    """Compute the total energy of a pure 2D Ising configuration.

    Uses periodic boundary conditions and the standard nearest-neighbour
    Hamiltonian H = -J Σ s_i s_j (with J = 1).  Each bond is counted once,
    achieved by dividing the raw sum by 4 (each site contributes to 4 bonds,
    each counted twice for its two endpoints).

    Args:
        config: 2-D spin array with values in {-1, +1}, shape (L, L).
        L: Linear lattice size.

    Returns:
        Total energy of the configuration (extensive, not per site).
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
    return E / 4.0


@njit
def calculate_magnetization(config: np.ndarray) -> float:
    """Compute the total (extensive) magnetization of a spin configuration.

    Args:
        config: 2-D spin array with values in {-1, +1}.

    Returns:
        Sum of all spins (not divided by system size).
    """
    return np.sum(config)


@njit
def metropolis_step(config: np.ndarray, beta: float, L: int) -> np.ndarray:
    """Perform one Monte Carlo sweep using the Metropolis-Hastings algorithm.

    Attempts L² single-spin flip proposals, accepting each with probability
    min(1, exp(-ΔE·β)).  The array is modified in-place by Numba.

    Args:
        config: Current 2-D spin configuration, shape (L, L).
        beta: Inverse temperature 1/T (with k_B = J = 1).
        L: Linear lattice size.

    Returns:
        Updated spin configuration (same object as ``config``).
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
        delta_E = 2 * spin * neighbors
        if delta_E < 0 or np.random.rand() < np.exp(-delta_E * beta):
            config[x, y] *= -1
    return config


# ── Measurement logic ────────────────────────────────────────────────────────

def monte_carlo_collect_stats(
    L: int,
    T: float,
    n_steps: int,
    thermalization_steps: int,
) -> tuple[float, float, float, float]:
    """Run the Metropolis algorithm and collect thermodynamic observables.

    Thermalises the system for ``thermalization_steps`` sweeps, then records
    per-sweep energy and |magnetization| for the remaining steps.  Standard
    fluctuation-dissipation relations are used to compute specific heat and
    susceptibility from the variance of the respective quantities.

    Args:
        L: Linear lattice size.
        T: Temperature (J = k_B = 1).
        n_steps: Total number of sweeps (thermalization + production).
        thermalization_steps: Number of discarded warm-up sweeps.

    Returns:
        Tuple of (mean_energy_per_site, mean_|m|_per_site, specific_heat, susceptibility).
    """
    beta = 1.0 / T
    config = initialize_lattice(L)
    production_steps = n_steps - thermalization_steps

    for _ in range(thermalization_steps):
        config = metropolis_step(config, beta, L)

    energy_acc = np.zeros(production_steps)
    magnetization_acc = np.zeros(production_steps)

    for step in range(production_steps):
        config = metropolis_step(config, beta, L)
        energy_acc[step] = calculate_energy(config, L) / L**2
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

    return mean_energy, mean_magnetization, specific_heat, susceptibility


def monte_carlo_simulation(
    L: int,
    T: float,
    n_steps: int,
    thermalization_steps: int = 2000,
) -> tuple[float, float, float, float]:
    """Thin wrapper around :func:`monte_carlo_collect_stats`.

    Provided so callers can import and invoke the simulation with a single
    function call, mirroring the interface of the RFIM approach scripts.

    Args:
        L: Linear lattice size.
        T: Temperature (J = k_B = 1).
        n_steps: Total sweep count (thermalization + production).
        thermalization_steps: Warm-up sweeps to discard (default 2 000).

    Returns:
        Tuple of (mean_energy_per_site, mean_|m|_per_site, specific_heat, susceptibility).
    """
    return monte_carlo_collect_stats(L, T, n_steps, thermalization_steps)


# ── Entry point ──────────────────────────────────────────────────────────────

def run_simulation() -> None:
    """Execute the full temperature sweep and produce result plots."""
    T_range = np.sort(np.concatenate((T_RANGE_NON_CRITICAL, T_RANGE_CRITICAL)))

    all_energy: dict[int, list[float]] = {}
    all_magnetization: dict[int, list[float]] = {}
    all_specific_heat: dict[int, list[float]] = {}
    all_susceptibility: dict[int, list[float]] = {}

    for L in LATTICE_SIZES:
        energies, magnetizations, specific_heats, susceptibilities = [], [], [], []

        for idx, T in enumerate(T_range):
            e, m, c, chi = monte_carlo_simulation(L, T, N_STEPS, THERMALIZATION_STEPS)
            energies.append(e)
            magnetizations.append(m)
            specific_heats.append(c)
            susceptibilities.append(chi)
            print(f"[{L}×{L}] Completed {idx + 1}/{len(T_range)} temperatures (T={T:.3f})")

        all_energy[L] = energies
        all_magnetization[L] = magnetizations
        all_specific_heat[L] = specific_heats
        all_susceptibility[L] = susceptibilities

    L = LATTICE_SIZES[-1]
    label = f"{L}×{L}"

    plt.figure()
    plt.plot(T_range, all_energy[L], "r", label=label)
    plt.xlabel("Temperature (k_B T / J)")
    plt.ylabel("Mean Energy per Site (J)")
    plt.title("Energy vs Temperature — 2D Ising Model")
    plt.legend()
    plt.tight_layout()
    plt.savefig("energy_vs_temperature.png", dpi=150)

    plt.figure()
    plt.plot(T_range, all_susceptibility[L], "r", label=label)
    plt.xlabel("Temperature (k_B T / J)")
    plt.ylabel("Magnetic Susceptibility χ")
    plt.title("Magnetic Susceptibility vs Temperature — 2D Ising Model")
    plt.legend()
    plt.tight_layout()
    plt.savefig("magnetic_susceptibility_vs_temperature.png", dpi=150)

    plt.figure()
    plt.plot(T_range, all_magnetization[L], "r", label=label)
    plt.plot(
        T_range,
        [onsager_magnetization(T) for T in T_range],
        "k--",
        label="Onsager (exact)",
    )
    plt.xlabel("Temperature (k_B T / J)")
    plt.ylabel("Order Parameter ⟨|m|⟩")
    plt.title("Magnetization vs Temperature — 2D Ising Model")
    plt.legend()
    plt.tight_layout()
    plt.savefig("order_parameter_vs_temperature.png", dpi=150)

    plt.figure()
    plt.plot(T_range, all_specific_heat[L], "r", label=label)
    plt.plot(
        T_range,
        [onsager_specific_heat(T) for T in T_range],
        "k--",
        label="Onsager (exact)",
    )
    plt.xlabel("Temperature (k_B T / J)")
    plt.ylabel("Specific Heat C")
    plt.title("Specific Heat vs Temperature — 2D Ising Model")
    plt.legend()
    plt.tight_layout()
    plt.savefig("specific_heat_vs_temperature.png", dpi=150)

    print("All plots saved.")


if __name__ == "__main__":
    run_simulation()
