import numpy as np
from numba import njit

@njit
def initialize_lattice(L: int, mode: str = "random", random_field: np.ndarray = None) -> np.ndarray:
    """Initialize spins based on the specified mode.
    
    Args:
        L: Lattice size.
        mode: "random", "ferro" (+1), or "field_aligned".
        random_field: Required for "field_aligned" mode.
    """
    if mode == "ferro":
        return np.ones((L, L), dtype=np.int32)
    elif mode == "field_aligned":
        if random_field is None:
            raise ValueError("random_field must be provided for field_aligned mode")
        lattice = np.empty((L, L), dtype=np.int32)
        for i in range(L):
            for j in range(L):
                rf_value = random_field[i * L + j]
                if rf_value > 0:
                    lattice[i, j] = 1
                elif rf_value < 0:
                    lattice[i, j] = -1
                else:
                    lattice[i, j] = 1 if np.random.rand() > 0.5 else -1
        return lattice
    else: # Default is random
        lattice = np.empty((L, L), dtype=np.int32)
        for i in range(L):
            for j in range(L):
                lattice[i, j] = 1 if np.random.rand() > 0.5 else -1
        return lattice

@njit
def calculate_energy(config: np.ndarray, L: int, random_field: np.ndarray = None) -> float:
    """Compute total RFIM energy."""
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
            if random_field is not None:
                E -= random_field[i * L + j] * spin
    return E / 4.0

@njit
def calculate_magnetization(config: np.ndarray) -> float:
    return np.sum(config)

@njit
def metropolis_step(
    config: np.ndarray,
    beta: float,
    L: int,
    random_field: np.ndarray = None,
) -> np.ndarray:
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
        if random_field is not None:
            delta_E += 2 * random_field[x * L + y] * spin
            
        if delta_E < 0 or np.random.rand() < np.exp(-delta_E * beta):
            config[x, y] *= -1
    return config

def collect_stats(
    L: int,
    T: float,
    n_steps: int,
    thermalization_steps: int,
    random_field: np.ndarray = None,
    init_mode: str = "random"
) -> tuple[float, float, float, float, np.ndarray]:
    beta = 1.0 / T
    config = initialize_lattice(L, mode=init_mode, random_field=random_field)
    production_steps = n_steps - thermalization_steps

    for _ in range(thermalization_steps):
        config = metropolis_step(config, beta, L, random_field)

    energy_acc = np.zeros(production_steps)
    magnetization_acc = np.zeros(production_steps)

    for step in range(production_steps):
        config = metropolis_step(config, beta, L, random_field)
        energy_acc[step] = calculate_energy(config, L, random_field) / L**2
        magnetization_acc[step] = np.abs(calculate_magnetization(config)) / L**2

    mean_energy = np.mean(energy_acc)
    mean_magnetization = np.mean(magnetization_acc)
    specific_heat = np.var(energy_acc) / T**2 * L**2
    susceptibility = np.var(magnetization_acc) / T * L**2

    return mean_energy, mean_magnetization, specific_heat, susceptibility, config
