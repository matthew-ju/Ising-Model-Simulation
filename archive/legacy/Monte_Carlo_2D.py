import numpy as np
import matplotlib.pyplot as plt
from numba import njit

@njit
def initialize_lattice(L):
    lattice = np.empty((L, L), dtype=np.int64)
    for i in range(L):
        for j in range(L):
            lattice[i, j] = 1 if np.random.rand() > 0.5 else -1
    return lattice

@njit
def calculate_energy(config):
    E = 0
    L = config.shape[0]
    for i in range(L):
        for j in range(L):
            spin = config[i, j]
            neighbors = config[(i+1) % L, j] + config[i, (j+1) % L] + config[(i-1) % L, j] + config[i, (j-1) % L]
            E -= spin * neighbors
    return E / 4.0  # Normalize

@njit
def calculate_magnetization(config):
    return np.sum(config)

@njit
def metropolis_step(config, beta):
    L = config.shape[0]
    for _ in range(L * L):
        x = np.random.randint(0, L)
        y = np.random.randint(0, L)
        spin = config[x, y]
        neighbors = config[(x+1) % L, y] + config[x, (y+1) % L] + config[(x-1) % L, y] + config[x, (y-1) % L]
        delta_E = 2 * spin * neighbors
        if delta_E < 0 or np.random.rand() < np.exp(-delta_E * beta):
            config[x, y] *= -1
    return config

def monte_carlo_simulation(L, T, n_steps, thermalization_steps=1000, print_interval=100000):
    beta = 1.0 / T
    config = initialize_lattice(L)

    # Ignore first thermalization steps
    for _ in range(thermalization_steps):
        config = metropolis_step(config, beta)
    
    energy_accumulator = np.zeros(n_steps - thermalization_steps)
    magnetization_accumulator = np.zeros(n_steps - thermalization_steps)
    
    for step in range(n_steps - thermalization_steps):
        config = metropolis_step(config, beta)
        energy_accumulator[step] = calculate_energy(config) / L**2
        magnetization_accumulator[step] = np.abs(calculate_magnetization(config)) / L**2
        
        if (step + 1) % print_interval == 0:
            mean_energy = np.mean(energy_accumulator[:step + 1])
            mean_magnetization = np.mean(magnetization_accumulator[:step + 1])
            specific_heat = np.var(energy_accumulator[:step + 1]) / T**2 * L**2
            print(f"Step {step + 1} of {n_steps - thermalization_steps}:")
            print(f"Mean Energy: {mean_energy}")
            print(f"Mean Magnetization: {mean_magnetization}")
            print(f"Specific Heat: {specific_heat}")

    mean_energy = np.mean(energy_accumulator)
    mean_magnetization = np.mean(magnetization_accumulator)
    specific_heat = np.var(energy_accumulator) / T**2 * L**2
    
    return float(mean_energy), float(mean_magnetization), float(specific_heat)

def onsager_magnetization(T):
    if T < 2.269185:
        return (1 - (1 / np.sinh(2 / T) ** 4)) ** (1 / 8)
    else:
        return 0

lattice_sizes = [24]  # Running on one size for simplicity
T_range = np.concatenate([np.linspace(1.5, 2.0, 60), np.linspace(2.0, 2.4, 100), np.linspace(2.4, 4.5, 40)])  # Increased detail around Tc
n_steps = 1100000  # Larger number of steps for better statistics
thermalization_steps = 100000

all_energy = {}
all_magnetization = {}
all_specific_heat = {}

for L in lattice_sizes:
    energies = []
    magnetizations = []
    specific_heats = []
    
    for T in T_range:
        print(f"Running simulation for L={L}, T={T}")
        mean_energy, mean_magnetization, specific_heat = monte_carlo_simulation(L, T, n_steps, thermalization_steps)
        energies.append(mean_energy)
        magnetizations.append(mean_magnetization)
        specific_heats.append(specific_heat)
    
    all_energy[L] = energies
    all_magnetization[L] = magnetizations
    all_specific_heat[L] = specific_heats

plt.figure()
plt.plot(T_range, all_energy[12], 'r', label='12x12')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Energy (J)')
plt.title('Energy vs Temperature')
plt.legend()
plt.grid(True)
plt.savefig('energy_vs_temperature.png')

plt.figure()
plt.plot(T_range, all_magnetization[12], 'b', label='12x12')
plt.plot(T_range, [onsager_magnetization(T) for T in T_range], 'r--', label="Onsager's Exact")
plt.xlabel('Temperature (K/J)')
plt.ylabel('Magnetization (M)')
plt.title('Magnetization vs Temperature')
plt.legend()
plt.grid(True)
plt.savefig('magnetization_vs_temperature.png')

plt.figure()
plt.plot(T_range, all_specific_heat[12], 'g', label='12x12')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Specific Heat (Cv)')
plt.title('Specific Heat vs Temperature')
plt.legend()
plt.grid(True)
plt.savefig('specific_heat_vs_temperature.png')
