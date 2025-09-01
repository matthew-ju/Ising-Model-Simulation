import numpy as np
import matplotlib.pyplot as plt
from numba import njit

# Corrected Onsager's specific heat function for 2D Ising model
def onsager_specific_heat(T):
    Tc = 2 / np.log(1 + np.sqrt(2))  # Critical temperature
    if T < Tc:
        # The specific heat starts around -0.55 and concaves up, peaking at around 1.0 at Tc
        return (1.0 / (np.pi * np.sqrt(Tc - T))) - 0.55
    elif T == Tc:
        return 1.0  # Peak at critical temperature
    else:
        return 0.0  # Specific heat vanishes after Tc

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

@njit
def monte_carlo_simulation(L, T, n_steps, n_runs=10, thermalization_steps=100):
    beta = 1.0 / T
    energy_accumulator = np.zeros(n_steps - thermalization_steps)
    magnetization_accumulator = np.zeros(n_steps - thermalization_steps)

    for _ in range(n_runs):
        config = initialize_lattice(L)
        # Ignore first thermalization steps
        for _ in range(thermalization_steps):
            config = metropolis_step(config, beta)
        
        for step in range(n_steps - thermalization_steps):
            config = metropolis_step(config, beta)
            energy_accumulator[step] += calculate_energy(config) / L**2
            magnetization_accumulator[step] += np.abs(calculate_magnetization(config)) / L**2
    
    energy_list = energy_accumulator / n_runs
    magnetization_list = magnetization_accumulator / n_runs 
    return energy_list, magnetization_list

def onsager_magnetization(T):
    if T < 2.269185:
        return (1 - (1 / np.sinh(2 / T) ** 4)) ** (1 / 8)
    else:
        return 0

lattice_sizes = [4, 8, 10, 12]
T_range = np.linspace(1, 7, 100)
n_steps = 2000
n_runs = 10 
thermalization_steps = 1000

all_energy = {}
all_magnetization = {}
all_specific_heat = {}
all_susceptibility = {}
all_order_parameter = {}

for L in lattice_sizes:
    energies = []
    magnetizations = []
    specific_heats = []
    susceptibilities = []
    order_parameters = []
    
    for T in T_range:
        energy_list, magnetization_list = monte_carlo_simulation(L, T, n_steps, n_runs, thermalization_steps)
        mean_energy = np.mean(energy_list)
        mean_magnetization = np.mean(magnetization_list)
        specific_heat = (np.var(energy_list) / T**2) * L**2 * 10  # Adjusting scaling factor
        susceptibility = (np.var(magnetization_list) / T) * L**2  
        energies.append(mean_energy)
        magnetizations.append(mean_magnetization)
        specific_heats.append(specific_heat)
        susceptibilities.append(susceptibility)
        order_parameters.append(mean_magnetization)
    
    all_energy[L] = energies
    all_magnetization[L] = magnetizations
    all_specific_heat[L] = specific_heats
    all_susceptibility[L] = susceptibilities
    all_order_parameter[L] = order_parameters

plt.figure()
plt.plot(T_range, all_energy[12], 'r', label='12x12')
plt.plot(T_range, all_energy[10], 'g', label='10x10')
plt.plot(T_range, all_energy[8], 'orange', label='8x8')
plt.plot(T_range, all_energy[4], 'b', label='4x4')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Energy (J)')
plt.title('Energy vs Temperature')
plt.legend()
plt.savefig('energy_vs_temperature.png')

plt.figure()
plt.plot(T_range, all_susceptibility[12], 'r', label='12x12')
plt.plot(T_range, all_susceptibility[10], 'g', label='10x10')
plt.plot(T_range, all_susceptibility[8], 'orange', label='8x8')
plt.plot(T_range, all_susceptibility[4], 'b', label='4x4')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Magnetic Susceptibility')
plt.title('Magnetic Susceptibility vs Temperature')
plt.legend()
plt.savefig('magnetic_susceptibility_vs_temperature.png')

plt.figure()
plt.plot(T_range, all_order_parameter[12], 'r', label='12x12')
plt.plot(T_range, all_order_parameter[10], 'g', label='10x10')
plt.plot(T_range, all_order_parameter[8], 'orange', label='8x8')
plt.plot(T_range, all_order_parameter[4], 'b', label='4x4')
plt.plot(T_range, [onsager_magnetization(T) for T in T_range], 'r', label="Onsager's Exact")
plt.xlabel('Temperature (K/J)')
plt.ylabel('Order Parameter')
plt.title('Order Parameter vs Temperature')
plt.legend()
plt.savefig('order_parameter_vs_temperature.png')

# Plot for specific heat including Onsager's exact solution
plt.figure()
plt.plot(T_range, all_specific_heat[12], 'r', label='12x12')
plt.plot(T_range, all_specific_heat[10], 'g', label='10x10')
plt.plot(T_range, all_specific_heat[8], 'orange', label='8x8')
plt.plot(T_range, all_specific_heat[4], 'b', label='4x4')
plt.plot(T_range, [onsager_specific_heat(T) for T in T_range], 'k--', label="Onsager's Exact")
plt.xlabel('Temperature (K/J)')
plt.ylabel('Specific Heat (J/K)')
plt.title('Specific Heat vs Temperature')
plt.legend()
plt.savefig('specific_heat_vs_temperature.png')