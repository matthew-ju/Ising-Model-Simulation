import numpy as np
import matplotlib.pyplot as plt
from numba import njit

def onsager_specific_heat(T):
    Tc = 2 / np.log(1 + np.sqrt(2)) 
    if T < Tc:
        k_B = 1
        J = 1
        sinh_val = np.sinh(2 / T)
        return (2 * (2 / T) ** 2) / (np.pi * sinh_val ** 4) * (np.log(1 + np.sqrt(2))) ** 2
    elif T == Tc:
        return 1.0 
    else:
        return 0.0

@njit
def initialize_lattice(L):
    lattice = np.empty((L, L), dtype=np.int64)
    for i in range(L):
        for j in range(L):
            lattice[i, j] = 1 if np.random.rand() > 0.5 else -1
    return lattice

@njit
def calculate_energy(config, boundary_condition='periodic'):
    E = 0
    L = config.shape[0]
    for i in range(L):
        for j in range(L):
            spin = config[i, j]
            if boundary_condition == 'periodic':
                neighbors = config[(i+1) % L, j] + config[i, (j+1) % L] + config[(i-1) % L, j] + config[i, (j-1) % L]
            elif boundary_condition == 'open':
                neighbors = 0
                if i + 1 < L:
                    neighbors += config[i+1, j]
                if i - 1 >= 0:
                    neighbors += config[i-1, j]
                if j + 1 < L:
                    neighbors += config[i, j+1]
                if j - 1 >= 0:
                    neighbors += config[i, j-1]
            E -= spin * neighbors
    return E / 4.0  # Normalize

@njit
def calculate_magnetization(config):
    return np.sum(config)

@njit
def metropolis_step(config, beta, boundary_condition='periodic'):
    L = config.shape[0]
    for _ in range(L * L):
        x = np.random.randint(0, L)
        y = np.random.randint(0, L)
        spin = config[x, y]
        if boundary_condition == 'periodic':
            neighbors = config[(x+1) % L, y] + config[x, (y+1) % L] + config[(x-1) % L, y] + config[x, (y-1) % L]
        elif boundary_condition == 'open':
            neighbors = 0
            if x + 1 < L:
                neighbors += config[x+1, y]
            if x - 1 >= 0:
                neighbors += config[x-1, y]
            if y + 1 < L:
                neighbors += config[x, y+1]
            if y - 1 >= 0:
                neighbors += config[x, y-1]
        
        delta_E = 2 * spin * neighbors
        if delta_E < 0 or np.random.rand() < np.exp(-delta_E * beta):
            config[x, y] *= -1
    return config

@njit
def monte_carlo_simulation_njit(L, T, n_steps, thermalization_steps, boundary_condition='periodic'):
    beta = 1.0 / T
    energy_accumulator = np.zeros(n_steps - thermalization_steps)
    magnetization_accumulator = np.zeros(n_steps - thermalization_steps)
    config = initialize_lattice(L)
    
    # Thermalize
    for _ in range(thermalization_steps):
        config = metropolis_step(config, beta, boundary_condition=boundary_condition)
    
    # Sampling after thermalization
    for step in range(n_steps - thermalization_steps):
        config = metropolis_step(config, beta, boundary_condition=boundary_condition)
        energy_accumulator[step] += calculate_energy(config, boundary_condition=boundary_condition) / L**2
        magnetization_accumulator[step] += np.abs(calculate_magnetization(config)) / L**2
    return energy_accumulator, magnetization_accumulator

def monte_carlo_simulation(L, T, n_steps, thermalization_steps=2000, boundary_condition='periodic'):
    energy_accumulator, magnetization_accumulator = monte_carlo_simulation_njit(L, T, n_steps, thermalization_steps, boundary_condition)
    energy_list = energy_accumulator
    magnetization_list = magnetization_accumulator 
    return energy_list, magnetization_list

def onsager_magnetization(T):
    if T < 2.269185:
        return (1 - (1 / np.sinh(2 / T) ** 4)) ** (1 / 8)
    else:
        return 0

lattice_sizes = [128]
T_range_critical = np.linspace(2.0, 2.4, 90)
T_range_non_critical = np.concatenate((np.linspace(1.0, 2.0, 30), np.linspace(2.4, 7.0, 50)))

T_range = np.concatenate((T_range_non_critical, T_range_critical))
T_range.sort()

n_steps = 1000000 
thermalization_steps = 100000
boundary_condition = 'periodic'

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
    
    for idx, T in enumerate(T_range):
        energy_list, magnetization_list = monte_carlo_simulation(L, T, n_steps, thermalization_steps, boundary_condition)
        mean_energy = np.mean(energy_list)
        mean_magnetization = np.mean(magnetization_list)
        specific_heat = (np.var(energy_list) / T**2) * L**2 * 10  # Adjusting scaling factor
        susceptibility = (np.var(magnetization_list) / T) * L**2  
        energies.append(mean_energy)
        magnetizations.append(mean_magnetization)
        specific_heats.append(specific_heat)
        susceptibilities.append(susceptibility)
        order_parameters.append(mean_magnetization)
        
        print(f"Completed {idx+1}/{len(T_range)} Temperatures")

    all_energy[L] = energies
    all_magnetization[L] = magnetizations
    all_specific_heat[L] = specific_heats
    all_susceptibility[L] = susceptibilities
    all_order_parameter[L] = order_parameters

plt.figure()
plt.plot(T_range, all_energy[128], 'r', label='128x128')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Energy (J)')
plt.title('Energy vs Temperature')
plt.legend()
plt.savefig('energy_vs_temperature.png')

plt.figure()
plt.plot(T_range, all_susceptibility[128], 'r', label='128x128')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Magnetic Susceptibility')
plt.title('Magnetic Susceptibility vs Temperature')
plt.legend()
plt.savefig('magnetic_susceptibility_vs_temperature.png')

plt.figure()
plt.plot(T_range, all_order_parameter[128], 'r', label='128x128')
plt.plot(T_range, [onsager_magnetization(T) for T in T_range], 'k--', label="Onsager's Exact")
plt.xlabel('Temperature (K/J)')
plt.ylabel('Order Parameter')
plt.title('Order Parameter vs Temperature')
plt.legend()
plt.savefig('order_parameter_vs_temperature.png')

plt.figure()
plt.plot(T_range, all_specific_heat[128], 'r', label='128x128')
plt.plot(T_range, [onsager_specific_heat(T) for T in T_range], 'k--', label="Onsager's Exact")
plt.xlabel('Temperature (K/J)')
plt.ylabel('Specific Heat (J/K)')
plt.title('Specific Heat vs Temperature')
plt.legend()
plt.savefig('specific_heat_vs_temperature.png')