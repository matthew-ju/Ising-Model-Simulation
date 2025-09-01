import numpy as np
import matplotlib.pyplot as plt
from numba import njit

@njit
def initialize_lattice(L):
    lattice = np.random.choice(np.array([1, -1]), size=(L, L))
    return lattice

@njit
def calculate_energy(config, L):
    E = 0.0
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
def metropolis_step(config, beta, L):
    for _ in range(L * L):
        x = np.random.randint(0, L)
        y = np.random.randint(0, L)
        spin = config[x, y]
        neighbors = config[(x+1) % L, y] + config[x, (y+1) % L] + config[(x-1) % L, y] + config[x, (y-1) % L]
        
        delta_E = 2 * spin * neighbors
        if delta_E < 0 or np.random.rand() < np.exp(-delta_E * beta):
            config[x, y] *= -1
    return config

def onsager_magnetization(T):
    if T < 2.269185:
        return (1 - (1 / np.sinh(2 / T) ** 4)) ** (1 / 8)
    else:
        return 0

def onsager_specific_heat(T):
    Tc = 2 / np.log(1 + np.sqrt(2)) 
    if T < Tc:
        sinh_val = np.sinh(2 / T)
        return (2 * (2 / T) ** 2) / (np.pi * sinh_val ** 4) * (np.log(1 + np.sqrt(2))) ** 2
    elif T == Tc:
        return 1.0 
    else:
        return 0.0

@njit
def monte_carlo_collect_stats(L, T, n_steps, thermalization_steps, n_runs):
    beta = 1.0 / T
    energy_accumulator = np.zeros(n_steps - thermalization_steps)
    magnetization_accumulator = np.zeros(n_steps - thermalization_steps)

    for run in range(n_runs):
        config = initialize_lattice(L)

        # Thermalization
        for _ in range(thermalization_steps):
            config = metropolis_step(config, beta, L)

        for step in range(n_steps - thermalization_steps):
            config = metropolis_step(config, beta, L)
            energy_accumulator[step] += calculate_energy(config, L) / L**2
            magnetization_accumulator[step] += np.abs(calculate_magnetization(config)) / L**2
            
            # Print progress and intermediate results every 100,000 steps
            if (step + 1) % 100000 == 0:
                mean_energy = np.mean(energy_accumulator[:step+1])
                mean_magnetization = np.mean(magnetization_accumulator[:step+1])
                specific_heat = np.var(energy_accumulator[:step+1]) / T**2 * L**2
                print(f"Run {run+1}, Step {step+1}/{n_steps - thermalization_steps}")
                print(f"Mean Energy: {mean_energy}")
                print(f"Mean Magnetization: {mean_magnetization}")
                print(f"Specific Heat: {specific_heat}\n")

    # Return final averages
    energy_list = energy_accumulator / n_runs
    magnetization_list = magnetization_accumulator / n_runs
    return energy_list, magnetization_list

def monte_carlo_simulation(L, T, n_steps, thermalization_steps=200000, n_runs=10):
    energy_list, magnetization_list = monte_carlo_collect_stats(L, T, n_steps, thermalization_steps, n_runs)

    # Calculate the averages
    mean_energy = np.mean(energy_list)
    mean_magnetization = np.mean(magnetization_list)
    specific_heat = np.var(energy_list) / T**2 * L**2
    susceptibility = np.var(magnetization_list) / T * L**2
    
    return mean_energy, mean_magnetization, specific_heat, susceptibility

lattice_sizes = [24]
T_range = np.concatenate((np.linspace(0.8, 2.0, 80), np.linspace(2.0, 2.4, 80), np.linspace(2.4, 7.0, 40)))
n_steps = 1600000
thermalization_steps = 200000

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
        mean_energy, mean_magnetization, specific_heat, susceptibility = monte_carlo_simulation(L, T, n_steps, thermalization_steps)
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
plt.plot(T_range, all_energy[L], 'r', label='128x128')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Energy (J)')
plt.title('Energy vs Temperature')
plt.legend()
plt.savefig('energy_vs_temperature.png')

plt.figure()
plt.plot(T_range, all_susceptibility[L], 'r', label='128x128')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Magnetic Susceptibility')
plt.title('Magnetic Susceptibility vs Temperature')
plt.legend()
plt.savefig('magnetic_susceptibility_vs_temperature.png')

plt.figure()
plt.plot(T_range, all_order_parameter[L], 'r', label='128x128')
plt.plot(T_range, [onsager_magnetization(T) for T in T_range], 'k--', label="Onsager's Exact")
plt.xlabel('Temperature (K/J)')
plt.ylabel('Order Parameter')
plt.title('Order Parameter vs Temperature')
plt.legend()
plt.savefig('order_parameter_vs_temperature.png')

plt.figure()
plt.plot(T_range, all_specific_heat[L], 'r', label='128x128')
plt.plot(T_range, [onsager_specific_heat(T) for T in T_range], 'k--', label="Onsager's Exact")
plt.xlabel('Temperature (K/J)')
plt.ylabel('Specific Heat (J/K)')
plt.title('Specific Heat vs Temperature')
plt.legend()
plt.savefig('specific_heat_vs_temperature.png')
