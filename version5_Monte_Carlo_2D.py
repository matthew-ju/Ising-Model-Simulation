import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange
import pandas as pd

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

def onsager_magnetization(T):
    if T < 2.269185:
        return (1 - (1 / np.sinh(2 / T) ** 4)) ** (1 / 8)
    else:
        return 0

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
        neighbors = config[(x+1) % L, y] + config[x, (y+1) % L] + config[(x-1) % L, y] + config[(x-1) % L, y]
        
        delta_E = 2 * spin * neighbors
        if delta_E < 0 or np.random.rand() < np.exp(-delta_E * beta):
            config[x, y] *= -1
    return config

def monte_carlo_collect_stats(L, T, n_steps, thermalization_steps):
    beta = 1.0 / T
    config = initialize_lattice(L)

    for _ in range(thermalization_steps):
        config = metropolis_step(config, beta, L)

    energy_accumulator = np.zeros(n_steps - thermalization_steps)
    magnetization_accumulator = np.zeros(n_steps - thermalization_steps)

    for step in range(n_steps - thermalization_steps):
        config = metropolis_step(config, beta, L)
        energy_accumulator[step] = calculate_energy(config, L) / L**2
        magnetization_accumulator[step] = np.abs(calculate_magnetization(config)) / L**2

        if (step + 1) % 100000 == 0:
            mean_energy = np.mean(energy_accumulator[:step+1])
            mean_magnetization = np.mean(magnetization_accumulator[:step+1])
            specific_heat = np.var(energy_accumulator[:step+1]) / T**2 * L**2
            print("Step:", step + 1, "/", n_steps - thermalization_steps, "at T =", round(T, 2))
            print("Specific Heat:", specific_heat, "Mean Magnetization:", mean_magnetization)
    
    mean_energy = np.mean(energy_accumulator)
    mean_magnetization = np.mean(magnetization_accumulator)
    specific_heat = np.var(energy_accumulator) / T**2 * L**2
    susceptibility = np.var(magnetization_accumulator) / T * L**2

    return mean_energy, mean_magnetization, specific_heat, susceptibility

def monte_carlo_simulation(L, T, n_steps, thermalization_steps=2000):
    return monte_carlo_collect_stats(L, T, n_steps, thermalization_steps)

lattice_sizes = [48]
T_range_critical = np.linspace(2.0, 2.4, 80)
T_range_non_critical = np.concatenate((np.linspace(1.0, 2.0, 80), np.linspace(2.4, 7.0, 50)))

T_range = np.concatenate((T_range_non_critical, T_range_critical))
T_range.sort()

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
plt.plot(T_range, all_energy[L], 'r', label='48x48')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Energy (J)')
plt.title('Energy vs Temperature')
plt.legend()
plt.savefig('energy_vs_temperature.png')
plt.close()

plt.figure()
plt.plot(T_range, all_susceptibility[L], 'r', label='48x48')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Magnetic Susceptibility')
plt.title('Magnetic Susceptibility vs Temperature')
plt.legend()
plt.savefig('magnetic_susceptibility_vs_temperature.png')
plt.close()

plt.figure()
plt.plot(T_range, all_order_parameter[L], 'r', label='48x48')
plt.plot(T_range, [onsager_magnetization(T) for T in T_range], 'k--', label="Onsager's Exact")
plt.xlabel('Temperature (K/J)')
plt.ylabel('Order Parameter')
plt.title('Order Parameter vs Temperature')
plt.legend()
plt.savefig('order_parameter_vs_temperature.png')
plt.close()

plt.figure()
plt.plot(T_range, all_specific_heat[L], 'r', label='48x48')
plt.plot(T_range, [onsager_specific_heat(T) for T in T_range], 'k--', label="Onsager's Exact")
plt.xlabel('Temperature (K/J)')
plt.ylabel('Specific Heat (J/K)')
plt.title('Specific Heat vs Temperature')
plt.legend()
plt.savefig('specific_heat_vs_temperature.png')
plt.close()

def generate_gaussian():
    data = np.random.normal(loc=0.0, scale=1.0, size=(2304, 100))
    
    df = pd.DataFrame(data)
    df.to_excel('gaussian_data.xlsx', index=False, header=False)
    
    means = np.mean(data, axis=0)
    std_devs = np.std(data, axis=0)
    
    print(f"Mean of the first realization: {means[0]}")
    print(f"Standard Deviation of the first realization: {std_devs[0]}")
    
    bin_size = 0.1
    bins = np.arange(-5, 5 + bin_size, bin_size)

    plt.figure()
    plt.hist(data[:, 0], bins=bins, edgecolor='black', alpha=0.7)
    plt.title(f'Gaussian Distribution (Mean={means[0]:.2f}, Std={std_devs[0]:.2f})')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.savefig('gaussian_distribution.png')
    plt.close()

    return data, means, std_devs

data_array, calculated_means, calculated_std_devs = generate_gaussian()


