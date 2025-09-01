import numpy as np
import pandas as pd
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

def onsager_magnetization(T):
    if T < 2.269185:
        return (1 - (1 / np.sinh(2 / T) ** 4)) ** (1 / 8)
    else:
        return 0

# Load the random field data from your Excel file (ensure 'gaussian_data.xlsx' is in the correct path)
random_field_data = pd.read_excel('gaussian_data.xlsx', header=None).values

@njit
def initialize_lattice(L):
    lattice = np.random.choice(np.array([1, -1]), size=(L, L))
    return lattice

@njit
def calculate_energy(config, L, random_field):
    E = 0.0
    for i in range(L):
        for j in range(L):
            spin = config[i, j]
            neighbors = config[(i+1) % L, j] + config[i, (j+1) % L] + config[(i-1) % L, j] + config[i, (j-1) % L]
            E -= spin * neighbors
            # Add random field contribution: h_i * S_i
            E -= random_field[i * L + j] * spin  # random_field is a flat array of size 2304
    return E / 4.0  # Normalize

@njit
def calculate_magnetization(config):
    return np.sum(config)

@njit
def metropolis_step(config, beta, L, random_field):
    for _ in range(L * L):
        x = np.random.randint(0, L)
        y = np.random.randint(0, L)
        spin = config[x, y]
        neighbors = config[(x+1) % L, y] + config[x, (y+1) % L] + config[(x-1) % L, y] + config[x, (y-1) % L]
        
        # Calculate energy difference including random field contribution
        delta_E = 2 * spin * neighbors + 2 * random_field[x * L + y] * spin
        
        # Metropolis criterion
        if delta_E < 0 or np.random.rand() < np.exp(-delta_E * beta):
            config[x, y] *= -1
    return config

def monte_carlo_collect_stats(L, T, n_steps, thermalization_steps, random_field):
    beta = 1.0 / T
    config = initialize_lattice(L)

    # Thermalization phase
    for _ in range(thermalization_steps):
        config = metropolis_step(config, beta, L, random_field)

    # Initialize accumulators
    energy_accumulator = np.zeros(n_steps - thermalization_steps)
    magnetization_accumulator = np.zeros(n_steps - thermalization_steps)

    # Sampling phase
    for step in range(n_steps - thermalization_steps):
        config = metropolis_step(config, beta, L, random_field)
        energy_accumulator[step] = calculate_energy(config, L, random_field) / L**2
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

def monte_carlo_simulation(L, T, n_steps, thermalization_steps=2000, random_field=None):
    return monte_carlo_collect_stats(L, T, n_steps, thermalization_steps, random_field)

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
        # Load the random field from the Excel file for this run
        random_field = random_field_data[:, 0].flatten()  # Using the first column of the random field for this run
        
        # Run the simulation
        mean_energy, mean_magnetization, specific_heat, susceptibility = monte_carlo_simulation(L, T, n_steps, thermalization_steps, random_field)
        
        # Store results
        energies.append(mean_energy)
        magnetizations.append(mean_magnetization)
        specific_heats.append(specific_heat)
        susceptibilities.append(susceptibility)
        order_parameters.append(mean_magnetization)
        
        # Print the calculated mean energy and mean susceptibility after each temperature
        print(f"Completed {idx+1}/{len(T_range)} Temperatures")
        print(f"Mean Energy: {mean_energy}")
        print(f"Mean Susceptibility: {susceptibility}")

    all_energy[L] = energies
    all_magnetization[L] = magnetizations
    all_specific_heat[L] = specific_heats
    all_susceptibility[L] = susceptibilities
    all_order_parameter[L] = order_parameters

# Plot results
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



