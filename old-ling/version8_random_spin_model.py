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
            E -= random_field[i * L + j] * spin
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
        neighbors = config[(x+1) % L, y] + config[x, (y+1) % L] + config[(x-1) % L, y] + config[(x, (y-1) % L)]
        
        delta_E = 2 * spin * neighbors + 2 * random_field[x * L + y] * spin
        
        if delta_E < 0 or np.random.rand() < np.exp(-delta_E * beta):
            config[x, y] *= -1
    return config

def monte_carlo_collect_stats(L, T, n_steps, thermalization_steps, random_field):
    beta = 1.0 / T
    config = initialize_lattice(L)

    for _ in range(thermalization_steps):
        config = metropolis_step(config, beta, L, random_field)

    energy_accumulator = np.zeros(n_steps - thermalization_steps)
    magnetization_accumulator = np.zeros(n_steps - thermalization_steps)

    for step in range(n_steps - thermalization_steps):
        config = metropolis_step(config, beta, L, random_field)
        energy_accumulator[step] = calculate_energy(config, L, random_field) / L**2
        magnetization_accumulator[step] = np.abs(calculate_magnetization(config)) / L**2

        if (step + 1) % 100000 == 0:
            mean_energy = np.mean(energy_accumulator[:step+1])
            mean_magnetization = np.mean(magnetization_accumulator[:step+1])
            specific_heat = np.var(energy_accumulator[:step+1]) / T**2 * L**2
            susceptibility = np.var(magnetization_accumulator[:step+1]) / T * L**2
            print(f"Step: {step + 1} / {n_steps - thermalization_steps} at T = {round(T, 2)}")
            print(f"Mean Energy: {mean_energy}")
            print(f"Mean Susceptibility: {susceptibility}")
            print(f"Specific Heat: {specific_heat}")
            print(f"Mean Magnetization: {mean_magnetization}")
    
    mean_energy = np.mean(energy_accumulator)
    mean_magnetization = np.mean(magnetization_accumulator)
    specific_heat = np.var(energy_accumulator) / T**2 * L**2
    susceptibility = np.var(magnetization_accumulator) / T * L**2

    return mean_energy, mean_magnetization, specific_heat, susceptibility, config

def monte_carlo_simulation(L, T, n_steps, thermalization_steps=2000, random_field=None):
    return monte_carlo_collect_stats(L, T, n_steps, thermalization_steps, random_field)

lattice_sizes = [48]
T_range_critical = np.linspace(2.0, 2.4, 80)
T_range_non_critical = np.concatenate((np.linspace(0.5, 2.0, 90), np.linspace(2.4, 7.0, 80)))

T_range = np.concatenate((T_range_non_critical, T_range_critical))
T_range.sort()

n_steps = 1200000
thermalization_steps = 200000

results = {}

T_heatmaps = [1.2, 1.8]  # Heatmap generation for these temperatures

for sigma, col in [(1, 1), (0.8, 4), (0.75, 3), (0.5, 2)]:  # Process all sigmas
    random_field_sigma = random_field_data[:, col] * sigma
    all_energy = []
    all_magnetization = []
    all_specific_heat = []
    all_susceptibility = []
    all_order_parameter = []

    for T in T_range:
        mean_energy, mean_magnetization, specific_heat, susceptibility, final_config = monte_carlo_simulation(
            48, T, n_steps, thermalization_steps, random_field_sigma.flatten()
        )
        all_energy.append(mean_energy)
        all_magnetization.append(mean_magnetization)
        all_specific_heat.append(specific_heat)
        all_susceptibility.append(susceptibility)
        all_order_parameter.append(mean_magnetization)

        # Only for sigma = 1, save heatmaps at T=1.2 and T=1.8
        if sigma == 1 and T in T_heatmaps:
            plt.imshow(final_config, cmap='bwr', vmin=-1, vmax=1)
            plt.title(f'Final Spin Configuration (48x48) for sigma={sigma}, T={T}K/J')
            plt.colorbar()
            plt.savefig(f'spin_model_sigma_{sigma}_T_{T}.png')
            plt.close()

        if sigma == 1 and T in T_heatmaps:
            plt.imshow(final_config, cmap='bwr', vmin=-1, vmax=1)
            plt.title(f'Final Spin Configuration (48x48) for sigma={sigma}, T={T}K/J')
            plt.colorbar()
            plt.savefig(f'spin_model_sigma_{sigma}_T_{T}.png')
            plt.close()


    results[sigma] = {
        "energy": all_energy,
        "magnetization": all_magnetization,
        "specific_heat": all_specific_heat,
        "susceptibility": all_susceptibility,
        "final_config": final_config,
    }

    print(f"Simulation completed for sigma = {sigma}")

# Generate final spin configurations and save plots for T=1.0 (as in the original code)
for sigma in [1, 0.8, 0.75, 0.5]:
    final_config = results[sigma]["final_config"]
    plt.imshow(final_config, cmap='bwr', vmin=-1, vmax=1) 
    plt.title(f'Final Spin Configuration (48x48) for sigma={sigma}, T=1.0')
    plt.colorbar()
    plt.savefig(f'spin_model_sigma_{sigma}.png')
    plt.close()

# Plot magnetization vs. temperature for all sigma values
plt.figure()
plt.plot(T_range, results[1]["magnetization"], 'r', label='sigma=1')
plt.plot(T_range, results[0.8]["magnetization"], 'y', label='sigma=0.8')
plt.plot(T_range, results[0.75]["magnetization"], 'g', label='sigma=0.75')
plt.plot(T_range, results[0.5]["magnetization"], 'b', label='sigma=0.5')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Magnetization')
plt.title('Magnetization vs Temperature for sigma = 0.5, 0.75, 0.8, 1.0')
plt.legend()
plt.savefig('magnetization_v_temperature_sigma_comparison.png')
plt.close()



