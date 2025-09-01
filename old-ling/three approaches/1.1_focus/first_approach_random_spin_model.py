import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numba import njit

random_field_data = pd.read_excel('gaussian_data.xlsx', header=None).values

@njit
def initialize_lattice(L, random_field):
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

@njit
def calculate_energy(config, L, random_field):
    E = 0.0
    for i in range(L):
        for j in range(L):
            spin = config[i, j]
            neighbors = config[(i + 1) % L, j] + config[i, (j + 1) % L] + config[(i - 1) % L, j] + config[i, (j - 1) % L]
            E -= spin * neighbors
            E -= random_field[i * L + j] * spin
    return E / 4.0

@njit
def calculate_magnetization(config):
    return np.sum(config)

@njit
def metropolis_step(config, beta, L, random_field):
    for _ in range(L * L):
        x = np.random.randint(0, L)
        y = np.random.randint(0, L)
        spin = config[x, y]
        neighbors = config[(x + 1) % L, y] + config[x, (y + 1) % L] + config[(x - 1) % L, y] + config[x, (y - 1) % L]

        delta_E = 2 * spin * neighbors + 2 * random_field[x * L + y] * spin

        if delta_E < 0 or np.random.rand() < np.exp(-delta_E * beta):
            config[x, y] *= -1
    return config

def monte_carlo_collect_stats(L, T, n_steps, thermalization_steps, random_field):
    beta = 1.0 / T
    config = initialize_lattice(L, random_field)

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

def monte_carlo_simulation(L, T, n_steps, thermalization_steps, random_field=None):
    return monte_carlo_collect_stats(L, T, n_steps, thermalization_steps, random_field)

lattice_sizes = [48]
T_range_critical = np.linspace(2.0, 2.4, 80)
T_range_non_critical = np.concatenate((np.linspace(1.0, 2.0, 90), np.linspace(2.4, 6.0, 45)))
T_range = np.concatenate((T_range_non_critical, T_range_critical))
T_range.sort()

n_steps = 1200000
thermalization_steps = 200000
results = {}

for sigma, columns in [(1.1, [50, 51, 52]), (1, [53, 54, 55]), (0.5, [56, 57, 58])]:
    for col in columns:
        random_field_sigma = random_field_data[:, col] * sigma
        all_energy, all_magnetization, all_specific_heat, all_susceptibility = [], [], [], []

        for T in T_range:
            mean_energy, mean_magnetization, specific_heat, susceptibility, final_config = monte_carlo_simulation(
                48, T, n_steps, thermalization_steps, random_field_sigma.flatten()
            )
            all_energy.append(mean_energy)
            all_magnetization.append(mean_magnetization)
            all_specific_heat.append(specific_heat)
            all_susceptibility.append(susceptibility)

        results[(sigma, col)] = {
            "energy": all_energy,
            "magnetization": all_magnetization,
            "specific_heat": all_specific_heat,
            "susceptibility": all_susceptibility,
            "final_config": final_config,
        }

        print(f"Simulation completed for sigma = {sigma}, column = {col}")

        plt.imshow(final_config, cmap='bwr', vmin=-1, vmax=1)
        plt.title(f'Final Spin Configuration (48x48) for sigma={sigma}, col={col}, T=1.0')
        plt.colorbar()
        plt.savefig(f'2_spin_config_sigma_{sigma}_col_{col}.png')
        plt.close()

plt.figure()
for sigma, columns in [(1.1, [50, 51, 52]), (1, [53, 54, 55]), (0.5, [56, 57, 58])]:
    for col in columns:
        label = f'sigma={sigma}, col={col}'
        plt.plot(T_range, results[(sigma, col)]["magnetization"], label=label)

plt.xlabel('Temperature (K/J)')
plt.ylabel('Magnetization')
plt.title('Magnetization vs Temperature for Different Realizations')
plt.legend()
plt.savefig('2_first_magnetization_v_temperature_sigma_comparison_with_realizations.png')
plt.close()
