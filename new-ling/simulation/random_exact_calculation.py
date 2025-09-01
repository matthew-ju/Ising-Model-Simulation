import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import product
from scipy.stats import kurtosis, skew

file_path = 'new_gaussian_dataset.xlsx'
random_field_data = pd.read_excel(file_path, header=None)

def calculate_hamiltonian(spins, random_field):
    energy = 0
    L = 5
    for i in range(L):
        for j in range(L):
            spin = spins[i * L + j]
            neighbors = (
                spins[((i + 1) % L) * L + j] + spins[((i - 1) % L) * L + j] +
                spins[i * L + (j + 1) % L] + spins[i * L + (j - 1) % L]
            )
            energy -= spin * (neighbors + random_field[i * L + j])
    return energy / 2

def energy_distribution(random_field, bin_size=0.1, tail_threshold=20):
    L = 5
    num_sites = L * L
    total_configs = 2 ** num_sites
    all_configs = product([-1, 1], repeat=num_sites)
    energies = []

    print(f"Starting energy calculations for {total_configs} configurations...")

    for count, config in enumerate(all_configs, 1):
        energy = calculate_hamiltonian(np.array(config), random_field)
        energies.append(energy)

        if count % 10**5 == 0 or count == total_configs:
            print(f"Processed {count}/{total_configs} configurations...")

    # Plot histogram
    plt.hist(energies, bins=np.arange(min(energies), max(energies) + bin_size, bin_size), alpha=0.7, edgecolor='black')
    plt.title('Energy Distribution for First Realization (First Col; Sigma = 0.1)')
    plt.xlabel('Energy (J)')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.savefig('sig_0.1_energy_dist_sing_realiz.png')
    plt.close()
    print("Energy distribution plot saved as energy_distribution_single_realization.png")

    energies = np.array(energies)

    mean_energy = np.mean(energies)
    variance_energy = np.var(energies)
    skewness_energy = skew(energies)
    kurtosis_energy = kurtosis(energies, fisher=True)

    tail_contribution = np.sum(np.abs(energies) > tail_threshold) / len(energies)
    relative_frequency_tails = np.sum(np.abs(energies) > tail_threshold) / total_configs

    print("Statistics for Energy Distribution:")
    print(f"Mean Energy: {mean_energy:.10f}")
    print(f"Variance of Energy: {variance_energy:.10f}")
    print(f"Skewness: {skewness_energy:.10f}")
    print(f"Kurtosis: {kurtosis_energy:.10f}")
    print(f"Tail Contribution (|E| > {tail_threshold}): {tail_contribution:.10%}")
    print(f"Relative Frequency of Extreme Values (|E| > {tail_threshold}): {relative_frequency_tails:.10%}")

realization_index = 0
sigma = 0.1
random_field = random_field_data.iloc[:, realization_index].values * sigma

energy_distribution(random_field, bin_size=0.1, tail_threshold=20)
