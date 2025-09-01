import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import product

# Load the Gaussian random dataset
file_path = 'new_gaussian_dataset.xlsx'  # Replace with the correct path
random_field_data = pd.read_excel(file_path, header=None)

# Define the Hamiltonian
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
    return energy / 2  # Avoid double-counting interactions

# Brute force simulation with progress updates
def brute_force_ground_state(random_field):
    L = 5
    num_sites = L * L
    all_configs = product([-1, 1], repeat=num_sites)  # Generate all 2^25 configurations
    min_energy = float('inf')
    best_config = None
    total_configs = 2 ** num_sites
    config_count = 0

    for config in all_configs:
        energy = calculate_hamiltonian(np.array(config), random_field)
        config_count += 1

        # Print progress every 1 million configurations
        if config_count % 10**6 == 0:
            print(f"Checked {config_count}/{total_configs} configurations. Current lowest energy: {min_energy:.4f}")

        if energy < min_energy:
            min_energy = energy
            best_config = config

    return min_energy, best_config

# Analyze and plot results
def analyze_and_plot(random_field_data, sigma, bin_size):
    energies = []
    for col in range(random_field_data.shape[1]):
        print(f"Processing realization {col + 1}/{random_field_data.shape[1]} for sigma={sigma}...")
        random_field = random_field_data.iloc[:, col].values * sigma
        min_energy, _ = brute_force_ground_state(random_field)
        energies.append(min_energy)

    # Plot histogram of energies
    plt.hist(energies, bins=np.arange(min(energies), max(energies) + bin_size, bin_size), alpha=0.7, label=f'sigma={sigma}')
    plt.title(f'Ground State Energy Distribution (sigma={sigma})')
    plt.xlabel('Energy')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True)
    plt.show()

    print(f"Lowest energy for sigma={sigma}: {min(energies)}")

# Main function to run the analysis for all sigmas
def main():
    for sigma, bin_size in [(0.1, 0.01), (0.5, 0.05), (1, 0.1)]:
        print(f"Starting analysis for sigma={sigma}...")
        analyze_and_plot(random_field_data, sigma, bin_size)
        print(f"Completed analysis for sigma={sigma}.\n")

if __name__ == "__main__":
    main()
