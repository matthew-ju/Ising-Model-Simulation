import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import product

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

def brute_force_ground_state(random_field, tolerance=1e-6):
    L = 5
    num_sites = L * L
    all_configs = product([-1, 1], repeat=num_sites)
    min_energy = float('inf')
    best_config = None
    total_configs = 2 ** num_sites
    config_count = 0

    print("Debugging first few configurations:")
    
    for config in all_configs:
        energy = calculate_hamiltonian(np.array(config), random_field)
        config_count += 1
        if config_count <= 10:
            print(f"Config {config_count}: Energy = {energy:.4f}")
        if energy < min_energy - tolerance:
            print(f"New lowest energy found: {energy:.4f} at configuration {config_count}")
            min_energy = energy
            best_config = config
        if config_count % 10**6 == 0:
            print(f"Checked {config_count}/{total_configs} configurations. Current lowest energy: {min_energy:.4f}")

    return min_energy, np.array(best_config).reshape(L, L)

def plot_spin_map(spin_map, sigma, realization):
    plt.imshow(spin_map, cmap='bwr', vmin=-1, vmax=1)
    plt.colorbar(label='Spin Value')
    plt.title(f'Spin Map for Lowest Energy (sigma={sigma}, realization={realization})')
    plt.savefig(f'spin_map_sigma_{sigma}_realization_{realization}.png')
    plt.close()

def analyze_and_plot(random_field_data, sigma, bin_size):
    energies = []
    for col in range(random_field_data.shape[1]):
        print(f"Processing realization {col + 1}/{random_field_data.shape[1]} for sigma={sigma}...")
        random_field = random_field_data.iloc[:, col].values * sigma
        min_energy, spin_map = brute_force_ground_state(random_field)
        energies.append(min_energy)
        plot_spin_map(spin_map, sigma, col + 1)  # Save the spin map for each realization

    plt.hist(energies, bins=np.arange(min(energies), max(energies) + bin_size, bin_size), alpha=0.7, label=f'sigma={sigma}')
    plt.title(f'Ground State Energy Distribution (sigma={sigma})')
    plt.xlabel('Energy (J)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'brute_force_spin_model_sigma_{sigma}.png')
    plt.close()
    print(f"Lowest energy for sigma={sigma}: {min(energies)}")

def main():
    for sigma, bin_size in [(0.01, 0.005)]:
        print(f"Starting analysis for sigma={sigma}...")
        analyze_and_plot(random_field_data, sigma, bin_size)
        print(f"Completed analysis for sigma={sigma}.\n")

if __name__ == "__main__":
    main()
