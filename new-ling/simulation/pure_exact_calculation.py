import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from itertools import product
from scipy.stats import kurtosis, skew

def calculate_pure_hamiltonian(spins):
    """Calculate the Hamiltonian for the pure case without random fields."""
    energy = 0
    L = 5  
    for i in range(L):
        for j in range(L):
            spin = spins[i * L + j]
            neighbors = (
                spins[((i + 1) % L) * L + j] +  
                spins[((i - 1) % L) * L + j] +  
                spins[i * L + (j + 1) % L] + 
                spins[i * L + (j - 1) % L]   
            )
            energy -= spin * neighbors 
    return energy / 2 

def save_energy_values_and_plot_histogram(bin_size=0.1, tail_threshold=20):
    """Compute energies, save sampled values to an Excel file, and plot histogram."""
    L = 5
    num_sites = L * L
    total_configs = 2 ** num_sites
    all_configs = product([-1, 1], repeat=num_sites)
    energies = []
    sampled_energies = []

    print("Computing energies for all 2^25 configurations...")
    
    for count, config in enumerate(all_configs, 1):
        energy = calculate_pure_hamiltonian(np.array(config))
        energies.append(energy)
        if count % 100000 == 0:
            sampled_energies.append((count, energy))  # every 100,000th value
        
        if count % (total_configs // 10) == 0 or count == total_configs:
            print(f"Processed {count}/{total_configs} ({(count / total_configs) * 100:.1f}%).")

    df = pd.DataFrame(sampled_energies, columns=['Configuration Index', 'Energy'])
    df.to_excel('sampled_energy_values.xlsx', index=False)
    print("Sampled energy values saved to 'sampled_energy_values.xlsx'.")

    plt.hist(energies, bins=np.arange(min(energies), max(energies) + bin_size, bin_size), alpha=0.7, edgecolor='black')
    plt.title('Energy Distribution for Pure System')
    plt.xlabel('Energy (J)')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.savefig('pure_energy_distribution.png')
    plt.show()
    print("Energy distribution plot saved as '0_1_pure_energy_distribution.png'.")

    energies = np.array(energies)

    mean_energy = np.mean(energies)
    variance_energy = np.var(energies)
    skewness_energy = skew(energies)
    kurtosis_energy = kurtosis(energies, fisher=True)

    tail_contribution = np.sum(np.abs(energies) > tail_threshold) / len(energies)
    relative_frequency_tails = np.sum(np.abs(energies) > tail_threshold) / total_configs

    print("\nStatistics for Energy Distribution:")
    print(f"Mean Energy: {mean_energy:.10f}")
    print(f"Variance of Energy: {variance_energy:.10f}")
    print(f"Skewness: {skewness_energy:.10f}")
    print(f"Kurtosis: {kurtosis_energy:.10f}")
    print(f"Tail Contribution (|E| > {tail_threshold}): {tail_contribution:.10%}")
    print(f"Relative Frequency of Extreme Values (|E| > {tail_threshold}): {relative_frequency_tails:.10%}")

save_energy_values_and_plot_histogram(bin_size=0.1, tail_threshold=20)
