import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange

@njit
def initialize_lattice(N):
    return np.random.choice(np.array([-1, 1]), size=(N, N))

@njit
def compute_energy(lattice, J):
    N = lattice.shape[0]
    energy = 0.0
    for i in range(N):
        for j in range(N):
            spin = lattice[i, j]
            neighbors = lattice[(i+1) % N, j] + lattice[i, (j+1) % N] + lattice[(i-1) % N, j] + lattice[i, (j-1) % N]
            energy -= J * spin * neighbors
    return energy / 2.0

@njit
def compute_magnetization(lattice):
    return np.sum(lattice)

@njit(parallel=True)
def metropolis_algorithm(lattice, beta, J, n_steps):
    N = lattice.shape[0]
    for _ in prange(n_steps):
        i = np.random.randint(0, N)
        j = np.random.randint(0, N)
        spin = lattice[i, j]
        neighbors = lattice[(i+1) % N, j] + lattice[i, (j+1) % N] + lattice[(i-1) % N, j] + lattice[i, (j-1) % N]
        delta_E = 2 * J * spin * neighbors
        if delta_E < 0 or np.random.random() < np.exp(-delta_E * beta):
            lattice[i, j] = -spin
    return lattice

def run_simulation(N, beta, J, n_steps):
    lattice = initialize_lattice(N)
    energies = np.zeros(n_steps)
    magnetizations = np.zeros(n_steps)
    
    for step in range(n_steps):
        metropolis_algorithm(lattice, beta, J, N * N)
        energies[step] = compute_energy(lattice, J)
        magnetizations[step] = compute_magnetization(lattice) / (N * N)
        if step % 100000 == 0 and step != 0:
            avg_mag = np.mean(magnetizations[:step])
            avg_mag_squared = np.mean(magnetizations[:step]**2)
            susceptibility = beta * (avg_mag_squared - avg_mag**2)
            print(f"Step {step}: Average Spin/Magnetization = {avg_mag:.3f}, Susceptibility = {susceptibility:.3f}")
    
    avg_energy = np.mean(energies[-100000:])
    avg_magnetization = np.mean(magnetizations[-100000:])
    avg_magnetization_squared = np.mean(magnetizations[-100000:]**2)
    return energies, magnetizations, avg_energy, avg_magnetization, avg_magnetization_squared

def plot_temp_dependence(system_sizes, temperatures, avg_magnetizations, susceptibilities):
    critical_temp = 2 / np.log(1 + np.sqrt(2))

    plt.figure(figsize=(10, 5))
    for size, mags in zip(system_sizes, avg_magnetizations):
        plt.plot(temperatures, mags, '-o', label=f'N = {size}')
    plt.axvline(x=critical_temp, color='r', linestyle='--', label=f'Critical Temperature ≈ {critical_temp:.3f}')
    plt.xlabel('Temperature (T)')
    plt.ylabel('Average Magnetization')
    plt.legend()
    plt.title('Average Magnetization vs Temperature for Different System Sizes')
    plt.savefig('average_magnetization_vs_temperature_finite_size_scaling.png')
    plt.show()

    plt.figure(figsize=(10, 5))
    for size, susc in zip(system_sizes, susceptibilities):
        plt.plot(temperatures, susc, '-o', label=f'N = {size}')
    plt.axvline(x=critical_temp, color='r', linestyle='--', label=f'Critical Temperature ≈ {critical_temp:.3f}')
    plt.xlabel('Temperature (T)')
    plt.ylabel('Susceptibility (X)')
    plt.legend()
    plt.title('Susceptibility vs Temperature for Different System Sizes')
    plt.savefig('susceptibility_vs_temperature_finite_size_scaling.png')
    plt.show()

system_sizes = [50, 100, 150, 200, 250]
J = 1.0
n_steps = 1000000

beta_values_low = np.linspace(0.25, 0.4, 20)  
beta_values_critical = np.linspace(0.4, 0.5, 30) 
beta_values_high = np.linspace(0.5, 10, 80) 
beta_values = np.concatenate((beta_values_low, beta_values_critical, beta_values_high))

temperatures = 1 / beta_values

avg_magnetizations_all_sizes = []
susceptibilities_all_sizes = []

for N in system_sizes:
    avg_energies = []
    avg_magnetizations = []
    susceptibilities = []
    
    print(f"Running simulations for system size N = {N}...")
    for beta_index, beta in enumerate(beta_values):
        print(f"\nStarting simulation for beta = {beta:.3f} (Temperature = {1/beta:.3f}), System Size = {N}")
        energies, magnetizations, avg_energy, avg_magnetization, avg_magnetization_squared = run_simulation(N, beta, J, n_steps)
        avg_energies.append(avg_energy)
        avg_magnetizations.append(avg_magnetization)
        susceptibility = beta * (avg_magnetization_squared - avg_magnetization**2)
        susceptibilities.append(susceptibility)
        print(f"Completed beta = {beta:.3f}, {beta_index + 1}/{len(beta_values)} betas completed.")
    
    avg_magnetizations_all_sizes.append(avg_magnetizations)
    susceptibilities_all_sizes.append(susceptibilities)

plot_temp_dependence(system_sizes, temperatures, avg_magnetizations_all_sizes, susceptibilities_all_sizes)