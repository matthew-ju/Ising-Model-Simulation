import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange

@njit
def initialize_lattice(N):
    return np.random.choice(np.array([-1, 1]), size=(N, N))

@njit
def compute_energy(lattice, J, field):
    N = lattice.shape[0]
    energy = 0.0
    for i in range(N):
        for j in range(N):
            spin = lattice[i, j]
            neighbors = lattice[(i+1) % N, j] + lattice[i, (j+1) % N] + lattice[(i-1) % N, j] + lattice[i, (j-1) % N]
            energy -= J * spin * neighbors + field[i, j] * spin
    return energy / 2.0

@njit
def compute_magnetization(lattice):
    return np.sum(lattice)

@njit(parallel=True)
def metropolis_algorithm(lattice, beta, J, n_steps, field):
    N = lattice.shape[0]
    for _ in prange(n_steps):
        i = np.random.randint(0, N)
        j = np.random.randint(0, N)
        spin = lattice[i, j]
        neighbors = lattice[(i+1) % N, j] + lattice[i, (j+1) % N] + lattice[(i-1) % N, j] + lattice[i, (j-1) % N]
        delta_E = 2 * J * spin * neighbors + 2 * spin * field[i, j]
        if delta_E < 0 or np.random.random() < np.exp(-delta_E * beta):
            lattice[i, j] = -spin
    return lattice

def apply_varying_random_field(N, std_dev_range=(0.05, 0.5)):
    std_devs = np.random.uniform(std_dev_range[0], std_dev_range[1], size=(N, N))
    field = np.random.normal(0, std_devs, size=(N, N))
    return field

def run_simulation(N, beta, J, n_steps, field):
    lattice = initialize_lattice(N)
    energies = np.zeros(n_steps)
    magnetizations = np.zeros(n_steps)
    
    for step in range(n_steps):
        metropolis_algorithm(lattice, beta, J, N * N, field)
        energies[step] = compute_energy(lattice, J, field)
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

def plot_temp_dependence(system_sizes, temperatures, all_avg_magnetizations, all_susceptibilities):
    plt.figure(figsize=(10, 5))
    critical_temperatures = []
    colors = ['blue', 'orange', 'green', 'red', 'purple']
    
    for i, N in enumerate(system_sizes):
        plt.plot(temperatures, all_avg_magnetizations[i], '-o', color=colors[i], label=f'N = {N}')

        max_susceptibility_index = np.argmax(all_susceptibilities[i])
        apparent_critical_temp = temperatures[max_susceptibility_index]
        critical_temperatures.append(apparent_critical_temp)
        
        plt.axvline(x=apparent_critical_temp, linestyle='--', color=colors[i], label=f'Critical Temp (N={N}) ≈ {apparent_critical_temp:.3f}')
    
    plt.xlabel('Temperature (T)')
    plt.ylabel('Average Magnetization')
    plt.legend()
    plt.title('Average Magnetization vs Temperature for Different System Sizes')
    plt.savefig('average_magnetization_vs_temperature.png')

    plt.figure(figsize=(10, 5))
    for i, N in enumerate(system_sizes):
        plt.plot(temperatures, all_susceptibilities[i], '-o', color=colors[i], label=f'N = {N}')
        plt.axvline(x=critical_temperatures[i], linestyle='--', color=colors[i], label=f'Critical Temp (N={N}) ≈ {critical_temperatures[i]:.3f}')
    
    plt.xlabel('Temperature (T)')
    plt.ylabel('Susceptibility (χ)')
    plt.legend()
    plt.title('Susceptibility vs Temperature for Different System Sizes')
    plt.savefig('susceptibility_vs_temperature.png')

system_sizes = [100, 150, 200, 250, 300]
J = 1.0
n_steps = 800000

beta_values_low = np.linspace(0.25, 0.4, 25)
beta_values_critical = np.linspace(0.4, 0.5, 25)
beta_values_high = np.linspace(0.5, 10, 65)
beta_values = np.concatenate((beta_values_low, beta_values_critical, beta_values_high))

temperatures = 1 / beta_values

all_avg_magnetizations = []
all_susceptibilities = []

for N in system_sizes:
    avg_energies = []
    avg_magnetizations = []
    susceptibilities = []
    
    print(f"Running simulations for system size N = {N}...")
    for beta_index, beta in enumerate(beta_values):
        print(f"\nStarting simulation for beta = {beta:.3f} (Temperature = {1/beta:.3f}), System Size = {N}")
        field = apply_varying_random_field(N, std_dev_range=(0.05, 0.5))
        energies, magnetizations, avg_energy, avg_magnetization, avg_magnetization_squared = run_simulation(N, beta, J, n_steps, field)
        avg_energies.append(avg_energy)
        avg_magnetizations.append(avg_magnetization)
        susceptibility = beta * (avg_magnetization_squared - avg_magnetization**2)
        susceptibilities.append(susceptibility)
        print(f"Completed beta = {beta:.3f}, {beta_index + 1}/{len(beta_values)} betas completed.")
    
    all_avg_magnetizations.append(avg_magnetizations)
    all_susceptibilities.append(susceptibilities)

plot_temp_dependence(system_sizes, temperatures, all_avg_magnetizations, all_susceptibilities)