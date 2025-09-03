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
def metropolis_algorithm(lattice, beta, J):
    N = lattice.shape[0]
    for _ in prange(N * N):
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
        lattice = metropolis_algorithm(lattice, beta, J)
        energies[step] = compute_energy(lattice, J)
        magnetizations[step] = compute_magnetization(lattice) / (N * N)
        if step % 100000 == 0:
            print(f"Step {step}: Energy = {energies[step]}, Average Spin/Magnetization = {magnetizations[step]}")
    
    return np.mean(energies[-100000:]), np.mean(magnetizations[-100000:]), np.mean(magnetizations[-100000:]**2)

def plot_results(temperatures, avg_magnetizations, susceptibilities):
    plt.figure(figsize=(10, 5))
    plt.plot(temperatures, avg_magnetizations, '-o', label='Average Magnetization')
    plt.xlabel('Temperature (T)')
    plt.ylabel('Average Magnetization')
    plt.legend()
    plt.title('Average Magnetization vs Temperature')
    plt.savefig('average_magnetization_vs_temperature.png')
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(temperatures, susceptibilities, '-o', label='Susceptibility')
    plt.xlabel('Temperature (T)')
    plt.ylabel('Susceptibility (χ)')
    plt.legend()
    plt.title('Susceptibility vs Temperature')
    plt.savefig('susceptibility_vs_temperature.png')
    plt.show()

# Parameters
N = 50
J = 1.0
n_steps = 1000000
beta_values = np.linspace(0.1, 0.5, 20)  # Range of beta values
temperatures = 1 / beta_values

avg_energies = []
avg_magnetizations = []
susceptibilities = []

print("Running simulations for different beta values...")
for beta in beta_values:
    print(f"Running simulation with beta = {beta}, N = {N}, n_steps = {n_steps}.")
    avg_energy, avg_magnetization, avg_magnetization_squared = run_simulation(N, beta, J, n_steps)
    avg_energies.append(avg_energy)
    avg_magnetizations.append(avg_magnetization)
    susceptibility = beta * (avg_magnetization_squared - avg_magnetization**2)
    susceptibilities.append(susceptibility)

plot_results(temperatures, avg_magnetizations, susceptibilities)