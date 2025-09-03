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
    print("Lattice initialized.")
    energies = np.zeros(n_steps)
    magnetizations = np.zeros(n_steps)
    
    for step in range(n_steps):
        lattice = metropolis_algorithm(lattice, beta, J)
        energies[step] = compute_energy(lattice, J)
        magnetizations[step] = compute_magnetization(lattice) / (N * N)
        if step % 100000 == 0:
            print(f"Step {step}: Energy = {energies[step]}, Average Spin/Magnetization = {magnetizations[step]}")
    
    print("Monte Carlo simulation completed.")
    return energies, magnetizations

def plot_results(energies, magnetizations, beta):
    plt.figure(figsize=(10, 5))
    plt.plot(energies, '.', markersize=1, label='Energy')
    plt.xlabel('Time Steps')
    plt.ylabel('Energy (EU)')
    plt.legend()
    plt.title(f'Energy vs Time (Beta = {beta})')
    plt.savefig('energy_function_of_time.png')
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(magnetizations, '.', markersize=1, label='Average Spin')
    plt.xlabel('Time Steps')
    plt.ylabel('Average Spin (ms)')
    plt.legend()
    plt.title(f'Average Spin vs Time (Beta = {beta})')
    plt.savefig('average_spin_function_of_time.png')
    plt.show()

N = 50
J = 1.0
n_steps = 1000000
beta = 0.10

print(f"Running simulation with beta = {beta}, N = {N}, n_steps = {n_steps}.")
energies, magnetizations = run_simulation(N, beta, J, n_steps)
plot_results(energies, magnetizations, beta)

avg_energy = np.mean(energies[-100000:])
avg_spin = np.mean(magnetizations[-100000:])
print(f"Average Energy (last 100,000 steps): {avg_energy}")
print(f"Average Spin (last 100,000 steps): {avg_spin}")