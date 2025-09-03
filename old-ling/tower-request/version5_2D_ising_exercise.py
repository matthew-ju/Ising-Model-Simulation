import numpy as np
import matplotlib.pyplot as plt

# Parameters
L = 20  # Lattice size (LxL)
T_min = 1.5  # Minimum temperature
T_max = 3.5  # Maximum temperature
T_step = 0.1  # Temperature step
J = 1.0  # Interaction energy
h = 0.0  # External magnetic field

# Initialize the lattice with random spins (+1 or -1)
def initialize_lattice(L):
    lattice = np.random.choice([-1, 1], size=(L, L))
    return lattice

# Compute the energy of the system
def compute_energy(lattice, J, h):
    energy = 0
    L = lattice.shape[0]
    for i in range(L):
        for j in range(L):
            S = lattice[i, j]
            neighbors = lattice[(i+1)%L, j] + lattice[i, (j+1)%L] + lattice[(i-1)%L, j] + lattice[i, (j-1)%L]
            energy += -J * S * neighbors - h * S
    return energy / 2  # Each pair counted twice

# Metropolis algorithm for Monte Carlo steps
def metropolis_step(lattice, J, h, T):
    L = lattice.shape[0]
    for i in range(L):
        for j in range(L):
            S = lattice[i, j]
            neighbors = lattice[(i+1)%L, j] + lattice[i, (j+1)%L] + lattice[(i-1)%L, j] + lattice[i, (j-1)%L]
            delta_E = 2 * J * S * neighbors + 2 * h * S
            if delta_E < 0 or np.random.rand() < np.exp(-delta_E / T):
                lattice[i, j] *= -1
    return lattice

# Main simulation function
def ising_simulation(L, T_min, T_max, T_step, J, h):
    lattice = initialize_lattice(L)
    temperatures = np.arange(T_min, T_max, T_step)
    energies = []
    magnetizations = []
    
    for T in temperatures:
        energy = 0
        magnetization = 0
        
        # Equilibration steps
        for _ in range(1000):
            lattice = metropolis_step(lattice, J, h, T)
        
        # Measurement steps
        for _ in range(10000):
            lattice = metropolis_step(lattice, J, h, T)
            energy += compute_energy(lattice, J, h)
            magnetization += np.abs(np.sum(lattice))
        
        energies.append(energy / (L * L * 10000))
        magnetizations.append(magnetization / (L * L * 10000))
    
    return temperatures, energies, magnetizations

# Running the simulation
temperatures, energies, magnetizations = ising_simulation(L, T_min, T_max, T_step, J, h)

# Plotting the results
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(temperatures, energies, label='Energy')
plt.xlabel('Temperature')
plt.ylabel('Energy')
plt.title('Energy vs Temperature')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(temperatures, magnetizations, label='Magnetization', color='red')
plt.xlabel('Temperature')
plt.ylabel('Magnetization')
plt.title('Magnetization vs Temperature')
plt.legend()

plt.tight_layout()
plt.show()
