import numpy as np
import matplotlib.pyplot as plt

# Define the lattice size and temperature range
L = 20  # Lattice size (LxL)
T_min = 1.0
T_max = 4.0
n_steps = 10000  # Number of Monte Carlo steps
n_thermalize = 1000  # Number of steps for thermalization

# Initialize the spin lattice with random spins
def initialize_lattice(L):
    lattice = np.random.choice([-1, 1], size=(L, L))
    return lattice

# Calculate the total energy of the lattice
def calculate_energy(lattice):
    energy = 0
    for i in range(L):
        for j in range(L):
            S = lattice[i, j]
            # Neighbors with periodic boundary conditions
            neighbors = lattice[(i+1)%L, j] + lattice[i, (j+1)%L] + lattice[(i-1)%L, j] + lattice[i, (j-1)%L]
            energy += -S * neighbors
    return energy / 2  # To compensate for double counting

# Calculate the total magnetization of the lattice
def calculate_magnetization(lattice):
    magnetization = np.sum(lattice)
    return magnetization

# Perform a Monte Carlo step using the Metropolis algorithm
def monte_carlo_step(lattice, T):
    for _ in range(L * L):
        i, j = np.random.randint(0, L, size=2)
        S = lattice[i, j]
        neighbors = lattice[(i+1)%L, j] + lattice[i, (j+1)%L] + lattice[(i-1)%L, j] + lattice[i, (j-1)%L]
        dE = 2 * S * neighbors
        if dE < 0 or np.random.rand() < np.exp(-dE / T):
            lattice[i, j] = -S
    return lattice

# Run the simulation
temperatures = np.linspace(T_min, T_max, 20)
energy_list = []
magnetization_list = []

for T in temperatures:
    lattice = initialize_lattice(L)
    energy = calculate_energy(lattice)
    magnetization = calculate_magnetization(lattice)

    for step in range(n_steps):
        lattice = monte_carlo_step(lattice, T)
        if step >= n_thermalize:
            energy += calculate_energy(lattice)
            magnetization += calculate_magnetization(lattice)

    energy_list.append(energy / (n_steps - n_thermalize))
    magnetization_list.append(abs(magnetization) / (n_steps - n_thermalize))

# Plot the results
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(temperatures, energy_list, 'o-')
plt.xlabel('Temperature (T)')
plt.ylabel('Energy')
plt.title('Energy vs. Temperature')

plt.subplot(1, 2, 2)
plt.plot(temperatures, magnetization_list, 'o-')
plt.xlabel('Temperature (T)')
plt.ylabel('Magnetization')
plt.title('Magnetization vs. Temperature')

plt.tight_layout()
plt.show()
