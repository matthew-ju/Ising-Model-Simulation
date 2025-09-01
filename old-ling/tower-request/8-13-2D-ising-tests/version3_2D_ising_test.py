import numpy as np
import matplotlib.pyplot as plt

# Define the IsingModel2D class to simulate the 2D Ising model
class IsingModel2D:
    def __init__(self, L, J=1.0, beta=1.0):
        self.L = L  # Lattice size (LxL)
        self.J = J  # Interaction strength
        self.beta = beta  # Inverse temperature (1/kT)
        self.spins = np.ones((L, L), dtype=int)  # Initialize spins (all +1)

    # Method to calculate the energy of the current spin configuration
    def energy(self):
        E = 0
        # Loop over all spins in the lattice
        for i in range(self.L):
            for j in range(self.L):
                S = self.spins[i, j]  # Spin at (i, j)
                # Calculate sum of nearest neighbors
                neighbors = self.spins[(i+1)%self.L, j] + self.spins[i, (j+1)%self.L] + \
                            self.spins[(i-1)%self.L, j] + self.spins[i, (j-1)%self.L]
                E += -self.J * S * neighbors  # Interaction energy with neighbors
        return E / 2  # Each pair counted twice

    # Method to calculate the total magnetization
    def magnetization(self):
        return np.sum(self.spins)  # Sum of all spins

    # Metropolis algorithm to perform a single Monte Carlo step
    def metropolis_step(self):
        # Randomly select a spin in the lattice
        i = np.random.randint(0, self.L)
        j = np.random.randint(0, self.L)
        S = self.spins[i, j]  # Current spin value
        # Calculate sum of nearest neighbors
        neighbors = self.spins[(i+1)%self.L, j] + self.spins[i, (j+1)%self.L] + \
                    self.spins[(i-1)%self.L, j] + self.spins[i, (j-1)%self.L]
        dE = 2 * S * neighbors * self.J  # Energy change if the spin is flipped
        # Decide whether to flip the spin based on Metropolis criterion
        if dE < 0 or np.random.rand() < np.exp(-dE * self.beta):
            self.spins[i, j] = -S  # Flip the spin

    # Method to construct the transfer matrix for the model
    def transfer_matrix(self):
        TM = np.zeros((2**self.L, 2**self.L))  # Initialize transfer matrix
        # Loop over all possible spin configurations for two rows
        for i in range(2**self.L):
            for j in range(2**self.L):
                # Convert integers to binary spin configurations
                spin_config_i = [(i >> k) & 1 for k in range(self.L)]
                spin_config_j = [(j >> k) & 1 for k in range(self.L)]
                energy = 0
                # Calculate interaction energy between the two rows
                for k in range(self.L):
                    spin_i = 2 * spin_config_i[k] - 1  # Convert to -1 or 1
                    spin_j = 2 * spin_config_j[k] - 1  # Convert to -1 or 1
                    energy += -self.J * spin_i * spin_j  # Row interaction
                    if k < self.L - 1:
                        # Interaction between adjacent spins in the same row
                        energy += -self.J * spin_i * (2 * spin_config_i[k+1] - 1)
                # Set the matrix element to exp(-beta * energy)
                TM[i, j] = np.exp(-self.beta * energy)
        return TM

    # Method to calculate the partition function from the transfer matrix
    def partition_function(self):
        TM = self.transfer_matrix()  # Get the transfer matrix
        eigvals = np.linalg.eigvals(TM)  # Eigenvalues of the transfer matrix
        return np.sum(np.log(eigvals))  # Log of the partition function

    # Method to run the simulation for a given number of steps
    def run(self, steps):
        energies = []
        magnetizations = []
        # Perform the simulation for the specified number of steps
        for _ in range(steps):
            self.metropolis_step()  # Perform a Monte Carlo step
            energies.append(self.energy())  # Record the energy
            magnetizations.append(self.magnetization())  # Record the magnetization
        return np.array(energies), np.array(magnetizations)  # Return results

# Parameters for the simulation
L = 4  # Lattice size (smaller size for transfer matrix)
J = 1.0  # Interaction strength
T_min, T_max, T_steps = 1.0, 4.0, 20  # Temperature range and steps
steps_per_temp = 1000  # Monte Carlo steps per temperature

# Arrays to store results
temperatures = np.linspace(T_min, T_max, T_steps)
energies = np.zeros(T_steps)
magnetizations = np.zeros(T_steps)
partition_functions = np.zeros(T_steps)
model = IsingModel2D(L, J)  # Initialize the model

# Loop over temperatures and run the simulation
for i, T in enumerate(temperatures):
    model.beta = 1.0 / T  # Update beta for the current temperature
    E, M = model.run(steps_per_temp)  # Run the simulation
    energies[i] = E.mean()  # Average energy
    magnetizations[i] = np.abs(M.mean())  # Average magnetization
    partition_functions[i] = model.partition_function()  # Partition function

# Plotting the results
plt.figure(figsize=(12, 5))
plt.subplot(121)
plt.plot(temperatures, energies / L**2, 'o-', label='Energy')
plt.xlabel('Temperature')
plt.ylabel('Energy per spin')
plt.legend()

plt.subplot(122)
plt.plot(temperatures, magnetizations / L**2, 'o-', label='Magnetization')
plt.xlabel('Temperature')
plt.ylabel('Magnetization per spin')
plt.legend()

plt.tight_layout()
plt.show()