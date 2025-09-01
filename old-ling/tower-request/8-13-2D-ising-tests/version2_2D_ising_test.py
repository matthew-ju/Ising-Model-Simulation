import numpy as np
import matplotlib.pyplot as plt

class IsingModel2D:
    def __init__(self, L, J=1.0, beta=1.0):
        self.L = L  # Lattice size (LxL)
        self.J = J  # Interaction strength
        self.beta = beta  # 1/kT
        self.spins = np.ones((L, L), dtype=int)  # Initialize spins (all +1)

    def energy(self):
        # Calculate the energy of the current spin configuration
        E = 0
        for i in range(self.L):
            for j in range(self.L):
                S = self.spins[i, j]
                neighbors = self.spins[(i+1)%self.L, j] + self.spins[i, (j+1)%self.L] + \
                            self.spins[(i-1)%self.L, j] + self.spins[i, (j-1)%self.L]
                E += -self.J * S * neighbors
        return E / 2  # Each pair counted twice

    def magnetization(self):
        return np.sum(self.spins)

    def metropolis_step(self):
        # Metropolis algorithm for a single Monte Carlo step
        i = np.random.randint(0, self.L)
        j = np.random.randint(0, self.L)
        S = self.spins[i, j]
        neighbors = self.spins[(i+1)%self.L, j] + self.spins[i, (j+1)%self.L] + \
                    self.spins[(i-1)%self.L, j] + self.spins[i, (j-1)%self.L]
        dE = 2 * S * neighbors * self.J
        if dE < 0 or np.random.rand() < np.exp(-dE * self.beta):
            self.spins[i, j] = -S

    def transfer_matrix(self):
        """Calculate the partition function using the transfer matrix method."""
        TM = np.zeros((2**self.L, 2**self.L))
        for i in range(2**self.L):
            for j in range(2**self.L):
                spin_config_i = [(i >> k) & 1 for k in range(self.L)]
                spin_config_j = [(j >> k) & 1 for k in range(self.L)]
                energy = 0
                for k in range(self.L):
                    spin_i = 2 * spin_config_i[k] - 1
                    spin_j = 2 * spin_config_j[k] - 1
                    energy += -self.J * spin_i * spin_j
                    if k < self.L - 1:
                        energy += -self.J * spin_i * spin_config_i[k+1] * 2 - 1
                TM[i, j] = np.exp(-self.beta * energy)
        return TM

    def partition_function(self):
        """Calculate the partition function from the transfer matrix."""
        TM = self.transfer_matrix()
        eigvals = np.linalg.eigvals(TM)
        return np.sum(np.log(eigvals))

    def run(self, steps):
        energies = []
        magnetizations = []
        for _ in range(steps):
            self.metropolis_step()
            energies.append(self.energy())
            magnetizations.append(self.magnetization())
        return np.array(energies), np.array(magnetizations)

# Parameters
L = 4  # Lattice size (smaller size for transfer matrix)
J = 1.0  # Interaction strength
T_min, T_max, T_steps = 1.0, 4.0, 20  # Temperature range and steps
steps_per_temp = 1000  # Monte Carlo steps per temperature

# Simulation
temperatures = np.linspace(T_min, T_max, T_steps)
energies = np.zeros(T_steps)
magnetizations = np.zeros(T_steps)
partition_functions = np.zeros(T_steps)
model = IsingModel2D(L, J)

for i, T in enumerate(temperatures):
    model.beta = 1.0 / T
    E, M = model.run(steps_per_temp)
    energies[i] = E.mean()
    magnetizations[i] = np.abs(M.mean())
    partition_functions[i] = model.partition_function()

# Plotting results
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
