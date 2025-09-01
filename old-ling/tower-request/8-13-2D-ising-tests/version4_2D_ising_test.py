import numpy as np

# Parameters
L = 10  # Lattice size (LxL)
J = 1.0  # Interaction strength
k_B = 1.0  # Boltzmann constant
temperatures = np.linspace(2.0, 3.5, 100)  # Temperature range

# Initialize lattice with random spins (+1 or -1)
lattice = np.random.choice([-1, 1], size=(L, L))

def energy(lattice):
    """Calculate the energy of the lattice."""
    E = 0
    for i in range(L):
        for j in range(L):
            spin = lattice[i, j]
            # Periodic boundary conditions
            neighbors = lattice[(i+1)%L, j] + lattice[i, (j+1)%L] + lattice[(i-1)%L, j] + lattice[i, (j-1)%L]
            E += -J * spin * neighbors
    return E / 2.0  # Each pair counted twice

def magnetization(lattice):
    """Calculate the magnetization of the lattice."""
    return np.sum(lattice)

def transfer_matrix(lattice):
    """Construct the transfer matrix."""
    # This is a placeholder. Implementing the full transfer matrix for a 2D Ising model requires complex calculations.
    # Here we outline the idea with a simplified approach.
    pass

def mean_field_approximation(T):
    """Mean Field Approximation for critical behavior."""
    # Placeholder for the mean field calculation
    # Normally, you would calculate the magnetization as a function of temperature and coupling constants
    M = 0  # Magnetization
    return M

def monte_carlo_simulation(temperatures):
    """Perform the Monte Carlo simulation over a range of temperatures."""
    M_vals = []
    for T in temperatures:
        # Metropolis algorithm to update spins
        for _ in range(L * L * 100):  # Number of iterations
            i = np.random.randint(0, L)
            j = np.random.randint(0, L)
            spin = lattice[i, j]
            # Periodic boundary conditions
            neighbors = lattice[(i+1)%L, j] + lattice[i, (j+1)%L] + lattice[(i-1)%L, j] + lattice[i, (j-1)%L]
            dE = 2 * J * spin * neighbors
            if dE < 0 or np.random.rand() < np.exp(-dE / (k_B * T)):
                lattice[i, j] = -spin  # Flip the spin
            
        M_vals.append(magnetization(lattice) / (L * L))
    
    return M_vals

# Run the Monte Carlo simulation
magnetizations = monte_carlo_simulation(temperatures)

# Plot the results
import matplotlib.pyplot as plt
plt.plot(temperatures, magnetizations, label='Magnetization')
plt.xlabel('Temperature')
plt.ylabel('Magnetization')
plt.legend()
plt.title('2D Ising Model')
plt.show()
