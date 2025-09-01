Monte Carlo simulation for the 2D Ising model, notably using NumPy and Numba. Explores the following:

Relationships between average spin, magnetizations, susceptibility, energy, critical temperatures, and time of 2D Ising models of various square lattice sizes (i.e., 50, 150, 250).

Monte Carlo run of a 48x48 lattice using H=-J * sum(S_iS_j)-sum(h_iS_j) Hamiltonian and Gaussian-distributed random field.

2D Ising spin models for different sigmas for 48x48 lattice through 3 different approaches:

Initial spin configuration is exactly the same as the local random field. If the field is 0 at the position, randomly pick a direction.
Initial spin configuration is completely random.
Initial spin configuration is in a ferromagnetic state (all spins up).
Temperature, mean energy, mean susceptibility, specific heat, and mean magnetization for 3 different realizations of the same sigma ("lack of self-averaging") .

Brute force way using a 3-state model to find the ground state (lowest) energy distribution, as well as pure/random exact calculations.