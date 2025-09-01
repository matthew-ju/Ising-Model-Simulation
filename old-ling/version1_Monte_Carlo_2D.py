import numpy as np
import matplotlib.pyplot as plt
from numba import njit

@njit
def initialize_lattice(L):
    lattice = np.empty((L, L), dtype=np.int64)
    for i in range(L):
        for j in range(L):
            lattice[i, j] = 1 if np.random.rand() > 0.5 else -1
    return lattice

@njit
def calculate_energy(config):
    E = 0
    L = config.shape[0]
    for i in range(L):
        for j in range(L):
            spin = config[i, j]
            neighbors = config[(i+1) % L, j] + config[i, (j+1) % L] + config[(i-1) % L, j] + config[i, (j-1) % L]
            E -= spin * neighbors
    return E / 4.0 

@njit
def calculate_magnetization(config):
    return np.sum(config)

@njit
def metropolis_step(config, beta):
    L = config.shape[0]
    for _ in range(L * L): 
        x = np.random.randint(0, L)
        y = np.random.randint(0, L)
        spin = config[x, y]
        neighbors = config[(x+1) % L, y] + config[x, (y+1) % L] + config[(x-1) % L, y] + config[x, (y-1) % L]
        delta_E = 2 * spin * neighbors
        if delta_E < 0 or np.random.rand() < np.exp(-delta_E * beta):
            config[x, y] *= -1
    return config

@njit
def monte_carlo_simulation(L, T, n_steps):
    config = initialize_lattice(L)
    energy_list = np.zeros(n_steps)
    magnetization_list = np.zeros(n_steps)
    
    beta = 1.0 / T
    for step in range(n_steps):
        config = metropolis_step(config, beta)
        energy_list[step] = calculate_energy(config) / L**2
        magnetization_list[step] = np.abs(calculate_magnetization(config)) / L**2
        
    return energy_list, magnetization_list

lattice_sizes = [4, 8, 10, 12]
T_range = np.linspace(1, 7, 100)
n_steps = 1000
n_mc_sweeps = 500

# Arrays to store data for all lattice sizes
all_energy = {}
all_magnetization = {}
all_specific_heat = {}
all_susceptibility = {}
all_order_parameter = {}

for L in lattice_sizes:
    energies = []
    magnetizations = []
    specific_heats = []
    susceptibilities = []
    order_parameters = []
    
    for T in T_range:
        energy_list, magnetization_list = monte_carlo_simulation(L, T, n_mc_sweeps)
        
        mean_energy = np.mean(energy_list)
        mean_magnetization = np.mean(magnetization_list)
        specific_heat = np.var(energy_list) / T**2
        susceptibility = np.var(magnetization_list) / T
        
        energies.append(mean_energy)
        magnetizations.append(mean_magnetization)
        specific_heats.append(specific_heat)
        susceptibilities.append(susceptibility)
        order_parameters.append(mean_magnetization)
    
    all_energy[L] = energies
    all_magnetization[L] = magnetizations
    all_specific_heat[L] = specific_heats
    all_susceptibility[L] = susceptibilities
    all_order_parameter[L] = order_parameters

plt.figure()
plt.plot(T_range, all_energy[12], 'r', label='12x12')
plt.plot(T_range, all_energy[10], 'g', label='10x10')
plt.plot(T_range, all_energy[8], 'orange', label='8x8')
plt.plot(T_range, all_energy[4], 'b', label='4x4')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Energy')
plt.title('Energy vs Temperature')
plt.legend()
plt.savefig('energy_vs_temperature.png')

plt.figure()
plt.plot(T_range, all_susceptibility[12], 'r', label='12x12')
plt.plot(T_range, all_susceptibility[10], 'g', label='10x10')
plt.plot(T_range, all_susceptibility[8], 'orange', label='8x8')
plt.plot(T_range, all_susceptibility[4], 'b', label='4x4')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Magnetic Susceptibility')
plt.title('Magnetic Susceptibility vs Temperature')
plt.legend()
plt.savefig('magnetic_susceptibility_vs_temperature.png')

plt.figure()
plt.plot(T_range, all_order_parameter[12], 'r', label='12x12')
plt.plot(T_range, all_order_parameter[10], 'g', label='10x10')
plt.plot(T_range, all_order_parameter[8], 'orange', label='8x8')
plt.plot(T_range, all_order_parameter[4], 'b', label='4x4')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Order Parameter')
plt.title('Order Parameter vs Temperature')
plt.legend()
plt.savefig('order_parameter_vs_temperature.png')

plt.figure()
plt.plot(T_range, all_specific_heat[12], 'r', label='12x12')
plt.plot(T_range, all_specific_heat[10], 'g', label='10x10')
plt.plot(T_range, all_specific_heat[8], 'orange', label='8x8')
plt.plot(T_range, all_specific_heat[4], 'b', label='4x4')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Specific Heat')
plt.title('Specific Heat vs Temperature')
plt.legend()
plt.savefig('specific_heat_vs_temperature.png')