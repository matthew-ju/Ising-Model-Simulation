import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import pandas as pd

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
    return E / 4.0  # Normalize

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

def monte_carlo_simulation(L, T, n_steps, n_runs=10, thermalization_steps=100, progress_interval=200):
    beta = 1.0 / T
    energy_accumulator = np.zeros(n_steps - thermalization_steps)
    magnetization_accumulator = np.zeros(n_steps - thermalization_steps)
    energy_squared_accumulator = np.zeros(n_steps - thermalization_steps)

    for run in range(n_runs):
        config = initialize_lattice(L)
        # Ignore first thermalization steps
        for _ in range(thermalization_steps):
            config = metropolis_step(config, beta)
        
        for step in range(n_steps - thermalization_steps):
            config = metropolis_step(config, beta)
            energy = calculate_energy(config) / L**2
            magnetization = np.abs(calculate_magnetization(config)) / L**2

            energy_accumulator[step] += energy
            energy_squared_accumulator[step] += energy**2
            magnetization_accumulator[step] += magnetization
            
            # Print progress after 200 steps
            if step % progress_interval == 0 and step != 0:
                avg_magnetization = np.mean(magnetization_accumulator[:step+1])
                avg_energy = np.mean(energy_accumulator[:step+1])
                avg_energy_squared = np.mean(energy_squared_accumulator[:step+1])
                specific_heat = (avg_energy_squared - avg_energy**2) * beta**2 * L**2
                
                # Print data that matches the plots
                print(f"Run: {run+1}/{n_runs}, Step: {step+1}/{n_steps-thermalization_steps}, Temperature: {T:.2f}")
                print(f"Average Magnetization: {avg_magnetization}")
                print(f"Specific Heat: {specific_heat}\n")
    
    # Return accumulated lists for plotting
    energy_list = energy_accumulator / n_runs
    magnetization_list = magnetization_accumulator / n_runs 
    return energy_list, magnetization_list

lattice_sizes = [12]
T_range = np.linspace(1, 7, 100)
n_steps = 2000
n_runs = 10 
thermalization_steps = 1000
progress_interval = 200  # Set to 500 steps

all_energy = {}
all_magnetization = {}
all_specific_heat = {}
all_susceptibility = {}
all_order_parameter = {}
results = []

for L in lattice_sizes:
    energies = []
    magnetizations = []
    specific_heats = []
    susceptibilities = []
    order_parameters = []
    
    for T in T_range:
        energy_list, magnetization_list = monte_carlo_simulation(L, T, n_steps, n_runs, thermalization_steps, progress_interval)
        mean_energy = np.mean(energy_list)
        mean_magnetization = np.mean(magnetization_list)
        specific_heat = (np.var(energy_list) / T**2) * L**2 
        susceptibility = (np.var(magnetization_list) / T) * L**2  
        energies.append(mean_energy)
        magnetizations.append(mean_magnetization)
        specific_heats.append(specific_heat)
        susceptibilities.append(susceptibility)
        order_parameters.append(mean_magnetization)
        
        # Append data to results
        results.append({
            'Lattice Size': L,
            'Temperature': T,
            'Average Energy': mean_energy,
            'Average Magnetization': mean_magnetization,
            'Specific Heat': specific_heat,
            'Susceptibility': susceptibility,
            'Order Parameter': mean_magnetization
        })
    
    all_energy[L] = energies
    all_magnetization[L] = magnetizations
    all_specific_heat[L] = specific_heats
    all_susceptibility[L] = susceptibilities
    all_order_parameter[L] = order_parameters

# Plotting Energy vs Temperature
plt.figure()
plt.plot(T_range, all_energy[L], 'r', label='12x12')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Energy (J)')
plt.title('Energy vs Temperature')
plt.legend()
plt.savefig('energy_vs_temperature.png')

# Plotting Magnetic Susceptibility vs Temperature
plt.figure()
plt.plot(T_range, all_susceptibility[L], 'r', label='12x12')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Magnetic Susceptibility')
plt.title('Magnetic Susceptibility vs Temperature')
plt.legend()
plt.savefig('magnetic_susceptibility_vs_temperature.png')

# Plotting Order Parameter vs Temperature
plt.figure()
plt.plot(T_range, all_order_parameter[L], 'r', label='12x12')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Order Parameter')
plt.title('Order Parameter vs Temperature')
plt.legend()
plt.savefig('order_parameter_vs_temperature.png')

# Plotting Specific Heat vs Temperature
plt.figure()
plt.plot(T_range, all_specific_heat[L], 'r', label='12x12')
plt.xlabel('Temperature (K/J)')
plt.ylabel('Specific Heat (J/K)')
plt.title('Specific Heat vs Temperature')
plt.legend()
plt.savefig('specific_heat_vs_temperature.png')

# Save results to an Excel file
df = pd.DataFrame(results)
df.to_excel('simulation_results.xlsx', index=False)

print("Simulation complete. Results saved to 'simulation_results.xlsx'")
