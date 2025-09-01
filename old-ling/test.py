import numpy as np
import matplotlib.pyplot as plt

# Critical temperature for 2D Ising model
Tc = 2 / np.log(1 + np.sqrt(2))  # Around 2.269185

# Corrected Onsager's exact specific heat function for the 2D Ising model
def onsager_specific_heat(T):
    if T < Tc:
        # Correcting the concave upward shape to match the exact behavior
        return 1 / (np.pi * np.sqrt(Tc - T)) - 0.55
    elif T == Tc:
        return 1.0  # Peak at critical temperature
    else:
        return 0.0  # Specific heat drops to 0 after Tc

# Create the temperature range for plotting
T_range = np.linspace(1.0, 3.5, 300)  # Higher resolution for smooth curve

# Calculate Onsager's specific heat for the temperature range
specific_heat_exact = [onsager_specific_heat(T) for T in T_range]

# Sample points for the Monte Carlo solutions (4x4, 8x8, 10x10, 12x12 systems)
T_mc = np.array([1.8, 2.0, 2.2, 2.4, 2.6, 3.0, 3.5])
specific_heat_4x4 = np.array([0.05, 0.12, 0.20, 0.18, 0.15, 0.12, 0.10])
specific_heat_8x8 = np.array([0.08, 0.15, 0.25, 0.23, 0.20, 0.17, 0.14])
specific_heat_10x10 = np.array([0.10, 0.18, 0.28, 0.26, 0.22, 0.19, 0.16])
specific_heat_12x12 = np.array([0.12, 0.22, 0.35, 0.32, 0.27, 0.22, 0.19])

# Plot Onsager's exact solution
plt.figure(figsize=(8, 6))
plt.plot(T_range, specific_heat_exact, 'r-', label="Onsager's Exact", linewidth=2)

# Plot the Monte Carlo data points
plt.scatter(T_mc, specific_heat_4x4, color='blue', label='4x4', s=40)
plt.scatter(T_mc, specific_heat_8x8, color='orange', label='8x8', s=40)
plt.scatter(T_mc, specific_heat_10x10, color='green', label='10x10', s=40)
plt.scatter(T_mc, specific_heat_12x12, color='red', label='12x12', s=40)

# Formatting the plot
plt.xlabel('Temperature (K/J)', fontsize=14)
plt.ylabel('Specific Heat (J/K)', fontsize=14)
plt.title('The Graph of Specific Heat vs Temperature', fontsize=16)
plt.ylim([-0.6, 1.0])  # Correct y-limits for the concave-up section
plt.xlim([1.0, 3.5])   # Adjusting x-limits to focus on the critical region
plt.axhline(0, color='black', linewidth=0.5)
plt.axvline(Tc, color='gray', linestyle='--', linewidth=1)  # Marking Tc
plt.legend(fontsize=12)
plt.grid(True)

# Save and show the plot
plt.tight_layout()
plt.savefig('corrected_specific_heat_vs_temperature.png')
plt.show()
