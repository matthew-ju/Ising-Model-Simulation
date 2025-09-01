import pandas as pd
import numpy as np

T_range_critical = np.linspace(2.0, 2.4, 80)
T_range_non_critical = np.concatenate((np.linspace(1.0, 2.0, 80), np.linspace(2.4, 7.0, 50)))

T_range = np.concatenate((T_range_non_critical, T_range_critical))
T_range.sort()

temperatures = []
mean_energies = []
mean_magnetizations = []
specific_heats = []
susceptibilities = []

temp_index = -1

with open('results.txt', 'r') as file:
    for line in file:
        if "Completed" in line:
            temp_index += 1
            if temp_index < len(T_range):
                current_temperature = T_range[temp_index]
        
        if "Mean Energy" in line:
            if temp_index >= 0 and temp_index < len(T_range):
                mean_energy = float(line.split(": ")[1])
                mean_energies.append(mean_energy)
                temperatures.append(current_temperature)
        elif "Mean Magnetization" in line:
            if temp_index >= 0 and temp_index < len(T_range):
                mean_magnetization = float(line.split(": ")[1])
                mean_magnetizations.append(mean_magnetization)
        elif "Specific Heat" in line:
            if temp_index >= 0 and temp_index < len(T_range):
                specific_heat = float(line.split(": ")[1])
                specific_heats.append(specific_heat)
        elif "Susceptibility" in line:
            if temp_index >= 0 and temp_index < len(T_range):
                susceptibility = float(line.split(": ")[1])
                susceptibilities.append(susceptibility)

data = {
    'Temperature': temperatures,
    'Mean Energy': mean_energies,
    'Mean Magnetization': mean_magnetizations,
    'Specific Heat': specific_heats,
    'Susceptibility': susceptibilities
}

df = pd.DataFrame(data)

output_file = 'monte_carlo_results.xlsx'
df.to_excel(output_file, index=False)

print(f"Data has been saved to {output_file}")
