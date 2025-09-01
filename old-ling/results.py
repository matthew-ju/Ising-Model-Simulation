import pandas as pd

# Initialize lists to store the extracted data
temperatures = []
mean_magnetizations = []
specific_heats = []

# Open the results file and extract the data
with open("results.txt", "r") as file:
    lines = file.readlines()
    current_temp = None
    for line in lines:
        if line.startswith("Running simulation for"):
            # Extract the temperature
            current_temp = float(line.split(", T=")[1].strip())
        elif "Mean Magnetization:" in line and "Specific Heat:" in line:
            # Extract the magnetization and specific heat from the line
            parts = line.split(", ")
            mean_magnetization = float(parts[1].split(": ")[1])
            specific_heat = float(parts[2].split(": ")[1])
            
            # Append the temperature, magnetization, and specific heat to the lists
            temperatures.append(current_temp)
            mean_magnetizations.append(mean_magnetization)
            specific_heats.append(specific_heat)

# Create a DataFrame from the collected data
df = pd.DataFrame({
    'Temperature': temperatures,
    'Mean Magnetization': mean_magnetizations,
    'Specific Heat': specific_heats
})

# Save the DataFrame to an Excel file
df.to_excel("ising_simulation_results_final.xlsx", index=False)

print("Data has been organized and saved as 'ising_simulation_results_final.xlsx'")
