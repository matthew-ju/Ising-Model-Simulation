import pandas as pd
import re

# File paths for input data and output Excel file
input_file = 'sigma_1.1_spin_model_data.txt'
output_file = 'spin_model_results.xlsx'

# Define regex patterns to extract data
temperature_pattern = re.compile(r'at T = ([\d\.]+)')
energy_pattern = re.compile(r'Mean Energy:\s+([-\d\.]+)')
susceptibility_pattern = re.compile(r'Mean Susceptibility:\s+([-\d\.]+)')
specific_heat_pattern = re.compile(r'Specific Heat:\s+([-\d\.]+)')
magnetization_pattern = re.compile(r'Mean Magnetization:\s+([-\d\.]+)')

# Initialize storage for extracted data for different sheets
data = {
    (1.1, 8): [],
    (1.1, 15): [],
    (1.1, 16): [],
    (1.05, 10): [],
    (1, 1): []
}

# Helper function to determine the current key (sigma, col) based on a line
def get_key_from_line(line):
    if 'sigma = 1.1, column = 8' in line:
        return (1.1, 8)
    elif 'sigma = 1.1, column = 15' in line:
        return (1.1, 15)
    elif 'sigma = 1.1, column = 16' in line:
        return (1.1, 16)
    elif 'sigma = 1.05, column = 10' in line:
        return (1.05, 10)
    elif 'sigma = 1, column = 1' in line:
        return (1, 1)
    return None

# Read the input file and extract data
current_key = None
current_temperature = None

with open(input_file, 'r') as file:
    for line in file:
        # Check if the line indicates a new simulation block (key update)
        new_key = get_key_from_line(line)
        if new_key:
            current_key = new_key

        # Extract temperature
        temp_match = temperature_pattern.search(line)
        if temp_match:
            current_temperature = float(temp_match.group(1))

        # Extract energy, susceptibility, specific heat, and magnetization
        energy_match = energy_pattern.search(line)
        susceptibility_match = susceptibility_pattern.search(line)
        specific_heat_match = specific_heat_pattern.search(line)
        magnetization_match = magnetization_pattern.search(line)

        # If all measurements are found, store them under the current key
        if (
            current_key
            and current_temperature is not None
            and energy_match
            and susceptibility_match
            and specific_heat_match
            and magnetization_match
        ):
            mean_energy = float(energy_match.group(1))
            susceptibility = float(susceptibility_match.group(1))
            specific_heat = float(specific_heat_match.group(1))
            mean_magnetization = float(magnetization_match.group(1))

            # Append the data to the correct sheet based on the key
            data[current_key].append([
                current_temperature, mean_energy, susceptibility, specific_heat, mean_magnetization
            ])

# Write the data to an Excel file with multiple sheets
with pd.ExcelWriter(output_file) as writer:
    for (sigma, col), rows in data.items():
        # Convert the data to a DataFrame
        df = pd.DataFrame(rows, columns=[
            'Temperature', 'Mean Energy', 'Mean Susceptibility', 'Specific Heat', 'Mean Magnetization'
        ])

        # Save the DataFrame to the appropriate sheet
        sheet_name = f'sigma_{sigma}_col_{col}'
        df.to_excel(writer, sheet_name=sheet_name, index=False)

print(f"Data successfully saved to {output_file}")
