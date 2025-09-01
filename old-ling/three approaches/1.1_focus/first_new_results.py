import pandas as pd

file_path = '1.2_million_sigma_1.1_spin_model_data.txt'

sigma_1_1_50_data = {'Temperature': [], 'Mean Energy': [], 'Mean Susceptibility': [], 'Specific Heat': [], 'Mean Magnetization': []}
sigma_1_1_51_data = {'Temperature': [], 'Mean Energy': [], 'Mean Susceptibility': [], 'Specific Heat': [], 'Mean Magnetization': []}
sigma_1_1_52_data = {'Temperature': [], 'Mean Energy': [], 'Mean Susceptibility': [], 'Specific Heat': [], 'Mean Magnetization': []}
sigma_1_53_data = {'Temperature': [], 'Mean Energy': [], 'Mean Susceptibility': [], 'Specific Heat': [], 'Mean Magnetization': []}
sigma_1_54_data = {'Temperature': [], 'Mean Energy': [], 'Mean Susceptibility': [], 'Specific Heat': [], 'Mean Magnetization': []}
sigma_1_55_data = {'Temperature': [], 'Mean Energy': [], 'Mean Susceptibility': [], 'Specific Heat': [], 'Mean Magnetization': []}
sigma_0_5_56_data = {'Temperature': [], 'Mean Energy': [], 'Mean Susceptibility': [], 'Specific Heat': [], 'Mean Magnetization': []}
sigma_0_5_57_data = {'Temperature': [], 'Mean Energy': [], 'Mean Susceptibility': [], 'Specific Heat': [], 'Mean Magnetization': []}
sigma_0_5_58_data = {'Temperature': [], 'Mean Energy': [], 'Mean Susceptibility': [], 'Specific Heat': [], 'Mean Magnetization': []}


def parse_results(file_path):
    with open(file_path, 'r') as file:
        current_sigma = None
        for line in file:
            if 'Simulation for sigma = 1.1, column = 8' in line:
                current_sigma = 1_1_50
            elif 'Simulation for sigma = 1.1, column = 15' in line:
                current_sigma = 1_1_51
            elif 'Simulation for sigma = 1.1, column = 16' in line:
                current_sigma = 1_1_52
            elif 'Simulation for sigma = 1, column = 1' in line:
                current_sigma = 1_53
            elif 'Simulation for sigma = 1, column = 19' in line:
                current_sigma = 1_54
            elif 'Simulation for sigma = 1, column = 20' in line:
                current_sigma = 1_55
            elif 'Simulation for sigma = 0.5, column = 10' in line:
                current_sigma = 5_56
            elif 'Simulation for sigma = 0.5, column = 17' in line:
                current_sigma = 5_57
            elif 'Simulation for sigma = 0.5, column = 18' in line:
                current_sigma = 5_58
            elif 'Step:' in line:
                temperature = float(line.split('T = ')[1].strip())
            elif 'Mean Energy:' in line:
                mean_energy = float(line.split(': ')[1].strip())
            elif 'Mean Susceptibility:' in line:
                mean_susceptibility = float(line.split(': ')[1].strip())
            elif 'Specific Heat:' in line:
                specific_heat = float(line.split(': ')[1].strip())
            elif 'Mean Magnetization:' in line:
                mean_magnetization = float(line.split(': ')[1].strip())

                if current_sigma == 1_1_50:
                    sigma_1_1_50_data['Temperature'].append(temperature)
                    sigma_1_1_50_data['Mean Energy'].append(mean_energy)
                    sigma_1_1_50_data['Mean Susceptibility'].append(mean_susceptibility)
                    sigma_1_1_50_data['Specific Heat'].append(specific_heat)
                    sigma_1_1_50_data['Mean Magnetization'].append(mean_magnetization)
                elif current_sigma == 1_1_51:
                    sigma_1_1_51_data['Temperature'].append(temperature)
                    sigma_1_1_51_data['Mean Energy'].append(mean_energy)
                    sigma_1_1_51_data['Mean Susceptibility'].append(mean_susceptibility)
                    sigma_1_1_51_data['Specific Heat'].append(specific_heat)
                    sigma_1_1_51_data['Mean Magnetization'].append(mean_magnetization)
                elif current_sigma == 1_1_52:
                    sigma_1_1_52_data['Temperature'].append(temperature)
                    sigma_1_1_52_data['Mean Energy'].append(mean_energy)
                    sigma_1_1_52_data['Mean Susceptibility'].append(mean_susceptibility)
                    sigma_1_1_52_data['Specific Heat'].append(specific_heat)
                    sigma_1_1_52_data['Mean Magnetization'].append(mean_magnetization)
                elif current_sigma == 1_53:
                    sigma_1_53_data['Temperature'].append(temperature)
                    sigma_1_53_data['Mean Energy'].append(mean_energy)
                    sigma_1_53_data['Mean Susceptibility'].append(mean_susceptibility)
                    sigma_1_53_data['Specific Heat'].append(specific_heat)
                    sigma_1_53_data['Mean Magnetization'].append(mean_magnetization)
                elif current_sigma == 1_54:
                    sigma_1_54_data['Temperature'].append(temperature)
                    sigma_1_54_data['Mean Energy'].append(mean_energy)
                    sigma_1_54_data['Mean Susceptibility'].append(mean_susceptibility)
                    sigma_1_54_data['Specific Heat'].append(specific_heat)
                    sigma_1_54_data['Mean Magnetization'].append(mean_magnetization)
                elif current_sigma == 1_55:
                    sigma_1_55_data['Temperature'].append(temperature)
                    sigma_1_55_data['Mean Energy'].append(mean_energy)
                    sigma_1_55_data['Mean Susceptibility'].append(mean_susceptibility)
                    sigma_1_55_data['Specific Heat'].append(specific_heat)
                    sigma_1_55_data['Mean Magnetization'].append(mean_magnetization)
                elif current_sigma == 5_56:
                    sigma_0_5_56_data['Temperature'].append(temperature)
                    sigma_0_5_56_data['Mean Energy'].append(mean_energy)
                    sigma_0_5_56_data['Mean Susceptibility'].append(mean_susceptibility)
                    sigma_0_5_56_data['Specific Heat'].append(specific_heat)
                    sigma_0_5_56_data['Mean Magnetization'].append(mean_magnetization)
                elif current_sigma == 5_57:
                    sigma_0_5_57_data['Temperature'].append(temperature)
                    sigma_0_5_57_data['Mean Energy'].append(mean_energy)
                    sigma_0_5_57_data['Mean Susceptibility'].append(mean_susceptibility)
                    sigma_0_5_57_data['Specific Heat'].append(specific_heat)
                    sigma_0_5_57_data['Mean Magnetization'].append(mean_magnetization)
                elif current_sigma == 5_58:
                    sigma_0_5_58_data['Temperature'].append(temperature)
                    sigma_0_5_58_data['Mean Energy'].append(mean_energy)
                    sigma_0_5_58_data['Mean Susceptibility'].append(mean_susceptibility)
                    sigma_0_5_58_data['Specific Heat'].append(specific_heat)
                    sigma_0_5_58_data['Mean Magnetization'].append(mean_magnetization)

parse_results(file_path)

sigma_1_1_50_df = pd.DataFrame(sigma_1_1_50_data)
sigma_1_1_51_df = pd.DataFrame(sigma_1_1_52_data)
sigma_1_1_52_df = pd.DataFrame(sigma_1_1_52_data)
sigma_1_53_df = pd.DataFrame(sigma_1_53_data)
sigma_1_54_df = pd.DataFrame(sigma_1_54_data)
sigma_1_55_df = pd.DataFrame(sigma_1_55_data)
sigma_0_5_56_df = pd.DataFrame(sigma_0_5_56_data)
sigma_0_5_57_df = pd.DataFrame(sigma_0_5_57_data)
sigma_0_5_58_df = pd.DataFrame(sigma_0_5_58_data)

output_file = '1.2_million_spin_model_data.xlsx'
with pd.ExcelWriter(output_file) as writer:
    sigma_1_1_50_df.to_excel(writer, sheet_name='Sigma_1.1_col_8', index=False)
    sigma_1_1_51_df.to_excel(writer, sheet_name='Sigma_1.1_col_15', index=False)
    sigma_1_1_52_df.to_excel(writer, sheet_name='Sigma_1.1_col_16', index=False)
    sigma_1_53_df.to_excel(writer, sheet_name='Sigma_1_col_1', index=False)
    sigma_1_54_df.to_excel(writer, sheet_name='Sigma_1_col_19', index=False)
    sigma_1_55_df.to_excel(writer, sheet_name='Sigma_1_col_20', index=False)
    sigma_0_5_56_df.to_excel(writer, sheet_name='Sigma_0.5_col_10', index=False)
    sigma_0_5_57_df.to_excel(writer, sheet_name='Sigma_0.5_col_17', index=False)
    sigma_0_5_58_df.to_excel(writer, sheet_name='Sigma_0.5_col_18', index=False)

print(f"Data has been saved to {output_file}")
