import re
import matplotlib.pyplot as plt

def extract_data_from_file(file_path):
    temperatures = []
    magnetizations = []
    system_sizes = []
    
    temp_pattern = re.compile(r'Temperature\s*=\s*(\d+\.\d+)')
    magnet_pattern = re.compile(r'Average Spin/Magnetization\s*=\s*([-+]?\d*\.\d+|\d+)')
    system_size_pattern = re.compile(r'System Size\s*=\s*(\d+)')
    
    current_temp = None
    current_system_size = None
    
    with open(file_path, 'r') as file:
        for line in file:
            size_match = system_size_pattern.search(line)
            if size_match:
                current_system_size = int(size_match.group(1))
                
            temp_match = temp_pattern.search(line)
            if temp_match:
                current_temp = float(temp_match.group(1))
                
            magnet_match = magnet_pattern.search(line)
            if magnet_match and current_temp is not None and current_system_size is not None:
                temperatures.append(current_temp)
                magnetizations.append(float(magnet_match.group(1)))
                system_sizes.append(current_system_size)
                current_temp = None
    
    return temperatures, magnetizations, system_sizes

def plot_absolute_magnetization(temperatures, magnetizations, system_sizes):
    abs_magnetizations = [abs(m) for m in magnetizations]
    
    size_colors = {100: 'blue', 150: 'orange', 200: 'green', 250: 'red', 300: 'purple'}  
    plt.figure(figsize=(8, 6))

    for size in sorted(set(system_sizes)):
        temp_for_size = [t for t, s in zip(temperatures, system_sizes) if s == size]
        abs_magnet_for_size = [m for m, s in zip(abs_magnetizations, system_sizes) if s == size]
        plt.plot(temp_for_size, abs_magnet_for_size, marker='o', linestyle='-', color=size_colors.get(size, 'black'), label=f'N = {size}')
    
    plt.title('Absolute Value of Average Magnetization vs Temperature for Different System Sizes')
    plt.xlabel('Temperature')
    plt.ylabel('Absolute Magnetization')
    plt.legend()
    plt.grid(True)
    plt.savefig('absolute_v_magnetization_vs_temperature.png')

file_path = 'results.txt'
temperatures, magnetizations, system_sizes = extract_data_from_file(file_path)
plot_absolute_magnetization(temperatures, magnetizations, system_sizes)