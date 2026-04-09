import numpy as np
import pandas as pd

rows = 25
columns = 100
mean = 0
variance = 1
gaussian_dataset = np.random.normal(mean, np.sqrt(variance), (rows, columns))

output_file_path = 'new_gaussian_dataset.xlsx'
pd.DataFrame(gaussian_dataset).to_excel(output_file_path, header=False, index=False)