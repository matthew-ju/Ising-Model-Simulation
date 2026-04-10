import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def plot_config(config: np.ndarray, title: str, output_path: Path):
    plt.figure()
    plt.imshow(config, cmap="bwr", vmin=-1, vmax=1)
    plt.title(title)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

def plot_magnetization(T_range: np.ndarray, mag_dict: dict, title: str, output_path: Path):
    """Plot magnetization vs temperature for multiple realizations.
    
    mag_dict: {label: [values]}
    """
    plt.figure()
    for label, values in mag_dict.items():
        plt.plot(T_range, values, label=label)
    plt.xlabel("Temperature (k_B T / J)")
    plt.ylabel("Magnetization ⟨|m|⟩")
    plt.title(title)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
