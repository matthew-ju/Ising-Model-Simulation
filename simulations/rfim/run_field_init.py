import sys
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from ising.core import collect_stats
from ising.io import load_gaussian_data, save_results, get_repo_root
from ising.plotting import plot_config, plot_magnetization

# ── Parameters ───────────────────────────────────────────────────────────────
LATTICE_SIZE = 48
N_STEPS = 1_200_000
THERM_STEPS = 200_000
GAUSSIAN_FILE = "rfim_gaussian_data.xlsx" # From data/gaussian_fields/
SIGMA_COLUMNS = [
    (1.1, [50, 51, 52]),
    (1.0, [53, 54, 55]),
    (0.5, [56, 57, 58]),
]

T_RANGE = np.sort(np.concatenate((
    np.linspace(1.0, 2.0, 90), 
    np.linspace(2.0, 2.4, 80), 
    np.linspace(2.4, 6.0, 45)
)))
# ─────────────────────────────────────────────────────────────────────────────

def main():
    sim_id = datetime.now().strftime("%Y%m%d_%H%M%S_rfim_field_init")
    print(f"Starting Simulation: {sim_id}")
    
    fields = load_gaussian_data(GAUSSIAN_FILE).values
    results_collector = []
    magnetization_plots = {}

    for sigma, columns in SIGMA_COLUMNS:
        for col in columns:
            print(f"Running sigma={sigma}, col={col}...")
            field_sigma = fields[:, col] * sigma
            
            mag_curve = []
            final_config = None
            
            for T in T_range:
                # Use the new core logic
                e, m, heat, chi, config = collect_stats(
                    LATTICE_SIZE, T, N_STEPS, THERM_STEPS, 
                    random_field=field_sigma.flatten(),
                    init_mode="field_aligned"
                )
                mag_curve.append(m)
                final_config = config
                
                results_collector.append({
                    "sigma": sigma,
                    "col": col,
                    "T": T,
                    "energy": e,
                    "magnetization": m,
                    "specific_heat": heat,
                    "susceptibility": chi
                })

            label = f"σ={sigma}, col={col}"
            magnetization_plots[label] = mag_curve
            
            # Save final config plot
            plot_dir = get_repo_root() / "data" / "results" / "rfim" / sim_id / "configs"
            plot_dir.mkdir(parents=True, exist_ok=True)
            plot_config(
                final_config, 
                f"Final Config | {label}, T={T_RANGE[0]:.1f}", 
                plot_dir / f"config_sigma_{sigma}_col_{col}.png"
            )

    # Save Excel Results
    df = pd.DataFrame(results_collector)
    save_results(df, f"rfim/{sim_id}", "sim_data")
    
    # Save Magnetization Plot
    plot_magnetization(
        T_RANGE, magnetization_plots, 
        "RFIM Magnetization (Field-Aligned Init)", 
        get_repo_root() / "data" / "results" / "rfim" / sim_id / "magnetization_v_T.png"
    )
    
    print(f"Simulation {sim_id} complete.")

if __name__ == "__main__":
    main()
