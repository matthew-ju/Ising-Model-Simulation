import os
from pathlib import Path
import pandas as pd

def get_repo_root() -> Path:
    """Find the repository root directory."""
    return Path(__file__).parent.parent.parent

def load_gaussian_data(filename: str = "gaussian_fields.xlsx") -> pd.DataFrame:
    """Load random field data from the data/raw directory."""
    root = get_repo_root()
    path = root / "data" / "raw" / filename
    if not path.exists():
        # Fallback to current dir or data/gaussian_fields for compatibility
        path = root / "data" / "gaussian_fields" / filename
    return pd.read_excel(path, header=None)

def save_results(df: pd.DataFrame, category: str, name: str):
    """Save results to data/results/<category>/<name>.xlsx."""
    root = get_repo_root()
    output_dir = root / "data" / "results" / category
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{name}.xlsx"
    df.to_excel(output_path, index=False)
    print(f"Results saved to {output_path}")
