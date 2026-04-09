"""generate_gaussian_dataset.py — CLI utility for generating Gaussian random-field datasets.

Generates a matrix of i.i.d. Gaussian random values with zero mean and unit
variance, intended as pre-sampled random-field configurations for use in RFIM
simulations.  Each column of the output represents one independent disorder
realization; each row corresponds to one lattice site (for a 5×5 grid the
number of rows is 25).

Usage
-----
    python generate_gaussian_dataset.py                          # defaults
    python generate_gaussian_dataset.py --rows 25 --cols 200    # custom shape
    python generate_gaussian_dataset.py --output my_fields.xlsx # custom path

Examples
--------
    # Generate the default dataset used by the exact-enumeration scripts
    python generate_gaussian_dataset.py --rows 25 --cols 100 --output gaussian_fields.xlsx
"""

import argparse

import numpy as np
import pandas as pd


def generate_gaussian_fields(rows: int, cols: int, seed: int | None = None) -> np.ndarray:
    """Generate a matrix of i.i.d. standard-normal random values.

    Each column is an independent disorder realization; each row is a lattice
    site.  The values are drawn from N(0, 1) and should be scaled by σ at
    simulation time (e.g. ``field = dataset[:, col] * sigma``).

    Args:
        rows: Number of lattice sites per realization (e.g. 25 for a 5×5 grid).
        cols: Number of independent disorder realizations to generate.
        seed: Optional integer seed for reproducibility.  If ``None`` the
              global NumPy random state is used (non-deterministic).

    Returns:
        A ``(rows, cols)`` array of float64 values drawn from N(0, 1).
    """
    rng = np.random.default_rng(seed)
    return rng.standard_normal((rows, cols))


def save_to_excel(data: np.ndarray, output_path: str) -> None:
    """Write a NumPy array to an Excel workbook without index or header.

    Args:
        data: 2-D array to serialise.
        output_path: Destination ``.xlsx`` file path.  Parent directories must
                     already exist.
    """
    pd.DataFrame(data).to_excel(output_path, header=False, index=False)
    print(f"Saved {data.shape[0]} × {data.shape[1]} dataset → {output_path}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed :class:`argparse.Namespace` with attributes ``rows``, ``cols``,
        ``output``, and ``seed``.
    """
    parser = argparse.ArgumentParser(
        description="Generate a Gaussian random-field dataset for RFIM simulations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=25,
        help="Number of lattice sites per realization (rows in output).",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=100,
        help="Number of independent disorder realizations (columns in output).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="gaussian_fields.xlsx",
        help="Output .xlsx file path.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility.  Omit for a non-deterministic run.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    dataset = generate_gaussian_fields(rows=args.rows, cols=args.cols, seed=args.seed)
    save_to_excel(dataset, args.output)