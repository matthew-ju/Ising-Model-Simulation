"""post_process.py — Parse simulation log files and export results to Excel.

Reads a raw text log produced by an RFIM Monte Carlo run (e.g. the output
of approach_1_field_init.py redirected to a file) and extracts per-
temperature thermodynamic quantities (energy, susceptibility, specific heat,
magnetization) for each (σ, column) combination.

Each combination is written to a separate sheet in an output Excel workbook,
enabling downstream analysis in pandas or Excel.

Usage
-----
    python post_process.py                        # uses defaults below
    python post_process.py --input my_log.txt --output results.xlsx
"""

import argparse
import re

import pandas as pd


# ── Default file paths ───────────────────────────────────────────────────────
DEFAULT_INPUT: str = "sigma_1.1_spin_model_data.txt"
DEFAULT_OUTPUT: str = "spin_model_results.xlsx"

# Keys identifying each (sigma, column) simulation block in the log file
SIMULATION_KEYS: list[tuple[float, int]] = [
    (1.1, 8),
    (1.1, 15),
    (1.1, 16),
    (1.05, 10),
    (1.0, 1),
]
# ─────────────────────────────────────────────────────────────────────────────

# Compiled regex patterns for extracting scalar values from log lines
_RE_TEMPERATURE   = re.compile(r"at T = ([\d\.]+)")
_RE_ENERGY        = re.compile(r"Mean Energy:\s+([-\d\.]+)")
_RE_SUSCEPTIBILITY = re.compile(r"Mean Susceptibility:\s+([-\d\.]+)")
_RE_SPECIFIC_HEAT = re.compile(r"Specific Heat:\s+([-\d\.]+)")
_RE_MAGNETIZATION = re.compile(r"Mean Magnetization:\s+([-\d\.]+)")


def get_key_from_line(line: str) -> tuple[float, int] | None:
    """Identify which (sigma, column) block a log line belongs to.

    Checks whether the line contains a simulation-header string for any of
    the known (sigma, column) pairs defined in ``SIMULATION_KEYS``.

    Args:
        line: A single text line from the simulation log file.

    Returns:
        The matching ``(sigma, col)`` key tuple, or ``None`` if the line is
        not a simulation header.
    """
    for sigma, col in SIMULATION_KEYS:
        if f"sigma = {sigma}, column = {col}" in line:
            return (sigma, col)
    return None


def parse_log(input_path: str) -> dict[tuple[float, int], list[list[float]]]:
    """Parse a simulation log file and extract tabular thermodynamic data.

    Scans the file line-by-line, identifies simulation-block headers to track
    the active (sigma, column) key, then accumulates rows of
    [Temperature, Mean Energy, Mean Susceptibility, Specific Heat, Mean Magnetization]
    whenever all five quantities appear consecutively in the log.

    Args:
        input_path: Path to the raw simulation log text file.

    Returns:
        Dict mapping each ``(sigma, col)`` key to a list of data rows, where
        each row is ``[temperature, energy, susceptibility, specific_heat, magnetization]``.
    """
    data: dict[tuple[float, int], list[list[float]]] = {key: [] for key in SIMULATION_KEYS}
    current_key: tuple[float, int] | None = None
    current_temperature: float | None = None

    with open(input_path, "r") as fh:
        for line in fh:
            new_key = get_key_from_line(line)
            if new_key is not None:
                current_key = new_key
                continue

            if m := _RE_TEMPERATURE.search(line):
                current_temperature = float(m.group(1))

            e_match   = _RE_ENERGY.search(line)
            s_match   = _RE_SUSCEPTIBILITY.search(line)
            c_match   = _RE_SPECIFIC_HEAT.search(line)
            mag_match = _RE_MAGNETIZATION.search(line)

            if current_key and current_temperature is not None and all(
                [e_match, s_match, c_match, mag_match]
            ):
                data[current_key].append([
                    current_temperature,
                    float(e_match.group(1)),
                    float(s_match.group(1)),
                    float(c_match.group(1)),
                    float(mag_match.group(1)),
                ])

    return data


def write_excel(
    data: dict[tuple[float, int], list[list[float]]],
    output_path: str,
) -> None:
    """Write the parsed simulation data to a multi-sheet Excel workbook.

    Each ``(sigma, col)`` pair is written to a sheet named
    ``sigma_{sigma}_col_{col}``.

    Args:
        data: Dict as returned by :func:`parse_log`; maps ``(sigma, col)``
              to a list of data rows.
        output_path: Destination ``.xlsx`` file path.
    """
    columns = ["Temperature", "Mean Energy", "Mean Susceptibility", "Specific Heat", "Mean Magnetization"]
    with pd.ExcelWriter(output_path) as writer:
        for (sigma, col), rows in data.items():
            df = pd.DataFrame(rows, columns=columns)
            sheet_name = f"sigma_{sigma}_col_{col}"
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    print(f"Data successfully saved to '{output_path}'.")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed :class:`argparse.Namespace` with attributes ``input`` and
        ``output``.
    """
    parser = argparse.ArgumentParser(
        description="Parse an RFIM simulation log and export results to Excel.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        default=DEFAULT_INPUT,
        help="Path to the raw simulation log text file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT,
        help="Destination .xlsx output file path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    parsed_data = parse_log(args.input)
    write_excel(parsed_data, args.output)
