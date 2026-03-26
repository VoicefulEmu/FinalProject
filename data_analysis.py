"""Tensile test CSV analysis.

Expected inputs:
- A load column in newtons.
- Either a strain column (engineering strain, unitless) or an extension column
	with the original gauge length.

Example:
		python data_analysis.py raw_test.csv --area 1.27e-5 --gauge-length 0.05 \
				--load-column Load --extension-column Extension --time-column Time
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class AnalysisResult:
    elastic_modulus: float
    intercept: float
    r_squared: float
    stress: pd.Series
    strain: pd.Series
    fit_mask: pd.Series


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert raw tensile-test CSV data into a stress-strain curve and estimate elastic modulus."
    )
    parser.add_argument("csv_path", type=Path, help="Path to the raw CSV file.")
    parser.add_argument(
        "--area",
        type=float,
        required=True,
        help="Original cross-sectional area of the specimen in square meters.",
    )
    parser.add_argument(
        "--gauge-length",
        type=float,
        help="Original gauge length in meters. Required if a strain column is not supplied.",
    )
    parser.add_argument(
        "--load-column",
        default="load",
        help="Column containing applied load in newtons.",
    )
    parser.add_argument(
        "--strain-column",
        default=None,
        help="Column containing engineering strain. If omitted, strain is computed from extension / gauge length.",
    )
    parser.add_argument(
        "--extension-column",
        default=None,
        help="Column containing extension in meters. Used when strain-column is not provided.",
    )
    parser.add_argument(
        "--time-column",
        default=None,
        help="Optional time column. Used only for validation/reporting if present.",
    )
    parser.add_argument(
        "--fit-max-strain",
        type=float,
        default=0.002,
        help="Upper strain bound for the elastic-region fit. Default is 0.002 (0.2%% strain).",
    )
    parser.add_argument(
        "--fit-min-points",
        type=int,
        default=10,
        help="Minimum number of points required in the elastic-region fit.",
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=Path("stress_strain_curve.png"),
        help="Output path for the stress-strain plot.",
    )
    parser.add_argument(
        "--output-data",
        type=Path,
        default=Path("processed_stress_strain.csv"),
        help="Output path for processed stress-strain data.",
    )
    return parser.parse_args()


def normalize_columns(columns: Iterable[str]) -> dict[str, str]:
    return {column.strip().lower().replace(" ", "_"): column for column in columns}


def resolve_column(dataframe: pd.DataFrame, requested_name: str | None) -> str | None:
    if requested_name is None:
        return None

    normalized = normalize_columns(dataframe.columns)
    key = requested_name.strip().lower().replace(" ", "_")
    if key not in normalized:
        available = ", ".join(str(column) for column in dataframe.columns)
        raise ValueError(
            f"Column '{requested_name}' was not found. Available columns: {available}"
        )
    return normalized[key]


def load_tensile_data(args: argparse.Namespace) -> pd.DataFrame:
    dataframe = pd.read_csv(args.csv_path)
    if dataframe.empty:
        raise ValueError("The input CSV file is empty.")

    load_column = resolve_column(dataframe, args.load_column)
    strain_column = resolve_column(dataframe, args.strain_column)
    extension_column = resolve_column(dataframe, args.extension_column)
    time_column = resolve_column(dataframe, args.time_column)

    if load_column is None:
        raise ValueError("A load column is required to compute stress.")

    if strain_column is None:
        if extension_column is None or args.gauge_length is None:
            raise ValueError(
                "Provide either --strain-column or both --extension-column and --gauge-length."
            )
        strain = dataframe[extension_column] / args.gauge_length
    else:
        strain = dataframe[strain_column]

    processed = pd.DataFrame()
    if time_column is not None:
        processed["time"] = pd.to_numeric(dataframe[time_column], errors="coerce")

    processed["load"] = pd.to_numeric(dataframe[load_column], errors="coerce")
    processed["strain"] = pd.to_numeric(strain, errors="coerce")
    processed["stress"] = processed["load"] / args.area

    processed = processed.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["strain", "stress"]
    )
    processed = processed.sort_values("strain").reset_index(drop=True)

    if processed.empty:
        raise ValueError(
            "No valid stress-strain points were produced from the input data."
        )

    return processed


def fit_elastic_region(
    strain: pd.Series,
    stress: pd.Series,
    fit_max_strain: float,
    fit_min_points: int,
) -> AnalysisResult:
    fit_mask = (strain >= 0) & (strain <= fit_max_strain)
    fit_strain = strain[fit_mask]
    fit_stress = stress[fit_mask]

    if fit_strain.size < fit_min_points:
        raise ValueError(
            f"Only {fit_strain.size} points were found in the elastic fit region. "
            f"Increase --fit-max-strain or lower --fit-min-points."
        )

    slope, intercept = np.polyfit(fit_strain.to_numpy(), fit_stress.to_numpy(), 1)
    predicted = slope * fit_strain + intercept
    residual_sum = np.sum((fit_stress - predicted) ** 2)
    total_sum = np.sum((fit_stress - fit_stress.mean()) ** 2)
    r_squared = 1.0 if total_sum == 0 else 1 - residual_sum / total_sum

    return AnalysisResult(
        elastic_modulus=float(slope),
        intercept=float(intercept),
        r_squared=float(r_squared),
        stress=stress,
        strain=strain,
        fit_mask=fit_mask,
    )


def save_outputs(
    processed: pd.DataFrame, result: AnalysisResult, args: argparse.Namespace
) -> None:
    processed.to_csv(args.output_data, index=False)

    fit_strain = result.strain[result.fit_mask]
    fit_line = result.elastic_modulus * fit_strain + result.intercept

    plt.figure(figsize=(9, 6))
    plt.plot(
        result.strain, result.stress / 1e6, label="Stress-strain curve", linewidth=2
    )
    plt.plot(
        fit_strain,
        fit_line / 1e6,
        label=f"Elastic fit (E = {result.elastic_modulus / 1e9:.3f} GPa)",
        linestyle="--",
        linewidth=2,
    )
    plt.xlabel("Engineering strain")
    plt.ylabel("Engineering stress (MPa)")
    plt.title("Tensile Test Stress-Strain Curve")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output_plot, dpi=300)
    plt.close()


def print_summary(processed: pd.DataFrame, result: AnalysisResult) -> None:
    ultimate_stress = processed["stress"].max()
    max_strain = processed["strain"].max()

    print("Analysis complete")
    print(f"Points analyzed: {len(processed)}")
    print(f"Elastic modulus: {result.elastic_modulus:.6e} Pa")
    print(f"Elastic modulus: {result.elastic_modulus / 1e9:.6f} GPa")
    print(f"Linear-fit intercept: {result.intercept:.6e} Pa")
    print(f"Linear-fit R^2: {result.r_squared:.6f}")
    print(f"Ultimate engineering stress: {ultimate_stress / 1e6:.6f} MPa")
    print(f"Maximum engineering strain: {max_strain:.6f}")


def main() -> None:
    args = parse_args()
    processed = load_tensile_data(args)
    result = fit_elastic_region(
        strain=processed["strain"],
        stress=processed["stress"],
        fit_max_strain=args.fit_max_strain,
        fit_min_points=args.fit_min_points,
    )
    save_outputs(processed, result, args)
    print_summary(processed, result)


if __name__ == "__main__":
    main()
