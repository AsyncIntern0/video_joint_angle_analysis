#!/usr/bin/env python3
"""
Milestone 4: calculate 2D and 3D joint-region angles from landmark CSVs.

Usage:
    python scripts/04_calculate_joint_angles.py

Optional paths:
    python scripts/04_calculate_joint_angles.py \
        --input outputs/csv/landmarks_wide.csv \
        --csv-dir outputs/csv \
        --plot-dir outputs/plots/joint_angles
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.joint_angle_calculation import (
    calculate_joint_angles,
    create_joint_angle_summary,
    save_joint_angle_plots,
)


def main():
    parser = argparse.ArgumentParser(
        description="Calculate 2D and 3D joint angles from MediaPipe landmarks."
    )
    parser.add_argument(
        "--input",
        default=str(ROOT / "outputs/csv/landmarks_wide.csv"),
        help="Input landmarks_wide.csv path",
    )
    parser.add_argument(
        "--csv-dir",
        default=str(ROOT / "outputs/csv"),
        help="Directory for joint-angle CSV outputs",
    )
    parser.add_argument(
        "--plot-dir",
        default=str(ROOT / "outputs/plots/joint_angles"),
        help="Directory for joint-angle plots",
    )
    args = parser.parse_args()

    input_csv = Path(args.input)
    csv_dir = Path(args.csv_dir)
    plot_dir = Path(args.plot_dir)

    if not input_csv.is_file():
        parser.error(
            f"Input file not found: {input_csv}\n"
            "Run scripts/03_extract_landmarks.py first, or pass --input."
        )

    csv_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    landmark_data = pd.read_csv(input_csv)
    angle_data = calculate_joint_angles(landmark_data)
    summary_data = create_joint_angle_summary(angle_data)

    angles_path = csv_dir / "joint_angles.csv"
    summary_path = csv_dir / "joint_angle_summary.csv"

    angle_data.to_csv(angles_path, index=False)
    summary_data.to_csv(summary_path, index=False)
    save_joint_angle_plots(angle_data, plot_dir)

    print(f"Input: {input_csv}")
    print(f"Frames processed: {len(landmark_data)}")
    print(f"Joint angles: {angles_path}")
    print(f"Summary: {summary_path}")
    print(f"Plots: {plot_dir}")


if __name__ == "__main__":
    main()
