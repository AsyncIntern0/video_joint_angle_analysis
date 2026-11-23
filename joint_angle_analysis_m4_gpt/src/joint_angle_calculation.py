"""
Reusable joint-angle calculation functions.

This module contains the calculation implementation only.
It does not read input files or decide where outputs are saved.
"""

import numpy as np
import pandas as pd

VIDEO_WIDTH = 854
VIDEO_HEIGHT = 480
VISIBILITY_THRESHOLD = 0.5

TRIPLES = {
    "left_elbow": ("LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"),
    "right_elbow": ("RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST"),
    "left_shoulder_region": ("LEFT_HIP", "LEFT_SHOULDER", "LEFT_ELBOW"),
    "right_shoulder_region": ("RIGHT_HIP", "RIGHT_SHOULDER", "RIGHT_ELBOW"),
    "left_hip_region": ("LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"),
    "right_hip_region": ("RIGHT_SHOULDER", "RIGHT_HIP", "RIGHT_KNEE"),
    "left_knee": ("LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"),
    "right_knee": ("RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE"),
}


def point(row, landmark, mode):
    """Return one landmark in either 2D pixel or 3D MediaPipe-world coordinates."""
    if mode == "2d":
        return np.array(
            [row[f"{landmark}_x_px"], row[f"{landmark}_y_px"]],
            dtype=float,
        )
    if mode == "3d":
        return np.array(
            [
                row[f"{landmark}_world_x_m"],
                row[f"{landmark}_world_y_m"],
                row[f"{landmark}_world_z_m"],
            ],
            dtype=float,
        )
    raise ValueError(f"Unsupported coordinate mode: {mode}")


def quality(row, landmark, mode):
    """Check visibility and coordinate validity for one landmark."""
    visibility = row.get(f"{landmark}_visibility", np.nan)
    if pd.isna(visibility) or float(visibility) < VISIBILITY_THRESHOLD:
        return False, "visibility_below_0.5"

    coordinates = point(row, landmark, mode)
    if not np.isfinite(coordinates).all():
        return False, "non_finite_coordinate"

    if mode == "2d":
        x, y = coordinates
        if not (0 <= x < VIDEO_WIDTH and 0 <= y < VIDEO_HEIGHT):
            return False, "outside_854x480_frame"

    return True, "ok"


def three_point_angle(p1, vertex, p3):
    """Calculate the included angle at vertex, in degrees."""
    a = p1 - vertex
    b = p3 - vertex
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return np.nan

    cosine = np.clip(np.dot(a, b) / (norm_a * norm_b), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def angle_to_vertical(top, bottom, vertical_axis):
    """Calculate the angle between the bottom-to-top vector and a vertical axis."""
    torso = top - bottom
    length = np.linalg.norm(torso)

    if length <= 1e-12:
        return np.nan

    axis = np.asarray(vertical_axis, dtype=float)
    axis /= np.linalg.norm(axis)
    cosine = np.clip(np.dot(torso, axis) / length, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def _calculate_three_point_series(data, landmarks, mode):
    values = []
    valid_flags = []
    reasons = []

    for _, row in data.iterrows():
        checks = [quality(row, landmark, mode) for landmark in landmarks]

        if not all(ok for ok, _ in checks):
            bad = [
                f"{landmark}:{reason}"
                for landmark, (ok, reason) in zip(landmarks, checks)
                if not ok
            ]
            values.append(np.nan)
            valid_flags.append(False)
            reasons.append(";".join(bad))
            continue

        p1, vertex, p3 = [
            point(row, landmark, mode) for landmark in landmarks
        ]
        angle = three_point_angle(p1, vertex, p3)
        values.append(angle)
        valid_flags.append(np.isfinite(angle))
        reasons.append("ok" if np.isfinite(angle) else "zero_length_vector")

    return values, valid_flags, reasons


def _calculate_trunk_series(data, mode):
    values = []
    valid_flags = []
    reasons = []
    required = (
        "LEFT_SHOULDER",
        "RIGHT_SHOULDER",
        "LEFT_HIP",
        "RIGHT_HIP",
    )

    for _, row in data.iterrows():
        checks = [quality(row, landmark, mode) for landmark in required]

        if not all(ok for ok, _ in checks):
            bad = [
                f"{landmark}:{reason}"
                for landmark, (ok, reason) in zip(required, checks)
                if not ok
            ]
            values.append(np.nan)
            valid_flags.append(False)
            reasons.append(";".join(bad))
            continue

        left_shoulder, right_shoulder, left_hip, right_hip = [
            point(row, landmark, mode) for landmark in required
        ]
        shoulder_midpoint = (left_shoulder + right_shoulder) / 2
        hip_midpoint = (left_hip + right_hip) / 2

        # Image y and this dataset's observed MediaPipe world y increase downward.
        vertical_axis = [0, -1] if mode == "2d" else [0, -1, 0]
        angle = angle_to_vertical(
            shoulder_midpoint,
            hip_midpoint,
            vertical_axis,
        )
        values.append(angle)
        valid_flags.append(np.isfinite(angle))
        reasons.append("ok" if np.isfinite(angle) else "zero_length_torso")

    return values, valid_flags, reasons


def calculate_joint_angles(data):
    """
    Calculate 2D and 3D included angles and trunk inclination.

    Returns a new DataFrame. The input DataFrame is not modified.
    """
    required_columns = [
        "frame",
        "time_s",
        "detected",
        "not_measurable_range",
    ]
    missing = [column for column in required_columns if column not in data.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    output = data[required_columns].copy()

    for name, landmarks in TRIPLES.items():
        for mode in ("2d", "3d"):
            values, valid_flags, reasons = _calculate_three_point_series(
                data,
                landmarks,
                mode,
            )
            output[f"{name}_{mode}_deg"] = values
            output[f"{name}_{mode}_valid"] = valid_flags
            output[f"{name}_{mode}_reason"] = reasons

    # Trunk: midpoint of shoulders relative to midpoint of hips.
    for mode in ("2d", "3d"):
        values, valid_flags, reasons = _calculate_trunk_series(data, mode)
        output[f"trunk_inclination_{mode}_deg"] = values
        output[f"trunk_inclination_{mode}_valid"] = valid_flags
        output[f"trunk_inclination_{mode}_reason"] = reasons

    # Preserve the existing frame-level exclusion flag without silently applying it.
    output["frame_exclusion_note"] = np.where(
        output["not_measurable_range"].fillna(False).astype(bool),
        "inside_existing_not_measurable_range_review_separately",
        "outside_existing_not_measurable_range",
    )

    return output


def create_joint_angle_summary(angle_data):
    """Create min/median/max and valid-frame statistics for each angle column."""
    angle_columns = [
        column for column in angle_data.columns if column.endswith("_deg")
    ]
    summary_rows = []

    for column in angle_columns:
        values = angle_data[column].dropna()
        summary_rows.append(
            {
                "angle": column,
                "valid_frames": int(values.size),
                "total_frames": len(angle_data),
                "valid_percent": (
                    round(100 * values.size / len(angle_data), 1)
                    if len(angle_data)
                    else 0.0
                ),
                "min_deg": round(values.min(), 2) if values.size else np.nan,
                "median_deg": round(values.median(), 2) if values.size else np.nan,
                "max_deg": round(values.max(), 2) if values.size else np.nan,
            }
        )

    return pd.DataFrame(summary_rows)


def save_joint_angle_plots(angle_data, output_dir):
    """Save the 2D-versus-3D trajectory plots."""
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)

    plot_groups = [
        ("left_elbow", "Left elbow included angle"),
        ("right_elbow", "Right elbow included angle"),
        ("left_shoulder_region", "Left shoulder-region included angle"),
        ("right_shoulder_region", "Right shoulder-region included angle"),
        ("left_hip_region", "Left hip-region included angle"),
        ("right_hip_region", "Right hip-region included angle"),
        ("left_knee", "Left knee included angle"),
        ("right_knee", "Right knee included angle"),
        (
            "trunk_inclination",
            "Trunk inclination relative to coordinate vertical",
        ),
    ]

    for key, title in plot_groups:
        fig, axis = plt.subplots(figsize=(11, 4.5))
        axis.plot(
            angle_data["time_s"],
            angle_data[f"{key}_2d_deg"],
            label="2D image coordinates",
        )
        axis.plot(
            angle_data["time_s"],
            angle_data[f"{key}_3d_deg"],
            label="3D MediaPipe world",
        )
        axis.axvspan(
            175 / 30,
            205 / 30,
            alpha=0.12,
            label="Existing not-measurable range (flag only)",
        )
        axis.set(
            title=title,
            xlabel="Time (s)",
            ylabel="Angle (degrees)",
        )
        axis.grid(True, alpha=0.3)
        axis.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"{key}_2d_vs_3d.png", dpi=160)
        plt.close(fig)
