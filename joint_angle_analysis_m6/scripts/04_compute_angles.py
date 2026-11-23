"""Milestone 4: compute 2D (image-plane) and 3D (world) joint angles from landmarks_wide.csv.

Every angle is computed for every frame; a separate <angle>_valid column says whether to trust it:
all landmarks detected, visibility >= threshold, inside the image, and frame outside the
not-measurable range. Nothing is deleted (Milestone 5 decides how to treat the invalid frames).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.joint_angles import angle_at_vertex, angle_to_axis, signed_lean_2d, UP_2D, UP_3D

cfg = yaml.safe_load(open(ROOT / "config.yaml"))
thr = cfg["landmarks"]["visibility_threshold"]
nm_lo, nm_hi = cfg["landmarks"]["not_measurable_frames"]
meta = json.load(open(ROOT / "outputs/reports/video_metadata.json"))
W, H = meta["width"], meta["height"]

df = pd.read_csv(ROOT / "outputs/csv/landmarks_wide.csv")
n = len(df)


def xy(lm):  return df[[f"{lm}_x_px", f"{lm}_y_px"]].to_numpy()
def xyz(lm): return df[[f"{lm}_world_x_m", f"{lm}_world_y_m", f"{lm}_world_z_m"]].to_numpy()


def ok(lm):
    """Landmark usable in this frame: detected, visible enough, inside the image."""
    x, y, v = df[f"{lm}_x_px"], df[f"{lm}_y_px"], df[f"{lm}_visibility"]
    return (v >= thr) & (x >= 0) & (x < W) & (y >= 0) & (y < H)


in_nm = (df.frame >= nm_lo) & (df.frame <= nm_hi)
out = pd.DataFrame({"frame": df.frame, "time_s": df.time_s})
seg = pd.Series("unassigned", index=df.index)
for name, (a, b) in cfg["segments"].items():
    seg[(df.frame >= a) & (df.frame <= (b if b is not None else df.frame.max()))] = name
out["segment"] = seg
out["not_measurable_range"] = in_nm

for name, (a, b, c) in cfg["angles"].items():
    out[f"{name}_2d"] = angle_at_vertex(xy(a), xy(b), xy(c))
    out[f"{name}_3d"] = angle_at_vertex(xyz(a), xyz(b), xyz(c))
    out[f"{name}_valid"] = ok(a) & ok(b) & ok(c) & ~in_nm

# Trunk inclination from vertical: mid-hip -> mid-shoulder (uses only shoulders and hips)
mh2, ms2 = (xy("LEFT_HIP") + xy("RIGHT_HIP")) / 2, (xy("LEFT_SHOULDER") + xy("RIGHT_SHOULDER")) / 2
mh3, ms3 = (xyz("LEFT_HIP") + xyz("RIGHT_HIP")) / 2, (xyz("LEFT_SHOULDER") + xyz("RIGHT_SHOULDER")) / 2
out["trunk_incl_2d"] = angle_to_axis(mh2, ms2, UP_2D)
out["trunk_incl_3d"] = angle_to_axis(mh3, ms3, UP_3D)
out["trunk_lean_signed_2d"] = signed_lean_2d(mh2, ms2)
out["trunk_valid"] = ok("LEFT_HIP") & ok("RIGHT_HIP") & ok("LEFT_SHOULDER") & ok("RIGHT_SHOULDER") & ~in_nm

out.round(3).to_csv(ROOT / "outputs/csv/angles_raw.csv", index=False)

# Summary of valid frames per segment
names = list(cfg["angles"]) + ["trunk"]
rows = []
for s in ["side_view", "turn", "rear_view"]:
    m = out.segment == s
    for nme in names:
        col2 = f"{nme}_incl_2d" if nme == "trunk" else f"{nme}_2d"
        col3 = f"{nme}_incl_3d" if nme == "trunk" else f"{nme}_3d"
        v = m & out[f"{nme}_valid"]
        if v.sum() == 0:
            rows.append({"segment": s, "angle": nme, "valid_frames": f"0/{m.sum()}"})
            continue
        rows.append({"segment": s, "angle": nme, "valid_frames": f"{v.sum()}/{m.sum()}",
                     "min_2d": out.loc[v, col2].min(), "mean_2d": out.loc[v, col2].mean(), "max_2d": out.loc[v, col2].max(),
                     "mean_|3d-2d|": (out.loc[v, col3] - out.loc[v, col2]).abs().mean()})
summ = pd.DataFrame(rows).round(1)
summ.to_csv(ROOT / "outputs/csv/angle_summary.csv", index=False)
pd.set_option("display.width", 200)
print(summ.to_string(index=False))
print(f"\nNot-measurable range: frames {nm_lo}-{nm_hi}  ({in_nm.sum()} frames, {in_nm.mean()*100:.0f}% of video)")
print("Wrote outputs/csv/angles_raw.csv and angle_summary.csv")
