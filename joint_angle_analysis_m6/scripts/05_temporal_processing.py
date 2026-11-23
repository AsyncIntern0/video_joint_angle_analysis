"""Milestone 5: spike flagging, short-gap fill, per-run Butterworth filtering.

Reads  outputs/csv/angles_raw.csv   (never modified)
Writes outputs/csv/angles_filtered.csv, outputs/csv/filter_summary.csv,
       outputs/plots/filtered/<angle>_3d_raw_vs_filtered.png
Main angle = 3D (config angles.main_mode); 2D is processed the same way for comparison only.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.temporal import process_series, runs

cfg = yaml.safe_load(open(ROOT / "config.yaml"))
fcfg = {**cfg["filtering"], **{k: v for k, v in cfg["angles"].items() if not isinstance(v, list)}}
nm_lo, nm_hi = cfg["landmarks"]["not_measurable_frames"]

raw = pd.read_csv(ROOT / "outputs/csv/angles_raw.csv")
fs = 1.0 / np.median(np.diff(raw.time_s))
forbidden = ((raw.frame >= nm_lo) & (raw.frame <= nm_hi)).to_numpy()
segment = raw.segment.to_numpy()

names = [k for k, v in cfg["angles"].items() if isinstance(v, list)] + ["trunk_incl"]
out = raw[["frame", "time_s", "segment", "not_measurable_range"]].copy()
rows = []
for name in names:
    valid = raw["trunk_valid" if name == "trunk_incl" else f"{name}_valid"].to_numpy(bool)
    split = segment if name in fcfg["split_runs_at_segments"] else None
    for mode in ("3d", "2d"):
        col = f"{name}_{mode}"
        r = process_series(raw[col].to_numpy(float), valid, forbidden, fs, fcfg, split)
        status = np.full(len(raw), "valid", dtype=object)
        status[~np.isfinite(r["masked"])] = "invalid"
        status[forbidden] = "not_measurable"
        status[r["short"]] = "run_too_short"
        status[r["filled"]] = "interpolated"
        status[r["spike"]] = "spike_removed"   # a removed spike inside a short gap is also re-filled by interpolation
        out[f"{col}_raw"] = r["masked"]       # raw values on trusted frames only
        out[f"{col}_clean"] = r["clean"]
        out[f"{col}_filt"] = r["filt"]
        out[f"{col}_status"] = status
        out[f"{col}_spike"] = r["spike"]       # explicit flag, independent of the status priority
        out[f"{col}_jump_flag"] = r["jump"]
        ok = np.isfinite(r["filt"]) & np.isfinite(r["masked"])
        diff = (r["filt"] - r["masked"])[ok]
        rows.append(dict(
            angle=col, main=(mode == "3d"), trusted_frames=int(np.isfinite(r["masked"]).sum()),
            spikes_removed=int(r["spike"].sum()), frames_interpolated=int(r["filled"].sum()),
            runs_filtered=len([1 for s, e in runs(np.isfinite(r["filt"]))]),
            frames_in_too_short_runs=int(r["short"].sum()), frames_filtered=int(np.isfinite(r["filt"]).sum()),
            jump_flags=int(r["jump"].sum()),
            rms_filtered_minus_raw_deg=round(float(np.sqrt(np.mean(diff ** 2))), 2) if diff.size else np.nan,
            max_abs_filtered_minus_raw_deg=round(float(np.abs(diff).max()), 2) if diff.size else np.nan))

out.to_csv(ROOT / "outputs/csv/angles_filtered.csv", index=False)
summ = pd.DataFrame(rows)
summ.to_csv(ROOT / "outputs/csv/filter_summary.csv", index=False)
print(summ.to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pdir = ROOT / "outputs/plots/filtered"
pdir.mkdir(parents=True, exist_ok=True)
for name in names:
    col = f"{name}_3d"
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.axvspan(nm_lo / fs, (nm_hi + 1) / fs, color="grey", alpha=0.2, label="not measurable (NaN)")
    ax.plot(out.time_s, out[f"{col}_raw"], ".", ms=3, color="tab:blue", alpha=0.6, label="raw (trusted frames)")
    ax.plot(out.time_s, out[f"{col}_filt"], "-", lw=1.8, color="tab:red", label="filtered 6 Hz (per run)")
    sp = out[f"{col}_spike"]
    ax.plot(out.time_s[sp], raw[col][sp], "x", color="black", ms=7, label="spike removed")
    ip = (out[f"{col}_status"] == "interpolated") & ~sp
    ax.plot(out.time_s[ip], out[f"{col}_clean"][ip], "o", mfc="none", color="tab:green", ms=6, label="interpolated")
    ax.set(title=f"{name} (3D) raw vs filtered", xlabel="Time (s)", ylabel="Angle (deg)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=3)
    fig.tight_layout(); fig.savefig(pdir / f"{col}_raw_vs_filtered.png", dpi=140); plt.close(fig)
print("saved", ROOT / "outputs/csv/angles_filtered.csv")
