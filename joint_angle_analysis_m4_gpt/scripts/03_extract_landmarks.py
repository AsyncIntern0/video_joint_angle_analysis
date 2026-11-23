"""Milestone 3: extract all 33 MediaPipe landmarks (+confidence, world coords) to CSV.

Usage:  python scripts/03_extract_landmarks.py                 # MediaPipe heavy (Tasks API)
        python scripts/03_extract_landmarks.py --backend legacy --out-dir /tmp/test   # testing only
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.landmark_extraction import extract, to_long_dataframe, to_wide_dataframe, LANDMARK_NAMES

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="tasks", choices=["tasks", "legacy"])
ap.add_argument("--out-dir", default=str(ROOT / "outputs/csv"))
a = ap.parse_args()

cfg = yaml.safe_load(open(ROOT / "config.yaml"))
lcfg = cfg.get("landmarks", {})
video = ROOT / cfg["video"]["path"]
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

records, fps, size = extract(video, a.backend, ROOT / lcfg.get("model_path", "models/pose_landmarker_heavy.task"))
long = to_long_dataframe(records, fps, size, lcfg.get("visibility_threshold", 0.5),
                         tuple(lcfg.get("not_measurable_frames", [175, 205])))
wide = to_wide_dataframe(long)
long.to_csv(out / "landmarks_raw.csv", index=False)
wide.to_csv(out / "landmarks_wide.csv", index=False)

det = long.groupby("frame")["detected"].first()
print(f"backend={a.backend}  frames={len(det)}  detected={det.mean()*100:.1f}%  "
      f"(missing frames: {list(det[~det].index)})")
d = long[long.detected]
summ = d.groupby("landmark").agg(mean_vis=("visibility", "mean"),
                                 low_vis_pct=("low_visibility", lambda s: s.mean() * 100),
                                 out_of_frame_pct=("out_of_frame", lambda s: s.mean() * 100)).round(2)
summ = summ.reindex(LANDMARK_NAMES)
summ.to_csv(out / "landmark_quality_summary.csv")
print(summ.loc[["LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW", "LEFT_WRIST",
                "RIGHT_WRIST", "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE",
                "LEFT_ANKLE", "RIGHT_ANKLE"]].to_string())
print("Wrote", out)
