"""Milestone 1: metadata, frame extraction, contact sheet, blur report."""
import json
import sys
from pathlib import Path

import cv2
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.video_utils import get_metadata, extract_frames, make_contact_sheet, blur_score

cfg = yaml.safe_load(open(ROOT / "config.yaml"))["video"]
video = ROOT / cfg["path"]

meta = get_metadata(video)
print(json.dumps(meta, indent=2))
(ROOT / "outputs/reports").mkdir(parents=True, exist_ok=True)
json.dump(meta, open(ROOT / "outputs/reports/video_metadata.json", "w"), indent=2)

frames = extract_frames(video, ROOT / "data/frames", cfg["frame_step"])
print(f"Extracted {len(frames)} frames")

shape = make_contact_sheet(frames, ROOT / "outputs/contact_sheets/contact_sheet.jpg",
                           cfg["contact_sheet_every"], cfg["contact_sheet_cols"])
print("Contact sheet shape:", shape)

rows = [{"frame": i, "time_s": round(t, 3), "blur_score": round(blur_score(cv2.imread(str(p))), 1)}
        for i, t, p in frames]
df = pd.DataFrame(rows)
df.to_csv(ROOT / "outputs/csv/frame_quality.csv", index=False)
print(df["blur_score"].describe().round(1))
print("Blurriest 8 frames:\n", df.nsmallest(8, "blur_score").to_string(index=False))
