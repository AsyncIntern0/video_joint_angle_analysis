"""Milestone 2: run MediaPipe on key frames + full video, save overlays and a quality summary."""
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pose_estimation import MediaPipePose, MP_NAMES

VIDEO = ROOT / "data/raw/VID-20261123-WA0002.mp4"
KEY = [15, 60, 135, 180, 195, 210, 255, 300]
KEY_LABEL = {15: "side", 60: "side", 135: "side", 180: "occluded lift", 195: "occluded lift",
             210: "turn", 255: "rear", 300: "rear"}
LEGS = ["LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE"]
ARMS = ["LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW", "LEFT_WRIST", "RIGHT_WRIST"]

# Pass A: full video, video-mode (tracking). Keep per-frame results for overlays + stats.
mp_vid = MediaPipePose(complexity=1, static=False)
cap = cv2.VideoCapture(str(VIDEO))
rows, results, frames_keep = [], {}, {}
i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    r = mp_vid.process(f)
    if i in KEY:
        results[i], frames_keep[i] = r, f
    row = {"frame": i, "detected": r is not None}
    if r is not None:
        for n in ARMS + LEGS:
            row[n] = r["vis"][MP_NAMES.index(n)]
    rows.append(row)
    i += 1
cap.release()
df = pd.DataFrame(rows)
df.to_csv(ROOT / "outputs/csv/mediapipe_visibility_summary.csv", index=False)

# Overlays for key frames + montage
tiles = []
for k in KEY:
    img = mp_vid.draw(frames_keep[k], results[k])
    cv2.putText(img, f"#{k} {KEY_LABEL[k]}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(ROOT / f"outputs/pose_overlays/mp_frame_{k:05d}.jpg"), img)
    tiles.append(cv2.resize(img, (427, 240)))
montage = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
cv2.imwrite(str(ROOT / "outputs/pose_overlays/mp_keyframes_montage.jpg"), montage)

# Quality summary per segment
def seg(name, a, b):
    d = df[(df.frame >= a) & (df.frame < b)]
    print(f"\n[{name}] frames {a}-{b-1}  detected: {d.detected.mean()*100:.0f}%")
    for grp, names in (("arms", ARMS), ("legs", LEGS)):
        print(f"  mean visibility {grp}: " + ", ".join(f"{n.split('_')[0][0]}{n.split('_')[1][:3]}={d[n].mean():.2f}" for n in names))
        print(f"  frac vis>=0.5   {grp}: {np.mean([(d[n]>=0.5).mean() for n in names])*100:.0f}%")
seg("side view", 0, 180); seg("occluded lift/turn", 180, 225); seg("rear view", 225, len(df))
print("\nOverall detection rate:", f"{df.detected.mean()*100:.1f}%", "of", len(df), "frames")
