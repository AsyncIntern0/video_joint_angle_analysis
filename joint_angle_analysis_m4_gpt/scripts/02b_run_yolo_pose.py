"""Milestone 2 (comparison): run YOLO11-Pose on the full video, save keypoints to npz + key-frame overlays.
Needs torch + ultralytics (see README: installed separately because of size)."""
import sys
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "data/raw/VID-20261123-WA0002.mp4"
KEY = [15, 60, 135, 180, 195, 210, 255, 300]
KEY_LABEL = {15: "side", 60: "side", 135: "side", 180: "occluded lift", 195: "occluded lift",
             210: "turn", 255: "rear", 300: "rear"}
COCO = ["nose","l_eye","r_eye","l_ear","r_ear","l_sho","r_sho","l_elb","r_elb","l_wri","r_wri",
        "l_hip","r_hip","l_kne","r_kne","l_ank","r_ank"]
SKEL = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]

model = YOLO(str(ROOT / "models/yolo11n-pose.pt"))
cap = cv2.VideoCapture(str(VIDEO))
kp_all, n_persons, keep, i = [], [], {}, 0
while True:
    ok, f = cap.read()
    if not ok: break
    r = model.predict(f, imgsz=640, conf=0.25, verbose=False, device="cpu")[0]
    n = 0 if r.keypoints is None else len(r.keypoints)
    n_persons.append(n)
    if n:
        # choose the largest detected person (the worker is the main subject)
        boxes = r.boxes.xywh.cpu().numpy()
        k = int(np.argmax(boxes[:, 2] * boxes[:, 3]))
        xy = r.keypoints.xy.cpu().numpy()[k]
        cf = r.keypoints.conf.cpu().numpy()[k]
        kp_all.append(np.column_stack([xy, cf]))
    else:
        kp_all.append(np.full((17, 3), np.nan))
    if i in KEY:
        keep[i] = (f, kp_all[-1])
    i += 1
cap.release()
kp = np.array(kp_all)
np.savez(ROOT / "outputs/csv/yolo_pose_keypoints.npz", kp=kp, n_persons=np.array(n_persons))

tiles = []
for k in KEY:
    f, p = keep[k]
    img = f.copy()
    if not np.isnan(p[0, 0]):
        for a, b in SKEL:
            col = (0, 255, 0) if min(p[a, 2], p[b, 2]) >= 0.5 else (0, 165, 255)
            cv2.line(img, tuple(p[a, :2].astype(int)), tuple(p[b, :2].astype(int)), col, 2)
        for q in p:
            cv2.circle(img, (int(q[0]), int(q[1])), 3, (0, 255, 0) if q[2] >= 0.5 else (0, 0, 255), -1)
    else:
        cv2.putText(img, "NO DETECTION", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(img, f"YOLO #{k} {KEY_LABEL[k]}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(ROOT / f"outputs/pose_overlays/yolo_frame_{k:05d}.jpg"), img)
    tiles.append(cv2.resize(img, (427, 240)))
cv2.imwrite(str(ROOT / "outputs/pose_overlays/yolo_keyframes_montage.jpg"),
            np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))

det = ~np.isnan(kp[:, 0, 0])
print(f"YOLO detection rate: {det.mean()*100:.1f}% of {len(kp)} frames; frames with >1 person: {(np.array(n_persons)>1).sum()}")
def seg(name, a, b):
    s = slice(a, b); d = kp[s]
    legs, arms = [11,12,13,14,15,16], [5,6,7,8,9,10]
    print(f"[{name}] det {det[s].mean()*100:.0f}% | conf>=0.5 arms {np.nanmean(d[:,arms,2]>=0.5)*100:.0f}% legs {np.nanmean(d[:,legs,2]>=0.5)*100:.0f}%")
seg("side", 0, 180); seg("occluded/turn", 180, 225); seg("rear", 225, len(kp))
