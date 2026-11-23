"""Milestone 2 (fairness check): compare YOLO11 pose sizes n/m/l/x on a frame subset.
Reports confidence plus agreement with the largest model (x) as a rough reference (no ground truth yet)."""
import sys, time
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "data/raw/VID-20261123-WA0002.mp4"
SIZES = ["n", "m", "l", "x"]
FRAMES = sorted(set([15, 60, 135] + list(range(170, 226, 5)) + [255, 300]))
KEY = [15, 60, 135, 180, 195, 210, 255, 300]

cap = cv2.VideoCapture(str(VIDEO)); imgs = {}
for i in range(342):
    ok, f = cap.read()
    if not ok: break
    if i in FRAMES: imgs[i] = f
cap.release()

def pick(r, f):
    if r.keypoints is None or len(r.keypoints) == 0: return np.full((17, 3), np.nan), 0
    b = r.boxes.xywh.cpu().numpy(); k = int(np.argmax(b[:, 2] * b[:, 3]))
    return np.column_stack([r.keypoints.xy.cpu().numpy()[k], r.keypoints.conf.cpu().numpy()[k]]), len(r.keypoints)

out = {}
for s in SIZES:
    m = YOLO(str(ROOT / f"models/yolo11{s}-pose.pt")); t0 = time.time(); out[s] = {}
    for i in FRAMES:
        r = m.predict(imgs[i], imgs=None, imgsz=640, conf=0.25, verbose=False, device="cpu")[0] if False else m.predict(imgs[i], imgsz=640, conf=0.25, verbose=False, device="cpu")[0]
        out[s][i] = pick(r, imgs[i])
    print(f"yolo11{s}: {(time.time()-t0)/len(FRAMES):.2f} s/frame on CPU", flush=True)

np.save(ROOT / "outputs/csv/yolo_size_compare.npy", {s: {i: v[0] for i, v in out[s].items()} for s in SIZES}, allow_pickle=True)
print("\nframe | mean conf of 12 body joints (n m l x) | mean px distance to x-model (n m l)")
BODY = list(range(5, 17))
for i in FRAMES:
    ref = out["x"][i][0]
    confs = [np.nanmean(out[s][i][0][BODY, 2]) for s in SIZES]
    dists = [np.nanmean(np.linalg.norm(out[s][i][0][BODY, :2] - ref[BODY, :2], axis=1)) for s in SIZES[:-1]]
    print(f"{i:4d} | " + " ".join(f"{c:.2f}" for c in confs) + " | " + " ".join(f"{d:6.1f}" for d in dists))

LAB = {15:"side",60:"side",135:"side",180:"occl",195:"occl",210:"turn",255:"rear",300:"rear"}
SK = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
rows = []
for s in ["n", "x"]:
    tiles = []
    for i in KEY:
        img = imgs[i].copy() if i in imgs else None
        if img is None: continue
        p = out[s][i][0]
        for a, b in SK:
            if not np.isnan(p[a, 0]) and not np.isnan(p[b, 0]):
                cv2.line(img, tuple(p[a,:2].astype(int)), tuple(p[b,:2].astype(int)), (0,255,0) if min(p[a,2],p[b,2])>=.5 else (0,165,255), 2)
        cv2.putText(img, f"11{s} #{i} {LAB[i]}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 2)
        tiles.append(cv2.resize(img, (427, 240)))
    rows.append(np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))
cv2.imwrite(str(ROOT / "outputs/pose_overlays/yolo_n_vs_x_montage.jpg"), np.vstack(rows))
