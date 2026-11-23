"""Milestone 2 (fair comparison): MediaPipe heavy (Tasks API) vs YOLO11 n/m/x-pose on the same video.

Usage (from project root):
    python scripts/02c_compare_models.py                       # everything, GPU if available
    python scripts/02c_compare_models.py --yolo n x            # subset of YOLO sizes
    python scripts/02c_compare_models.py --no-mediapipe        # YOLO only
    python scripts/02c_compare_models.py --device cpu

Requires: ultralytics, torch (CUDA build for GPU), mediapipe (current release), opencv-python, numpy, pandas.
Outputs (outputs/comparison/):
    summary_by_segment.csv   detection rate, mean confidence, jitter per model and segment
    keypoints_<model>.npz    12 common joints per frame (x, y, conf)
    montage_<model>.jpg      key-frame skeleton overlays
    compare_keyframes.jpg    all models stacked for the key frames
"""
import argparse
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/comparison"
OUT.mkdir(parents=True, exist_ok=True)

# 12 common joints, in COCO order. MediaPipe BlazePose indices for the same joints:
JOINTS = ["l_sho", "r_sho", "l_elb", "r_elb", "l_wri", "r_wri",
          "l_hip", "r_hip", "l_kne", "r_kne", "l_ank", "r_ank"]
COCO_IDX = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
MP_IDX = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
BONES = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7), (6, 7),
         (6, 8), (8, 10), (7, 9), (9, 11)]
ARMS, LEGS = [0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]

KEY = [15, 60, 135, 180, 195, 210, 255, 300]
SEGMENTS = {"side (0-179)": (0, 180), "occluded/turn (180-224)": (180, 225), "rear (225-end)": (225, None)}

MP_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, fps


def run_yolo(frames, weights, device):
    from ultralytics import YOLO
    model = YOLO(weights)
    kp = np.full((len(frames), 12, 3), np.nan)
    n_people = np.zeros(len(frames), int)
    for i, f in enumerate(frames):
        r = model.predict(f, imgsz=640, conf=0.25, verbose=False, device=device)[0]
        n = 0 if r.keypoints is None else len(r.keypoints)
        n_people[i] = n
        if n:
            boxes = r.boxes.xywh.cpu().numpy()
            k = int(np.argmax(boxes[:, 2] * boxes[:, 3]))  # largest person
            xy = r.keypoints.xy.cpu().numpy()[k][COCO_IDX]
            cf = r.keypoints.conf.cpu().numpy()[k][COCO_IDX]
            kp[i] = np.column_stack([xy, cf])
    return kp, n_people


def run_mediapipe_heavy(frames, fps):
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    model_path = ROOT / "models/pose_landmarker_heavy.task"
    if not model_path.exists():
        model_path.parent.mkdir(exist_ok=True)
        print("Downloading", MP_URL)
        urllib.request.urlretrieve(MP_URL, model_path)
    opts = vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    kp = np.full((len(frames), 12, 3), np.nan)
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        for i, f in enumerate(frames):
            h, w = f.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            res = lm.detect_for_video(img, int(i * 1000 / fps))
            if res.pose_landmarks:
                L = res.pose_landmarks[0]
                kp[i] = [[L[j].x * w, L[j].y * h, L[j].visibility] for j in MP_IDX]
    return kp, (~np.isnan(kp[:, 0, 0])).astype(int)


def jitter(kp):
    """Frame-to-frame joint displacement, normalised by torso length. Returns (median, p95)."""
    mid_sho = kp[:, 0:2, :2].mean(1)
    mid_hip = kp[:, 6:8, :2].mean(1)
    torso = np.linalg.norm(mid_sho - mid_hip, axis=1)
    d = np.linalg.norm(np.diff(kp[:, :, :2], axis=0), axis=2) / torso[1:, None]
    d = d[np.isfinite(d)]
    return (np.median(d), np.percentile(d, 95)) if d.size else (np.nan, np.nan)


def summarize(name, kp, n_people):
    rows = []
    for seg, (a, b) in SEGMENTS.items():
        s = kp[a:b]
        det = ~np.isnan(s[:, 0, 0])
        conf = s[:, :, 2]
        jm, j95 = jitter(s)
        rows.append({
            "model": name, "segment": seg, "frames": len(s),
            "detected_%": round(det.mean() * 100, 1),
            "arm_conf>=0.5_%": round(np.nanmean(conf[:, ARMS] >= 0.5) * 100, 1) if det.any() else np.nan,
            "leg_conf>=0.5_%": round(np.nanmean(conf[:, LEGS] >= 0.5) * 100, 1) if det.any() else np.nan,
            "jitter_median": round(jm, 4), "jitter_p95": round(j95, 4),
            "multi_person_frames": int((n_people[a:b] > 1).sum()),
        })
    return rows


def draw(frame, p, label):
    img = frame.copy()
    if np.isnan(p[0, 0]):
        cv2.putText(img, "NO DETECTION", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        for a, b in BONES:
            ok = min(p[a, 2], p[b, 2]) >= 0.5
            cv2.line(img, tuple(p[a, :2].astype(int)), tuple(p[b, :2].astype(int)),
                     (0, 255, 0) if ok else (0, 165, 255), 2)
        for q in p:
            cv2.circle(img, (int(q[0]), int(q[1])), 3, (0, 255, 0) if q[2] >= 0.5 else (0, 0, 255), -1)
    cv2.putText(img, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(ROOT / "data/raw/VID-20261123-WA0002.mp4"))
    ap.add_argument("--yolo", nargs="*", default=["n", "m", "x"], help="YOLO11 sizes")
    ap.add_argument("--no-mediapipe", action="store_true")
    ap.add_argument("--device", default=None, help="'0' for first GPU, 'cpu'; default auto")
    a = ap.parse_args()

    device = a.device
    if device is None:
        import torch
        device = "0" if torch.cuda.is_available() else "cpu"
    print("YOLO device:", device)

    frames, fps = read_frames(a.video)
    print(f"{len(frames)} frames @ {fps:.2f} fps")

    results = {}
    if not a.no_mediapipe:
        print("Running MediaPipe heavy ...")
        results["mediapipe_heavy"] = run_mediapipe_heavy(frames, fps)
    for size in a.yolo:
        name = f"yolo11{size}-pose"
        print("Running", name, "...")
        results[name] = run_yolo(frames, f"{name}.pt", device)

    rows = []
    for name, (kp, npl) in results.items():
        np.savez(OUT / f"keypoints_{name}.npz", kp=kp, n_people=npl, joints=JOINTS)
        rows += summarize(name, kp, npl)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary_by_segment.csv", index=False)
    print("\n" + df.to_string(index=False))

    strips = []
    for name, (kp, _) in results.items():
        tiles = [cv2.resize(draw(frames[k], kp[k], f"{name} #{k}"), (427, 240)) for k in KEY if k < len(frames)]
        strip = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])])
        cv2.imwrite(str(OUT / f"montage_{name}.jpg"), strip)
        strips.append(strip)
    cv2.imwrite(str(OUT / "compare_keyframes.jpg"), np.vstack(strips))
    print("\nDone. Send me outputs/comparison/summary_by_segment.csv and compare_keyframes.jpg")


if __name__ == "__main__":
    main()
