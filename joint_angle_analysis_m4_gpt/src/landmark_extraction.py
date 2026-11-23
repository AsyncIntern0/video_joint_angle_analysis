"""Milestone 3: MediaPipe landmark extraction -> tidy CSVs.

Two backends produce the same arrays:
  - "tasks"  : current MediaPipe Tasks API, pose_landmarker_heavy.task (recommended, used for real runs)
  - "legacy" : mp.solutions.pose (mediapipe 0.10.14, bundled 'full' model) -- fallback / testing only
"""
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

LANDMARK_NAMES = [
    "NOSE", "LEFT_EYE_INNER", "LEFT_EYE", "LEFT_EYE_OUTER", "RIGHT_EYE_INNER", "RIGHT_EYE",
    "RIGHT_EYE_OUTER", "LEFT_EAR", "RIGHT_EAR", "MOUTH_LEFT", "MOUTH_RIGHT",
    "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW", "LEFT_WRIST", "RIGHT_WRIST",
    "LEFT_PINKY", "RIGHT_PINKY", "LEFT_INDEX", "RIGHT_INDEX", "LEFT_THUMB", "RIGHT_THUMB",
    "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE", "LEFT_ANKLE", "RIGHT_ANKLE",
    "LEFT_HEEL", "RIGHT_HEEL", "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX",
]
N = len(LANDMARK_NAMES)  # 33

HEAVY_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")


def _detect_tasks(video_path, model_path):
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    model_path = Path(model_path)
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading", HEAVY_URL)
        urllib.request.urlretrieve(HEAVY_URL, model_path)
    opts = vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = []
    i = 0
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            h, w = f.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            res = lm.detect_for_video(img, int(round(i * 1000 / fps)))
            rec = None
            if res.pose_landmarks:
                L, W = res.pose_landmarks[0], res.pose_world_landmarks[0]
                rec = {
                    "x": np.array([l.x for l in L]), "y": np.array([l.y for l in L]),
                    "z": np.array([l.z for l in L]),
                    "vis": np.array([l.visibility for l in L]),
                    "pres": np.array([l.presence for l in L]),
                    "wx": np.array([l.x for l in W]), "wy": np.array([l.y for l in W]),
                    "wz": np.array([l.z for l in W]),
                }
            out.append(rec)
            i += 1
    cap.release()
    return out, fps, (w, h)


def _detect_legacy(video_path):
    import mediapipe as mp
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, smooth_landmarks=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        r = pose.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        rec = None
        if r.pose_landmarks:
            L, W = r.pose_landmarks.landmark, r.pose_world_landmarks.landmark
            rec = {
                "x": np.array([l.x for l in L]), "y": np.array([l.y for l in L]),
                "z": np.array([l.z for l in L]), "vis": np.array([l.visibility for l in L]),
                "pres": np.full(N, np.nan),  # not provided by the legacy API
                "wx": np.array([l.x for l in W]), "wy": np.array([l.y for l in W]),
                "wz": np.array([l.z for l in W]),
            }
        out.append(rec)
    cap.release()
    return out, fps, (w, h)


def extract(video_path, backend="tasks", model_path="models/pose_landmarker_heavy.task"):
    if backend == "tasks":
        return _detect_tasks(video_path, model_path)
    if backend == "legacy":
        return _detect_legacy(video_path)
    raise ValueError(backend)


def to_long_dataframe(records, fps, size, vis_thresh=0.5, not_measurable=None):
    """One row per (frame, landmark). Undetected frames keep their rows with NaN values and detected=False.
    Nothing is dropped or altered: occlusion is only *flagged*."""
    w, h = size
    nm_lo, nm_hi = not_measurable if not_measurable else (None, None)
    rows = []
    for fi, rec in enumerate(records):
        nm = bool(nm_lo is not None and nm_lo <= fi <= nm_hi)
        for k, name in enumerate(LANDMARK_NAMES):
            if rec is None:
                rows.append((fi, fi / fps, k, name, False, *([np.nan] * 8), True, False, nm))
                continue
            x_px, y_px = rec["x"][k] * w, rec["y"][k] * h
            vis = rec["vis"][k]
            out_of_frame = not (0 <= x_px < w and 0 <= y_px < h)
            rows.append((fi, fi / fps, k, name, True, x_px, y_px, rec["z"][k], vis, rec["pres"][k],
                         rec["wx"][k], rec["wy"][k], rec["wz"][k],
                         bool(vis < vis_thresh), out_of_frame, nm))
    cols = ["frame", "time_s", "landmark_id", "landmark", "detected", "x_px", "y_px", "z_rel",
            "visibility", "presence", "world_x_m", "world_y_m", "world_z_m",
            "low_visibility", "out_of_frame", "not_measurable_range"]
    df = pd.DataFrame(rows, columns=cols)
    return df


def to_wide_dataframe(df_long):
    """One row per frame; columns <LANDMARK>_{x_px,y_px,z_rel,visibility,world_x_m,world_y_m,world_z_m}."""
    vals = ["x_px", "y_px", "z_rel", "visibility", "world_x_m", "world_y_m", "world_z_m"]
    wide = df_long.pivot(index="frame", columns="landmark", values=vals)
    wide.columns = [f"{lm}_{v}" for v, lm in wide.columns]
    meta = df_long.groupby("frame").agg(time_s=("time_s", "first"), detected=("detected", "first"),
                                        not_measurable_range=("not_measurable_range", "first"))
    return meta.join(wide).reset_index()
