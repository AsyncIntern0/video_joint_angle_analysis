"""Milestone 1: video loading, metadata, frame extraction, contact sheet."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def get_metadata(video_path):
    """Return fps, size, frame count, duration, and rotation tag via ffprobe + OpenCV."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
         "-show_format", "-of", "json", str(video_path)],
        capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    s = info["streams"][0]
    rotation = 0
    for sd in s.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(sd["rotation"])
    cap = cv2.VideoCapture(str(video_path))
    meta = {
        "file": Path(video_path).name,
        "codec": s.get("codec_name"),
        "width": int(s["width"]),
        "height": int(s["height"]),
        "fps_nominal": cap.get(cv2.CAP_PROP_FPS),
        "fps_avg": eval(s.get("avg_frame_rate", "0/1")) if "/" in s.get("avg_frame_rate", "") else None,
        "frames_reported": int(s.get("nb_frames", 0)),
        "frames_opencv": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "duration_s": float(info["format"]["duration"]),
        "rotation_tag": rotation,
    }
    cap.release()
    return meta


def extract_frames(video_path, out_dir, step=1):
    """Save every `step`-th frame as JPEG. Returns list of (frame_idx, time_s, path)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    saved, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            p = out_dir / f"frame_{i:05d}.jpg"
            cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved.append((i, i / fps, p))
        i += 1
    cap.release()
    return saved


def blur_score(img):
    """Variance of Laplacian: low value = blurry frame."""
    return cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def make_contact_sheet(frames, out_path, every=15, cols=6, thumb_w=320):
    """Grid of thumbnails labelled with frame index and timestamp."""
    sel = [f for f in frames if f[0] % every == 0]
    if not sel:
        raise ValueError("No frames selected for contact sheet")
    thumbs = []
    for idx, t, p in sel:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        th = int(h * thumb_w / w)
        img = cv2.resize(img, (thumb_w, th))
        label = f"#{idx}  {t:.2f}s"
        cv2.rectangle(img, (0, 0), (150, 22), (0, 0, 0), -1)
        cv2.putText(img, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        thumbs.append(img)
    rows = int(np.ceil(len(thumbs) / cols))
    th, tw = thumbs[0].shape[:2]
    sheet = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for k, im in enumerate(thumbs):
        r, c = divmod(k, cols)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = im
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)
    return sheet.shape
