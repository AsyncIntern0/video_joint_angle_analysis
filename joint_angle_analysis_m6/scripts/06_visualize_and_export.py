"""Milestone 6: annotated video, per-segment angle plots, final CSV export.

Main angle = 3D (MediaPipe world), filtered (Milestone 5). Reads landmarks_wide.csv,
angles_filtered.csv and the video; writes only new files (never touches *_raw.csv).

Outputs
  outputs/videos/annotated_3d_angles.mp4
  outputs/plots/segments/<segment>_angles_3d.png, overview_angles_3d.png
  outputs/csv/angles_final.csv, outputs/csv/segment_summary.csv
  outputs/annotated_keyframes/*.jpg
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load(open(ROOT / "config.yaml"))
THR = cfg["landmarks"]["visibility_threshold"]
nm_lo, nm_hi = cfg["landmarks"]["not_measurable_frames"]

lm = pd.read_csv(ROOT / "outputs/csv/landmarks_wide.csv")
af = pd.read_csv(ROOT / "outputs/csv/angles_filtered.csv")
assert (lm.frame.values == af.frame.values).all()

NAMES = {  # key -> (panel label, vertex landmark used to place the number)
    "trunk_incl": ("Trunk incl.", None),
    "shoulder_right": ("R shoulder", "RIGHT_SHOULDER"), "shoulder_left": ("L shoulder", "LEFT_SHOULDER"),
    "elbow_right": ("R elbow", "RIGHT_ELBOW"), "elbow_left": ("L elbow", "LEFT_ELBOW"),
    "hip_right": ("R hip", "RIGHT_HIP"), "knee_right": ("R knee", "RIGHT_KNEE"),
}
BONES = [("LEFT_SHOULDER", "RIGHT_SHOULDER"), ("LEFT_HIP", "RIGHT_HIP"),
         ("LEFT_SHOULDER", "LEFT_HIP"), ("RIGHT_SHOULDER", "RIGHT_HIP"),
         ("LEFT_SHOULDER", "LEFT_ELBOW"), ("LEFT_ELBOW", "LEFT_WRIST"),
         ("RIGHT_SHOULDER", "RIGHT_ELBOW"), ("RIGHT_ELBOW", "RIGHT_WRIST"),
         ("RIGHT_HIP", "RIGHT_KNEE"), ("RIGHT_KNEE", "RIGHT_ANKLE"),
         ("LEFT_HIP", "LEFT_KNEE"), ("LEFT_KNEE", "LEFT_ANKLE")]
SHOWN = {a for b in BONES for a in b}
SHOW_STATUS = {"valid", "interpolated", "spike_removed"}   # statuses that carry a filtered value


def pt(row, name):
    x, y, v = row[f"{name}_x_px"], row[f"{name}_y_px"], row[f"{name}_visibility"]
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    return int(round(x)), int(round(y)), float(v)


def annotate(frame, i):
    r, a = lm.iloc[i], af.iloc[i]
    img = frame.copy()
    nm = bool(a.not_measurable_range)
    detected = bool(r.detected)
    # skeleton
    if detected:
        for p, q in BONES:
            P, Q = pt(r, p), pt(r, q)
            if P is None or Q is None:
                continue
            good = P[2] >= THR and Q[2] >= THR
            col = (150, 150, 150) if nm else ((0, 200, 0) if good else (0, 140, 255))
            cv2.line(img, P[:2], Q[:2], col, 2 if good else 1, cv2.LINE_AA)
        for n in SHOWN:
            P = pt(r, n)
            if P is None:
                continue
            col = (150, 150, 150) if nm else ((0, 255, 0) if P[2] >= THR else (0, 140, 255))
            cv2.circle(img, P[:2], 4, col, -1 if P[2] >= THR else 1, cv2.LINE_AA)
    # numbers next to joints that carry a valid filtered value
    for key, (label, vtx) in NAMES.items():
        st, val = a[f"{key}_3d_status"], a[f"{key}_3d_filt"]
        if detected and not nm and st in SHOW_STATUS and np.isfinite(val):
            P = pt(r, vtx) if vtx else None
            if key == "trunk_incl":
                S, Hh = [(pt(r, "LEFT_SHOULDER"), pt(r, "RIGHT_SHOULDER")), (pt(r, "LEFT_HIP"), pt(r, "RIGHT_HIP"))]
                if None in (S[0], S[1], Hh[0], Hh[1]):
                    continue
                P = ((S[0][0] + S[1][0] + Hh[0][0] + Hh[1][0]) // 4, (S[0][1] + S[1][1] + Hh[0][1] + Hh[1][1]) // 4)
            if P is not None:
                cv2.putText(img, f"{val:.0f}", (P[0] + 6, P[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 255), 1, cv2.LINE_AA)
    # side panel
    ov = img.copy()
    cv2.rectangle(ov, (0, 0), (232, 190), (0, 0, 0), -1)
    img = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
    cv2.putText(img, f"frame {int(a.frame):3d}  t={a.time_s:5.2f}s  {a.segment}", (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    for k, (key, (label, _)) in enumerate(NAMES.items()):
        st, val = a[f"{key}_3d_status"], a[f"{key}_3d_filt"]
        y = 40 + 21 * k
        if st in SHOW_STATUS and np.isfinite(val):
            txt, col = f"{label:<11}{val:6.1f} deg" + ("  *" if st != "valid" else ""), (255, 255, 255)
        else:
            tag = {"not_measurable": "not measurable", "invalid": "low visibility", "run_too_short": "run too short"}.get(st, st)
            txt, col = f"{label:<11}-- ({tag})", (140, 140, 255)
        cv2.putText(img, txt, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    cv2.putText(img, "3D filtered | * = interpolated/spike-replaced", (6, 184), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                (200, 200, 200), 1, cv2.LINE_AA)
    # banners
    if nm or not detected:
        msg = "NOT MEASURABLE: skeleton unreliable (worker hidden behind seat)" if nm else "NO DETECTION"
        cv2.rectangle(img, (0, img.shape[0] - 30), (img.shape[1], img.shape[0]), (0, 0, 160), -1)
        cv2.putText(img, msg, (10, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


# ---------------- annotated video ----------------
vpath = ROOT / cfg["video"]["path"]
cap = cv2.VideoCapture(str(vpath))
print("Video path:", vpath)
print("File exists:", Path(vpath).exists())
print("Video opened:", cap.isOpened())
fps = cap.get(cv2.CAP_PROP_FPS)
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
(ROOT / "outputs/videos").mkdir(parents=True, exist_ok=True)
tmp = ROOT / "outputs/videos/_tmp.mp4"
out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
key_frames = {15, 60, 135, 180, 210, 255, 300}
(ROOT / "outputs/annotated_keyframes").mkdir(parents=True, exist_ok=True)
i = 0
while True:
    ok, fr = cap.read()
    if not ok:
        break
    ann = annotate(fr, i)
    out.write(ann)
    if i in key_frames:
        cv2.imwrite(str(ROOT / f"outputs/annotated_keyframes/annotated_{i:05d}.jpg"), ann)
    i += 1
cap.release(); out.release()
assert i == len(lm), f"video has {i} frames but CSV has {len(lm)}"
final = ROOT / "outputs/videos/annotated_3d_angles.mp4"
r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", str(final)])
if r.returncode == 0:
    tmp.unlink()
else:
    tmp.replace(final); print("ffmpeg re-encode failed; kept mp4v file")
print("video:", final, i, "frames")

# ---------------- final CSV export ----------------
exp = af[["frame", "time_s", "segment", "not_measurable_range"]].copy()
for key in NAMES:
    exp[f"{key}_deg"] = af[f"{key}_3d_filt"]                 # MAIN: 3D, filtered
    exp[f"{key}_raw_deg"] = af[f"{key}_3d_raw"]              # 3D, trusted frames only, unfiltered
    exp[f"{key}_status"] = af[f"{key}_3d_status"]
    exp[f"{key}_2d_deg_comparison"] = af[f"{key}_2d_filt"]   # comparison only
exp.to_csv(ROOT / "outputs/csv/angles_final.csv", index=False)

rows = []
for seg, g in exp.groupby("segment", sort=False):
    for key, (label, _) in NAMES.items():
        v = g[f"{key}_deg"].dropna()
        note = ""
        if key == "trunk_incl" and seg in ("rear_view", "turn"):
            note = "lateral lean from behind, NOT forward flexion; not comparable to side_view"
        rows.append(dict(segment=seg, frames=f"{g.frame.min()}-{g.frame.max()}", angle=key, frames_total=len(g),
                         frames_with_value=len(v), min_deg=round(v.min(), 1) if len(v) else np.nan,
                         mean_deg=round(v.mean(), 1) if len(v) else np.nan,
                         max_deg=round(v.max(), 1) if len(v) else np.nan,
                         range_deg=round(v.max() - v.min(), 1) if len(v) else np.nan, note=note))
pd.DataFrame(rows).to_csv(ROOT / "outputs/csv/segment_summary.csv", index=False)

# ---------------- plots ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pdir = ROOT / "outputs/plots/segments"
pdir.mkdir(parents=True, exist_ok=True)


def panel(ax, g, key, label):
    ax.plot(g.time_s, g[f"{key}_raw_deg"], ".", ms=3, color="tab:blue", alpha=0.6, label="raw (trusted)")
    ax.plot(g.time_s, g[f"{key}_deg"], "-", lw=1.8, color="tab:red", label="filtered 6 Hz")
    ip = g[f"{key}_status"].isin(["interpolated"])
    ax.plot(g.time_s[ip], g[f"{key}_deg"][ip], "o", mfc="none", color="tab:green", ms=6, label="interpolated")
    ax.set_ylabel(f"{label} (deg)"); ax.grid(alpha=0.3)


for seg, g in exp.groupby("segment", sort=False):
    keys = [k for k in NAMES if g[f"{k}_raw_deg"].notna().any()]
    if not keys:
        continue
    fig, axes = plt.subplots(len(keys), 1, figsize=(10, 2.3 * len(keys) + 0.8), sharex=True, squeeze=False)
    for ax, k in zip(axes[:, 0], keys):
        panel(ax, g, k, NAMES[k][0])
        n_raw, n_f = int(g[f"{k}_raw_deg"].notna().sum()), int(g[f"{k}_deg"].notna().sum())
        ax.set_title(f"{NAMES[k][0]}: {n_raw} trusted / {n_f} filtered of {len(g)} frames", fontsize=9, loc="left")
    axes[0, 0].legend(fontsize=7, ncol=3)
    axes[-1, 0].set_xlabel("Time (s)")
    fig.suptitle(f"{seg} (frames {g.frame.min()}-{g.frame.max()}), 3D angles", y=0.995)
    fig.tight_layout(); fig.savefig(pdir / f"{seg}_angles_3d.png", dpi=140); plt.close(fig)

fig, axes = plt.subplots(len(NAMES), 1, figsize=(12, 2.1 * len(NAMES)), sharex=True)
for ax, (k, (label, _)) in zip(axes, NAMES.items()):
    panel(ax, exp, k, label)
    ax.axvspan(nm_lo / fps, (nm_hi + 1) / fps, color="grey", alpha=0.2)
    for seg, g in exp.groupby("segment", sort=False):
        ax.axvline(g.time_s.min(), color="k", lw=0.6, ls=":")
axes[0].legend(fontsize=7, ncol=3); axes[-1].set_xlabel("Time (s)  (grey = not measurable; dotted = segment boundaries)")
fig.suptitle("All angles, 3D filtered (trunk after 7.5 s = lateral lean, not forward flexion)", y=0.998)
fig.tight_layout(); fig.savefig(pdir / "overview_angles_3d.png", dpi=130); plt.close(fig)
print("done")
