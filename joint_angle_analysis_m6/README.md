# Joint angle analysis from video

Milestones 1-2 done (preprocessing, pose estimation comparison).

## Environment notes
- MediaPipe: `mediapipe==0.10.14` (legacy `mp.solutions.pose`, bundled models, `model_complexity` 0/1), `numpy<2`.
- YOLO-Pose: `ultralytics` + `torch` (large; run `scripts/02b_run_yolo_pose.py` in an environment that has them).
  Weights: `models/yolo11n-pose.pt` (not included in the zip).

## Run order
1. `python scripts/01_preprocess_video.py`
2. `python scripts/02_run_pose_estimation.py`   (MediaPipe)
3. `python scripts/02b_run_yolo_pose.py`        (YOLO11n-Pose)
