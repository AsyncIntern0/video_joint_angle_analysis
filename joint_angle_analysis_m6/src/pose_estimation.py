"""Milestone 2: pose estimation wrappers (MediaPipe BlazePose, optional YOLO-Pose)."""
import cv2
import numpy as np

# MediaPipe (legacy solutions API: models are bundled in the wheel, no download needed)
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
MP_NAMES = [l.name for l in mp_pose.PoseLandmark]


class MediaPipePose:
    def __init__(self, complexity=1, static=False, det_conf=0.5, track_conf=0.5, smooth=True):
        self.pose = mp_pose.Pose(static_image_mode=static, model_complexity=complexity,
                                 smooth_landmarks=smooth,
                                 min_detection_confidence=det_conf,
                                 min_tracking_confidence=track_conf)

    def process(self, bgr):
        """Return dict with 'px' (33x2 pixel xy), 'z', 'vis' (33,), 'world' (33x3) or None."""
        h, w = bgr.shape[:2]
        res = self.pose.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not res.pose_landmarks:
            return None
        lm = res.pose_landmarks.landmark
        out = {
            "px": np.array([[l.x * w, l.y * h] for l in lm]),
            "z": np.array([l.z for l in lm]),
            "vis": np.array([l.visibility for l in lm]),
            "raw": res.pose_landmarks,
        }
        if res.pose_world_landmarks:
            out["world"] = np.array([[l.x, l.y, l.z] for l in res.pose_world_landmarks.landmark])
        return out

    def draw(self, bgr, result, vis_thresh=0.5):
        img = bgr.copy()
        if result is None:
            cv2.putText(img, "NO DETECTION", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return img
        h, w = img.shape[:2]
        for a, b in mp_pose.POSE_CONNECTIONS:
            va, vb = result["vis"][a], result["vis"][b]
            col = (0, 255, 0) if min(va, vb) >= vis_thresh else (0, 165, 255)
            cv2.line(img, tuple(result["px"][a].astype(int)), tuple(result["px"][b].astype(int)), col, 2)
        for i, (x, y) in enumerate(result["px"]):
            col = (0, 255, 0) if result["vis"][i] >= vis_thresh else (0, 0, 255)
            cv2.circle(img, (int(x), int(y)), 3, col, -1)
        return img
