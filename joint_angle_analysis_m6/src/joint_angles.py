"""Milestone 4: vector-based joint-angle calculation (2D image-plane and 3D world)."""
import numpy as np


def angle_at_vertex(a, b, c):
    """Angle ABC in degrees (0-180) at vertex b, for arrays of shape (N, D) with D = 2 or 3.
    Uses atan2(|u x v|, u . v), which stays accurate near 0 and 180 degrees (unlike arccos).
    Returns NaN where any input is NaN or either vector has zero length."""
    a, b, c = (np.asarray(x, float) for x in (a, b, c))
    u, v = a - b, c - b
    dot = np.sum(u * v, axis=-1)
    if u.shape[-1] == 2:
        cross = np.abs(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0])
    else:
        cross = np.linalg.norm(np.cross(u, v), axis=-1)
    ang = np.degrees(np.arctan2(cross, dot))
    bad = (np.linalg.norm(u, axis=-1) == 0) | (np.linalg.norm(v, axis=-1) == 0)
    ang = np.where(bad, np.nan, ang)
    return ang


def angle_to_axis(start, end, axis):
    """Angle (degrees, 0-180) between vector start->end and a fixed reference axis, e.g. 'up'."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    v = end - start
    ax = np.broadcast_to(np.asarray(axis, float), v.shape)
    dot = np.sum(v * ax, axis=-1)
    if v.shape[-1] == 2:
        cross = np.abs(v[..., 0] * ax[..., 1] - v[..., 1] * ax[..., 0])
    else:
        cross = np.linalg.norm(np.cross(v, ax), axis=-1)
    ang = np.degrees(np.arctan2(cross, dot))
    return np.where(np.linalg.norm(v, axis=-1) == 0, np.nan, ang)


def signed_lean_2d(start, end):
    """Signed lean of start->end from image-vertical in degrees: + = leaning toward image right,
    - = toward image left (image y points down, so 'up' is (0, -1))."""
    v = np.asarray(end, float) - np.asarray(start, float)
    return np.degrees(np.arctan2(v[..., 0], -v[..., 1]))


UP_2D = np.array([0.0, -1.0])        # image coordinates: y grows downward
UP_3D = np.array([0.0, -1.0, 0.0])   # MediaPipe world: y grows downward, camera-aligned
