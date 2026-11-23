"""Known-geometry checks for src/joint_angles.py. Run: python tests/test_joint_angles.py (or pytest)."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.joint_angles import angle_at_vertex, angle_to_axis, signed_lean_2d, UP_2D, UP_3D


def A(*p): return np.array([p], float)


def test_right_angle():
    assert np.allclose(angle_at_vertex(A(1, 0), A(0, 0), A(0, 1)), 90)

def test_straight_and_folded():
    assert np.allclose(angle_at_vertex(A(-1, 0), A(0, 0), A(1, 0)), 180)
    assert np.allclose(angle_at_vertex(A(1, 0), A(0, 0), A(2, 0)), 0)

def test_45_and_120():
    assert np.allclose(angle_at_vertex(A(1, 0), A(0, 0), A(1, 1)), 45)
    assert np.allclose(angle_at_vertex(A(1, 0), A(0, 0), A(-0.5, np.sqrt(3) / 2)), 120)

def test_3d_matches_2d_in_plane():
    a2, b2, c2 = A(3, 1), A(0.5, 0.2), A(-1, 4)
    a3, b3, c3 = (np.append(x, 0)[None] for x in (a2[0], b2[0], c2[0]))
    assert np.allclose(angle_at_vertex(a2, b2, c2), angle_at_vertex(a3, b3, c3))

def test_3d_out_of_plane():
    assert np.allclose(angle_at_vertex(A(1, 0, 0), A(0, 0, 0), A(0, 0, 1)), 90)

def test_rotation_and_scale_invariance():
    rng = np.random.default_rng(0)
    a, b, c = rng.normal(size=(3, 50, 2))
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    base = angle_at_vertex(a, b, c)
    assert np.allclose(base, angle_at_vertex(a @ R.T * 3 + 5, b @ R.T * 3 + 5, c @ R.T * 3 + 5))

def test_matches_arccos_reference():
    rng = np.random.default_rng(1)
    a, b, c = rng.normal(size=(3, 200, 3))
    u, v = a - b, c - b
    ref = np.degrees(np.arccos(np.clip((u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)), -1, 1)))
    assert np.allclose(angle_at_vertex(a, b, c), ref, atol=1e-9)

def test_degenerate_and_nan():
    assert np.isnan(angle_at_vertex(A(0, 0), A(0, 0), A(1, 1)))
    assert np.isnan(angle_at_vertex(A(np.nan, 0), A(0, 0), A(1, 1)))

def test_trunk_vs_vertical():
    hip, up = A(0, 0), A(0, -10)           # shoulder straight above hip in the image
    assert np.allclose(angle_to_axis(hip, up, UP_2D), 0)
    assert np.allclose(angle_to_axis(hip, A(10, 0), UP_2D), 90)      # horizontal
    assert np.allclose(angle_to_axis(hip, A(10, -10), UP_2D), 45)
    assert np.allclose(angle_to_axis(A(0, 0, 0), A(0, -3, 0), UP_3D), 0)

def test_signed_lean():
    assert np.allclose(signed_lean_2d(A(0, 0), A(10, -10)), 45)
    assert np.allclose(signed_lean_2d(A(0, 0), A(-10, -10)), -45)

if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); n += 1; print("ok ", k)
    print(f"{n} tests passed")
