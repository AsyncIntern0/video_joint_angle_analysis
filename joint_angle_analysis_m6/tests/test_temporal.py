"""Synthetic checks for src/temporal.py. Run: python tests/test_temporal.py (or pytest)."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.temporal import process_series, fill_short_gaps, hampel_spikes

CFG = dict(max_gap_frames=5, butterworth_cutoff_hz=6, butterworth_order=4, hampel_window=9,
           hampel_sigma=3.0, hampel_min_deviation_deg=8, max_velocity_deg_s=600, min_run_frames=15)
FS = 30.0
t = np.arange(200) / FS


def run(x, valid=None, forbidden=None, seg=None):
    n = len(x)
    return process_series(x, np.ones(n, bool) if valid is None else valid,
                          np.zeros(n, bool) if forbidden is None else forbidden, FS, CFG, seg)


def test_spike_removed_and_flagged():
    x = 90 + 30 * np.sin(2 * np.pi * 0.5 * t); x[80] += 60
    r = run(x)
    assert r["spike"][80] and r["spike"].sum() == 1
    assert abs(r["clean"][80] - (90 + 30 * np.sin(2 * np.pi * 0.5 * t[80]))) < 5  # interpolated back

def test_short_gap_filled_long_gap_not():
    x = 90 + 30 * np.sin(2 * np.pi * 0.5 * t)
    x[50:55] = np.nan; x[100:106] = np.nan          # 5 frames, 6 frames
    y, f = fill_short_gaps(x, 5, np.zeros(200, bool))
    assert f[50:55].all() and np.isfinite(y[50:55]).all()
    assert not f[100:106].any() and np.isnan(y[100:106]).all()

def test_forbidden_range_stays_nan():
    x = 90 + 30 * np.sin(2 * np.pi * 0.5 * t)
    forb = np.zeros(200, bool); forb[98:102] = True   # 4-frame gap that would otherwise be filled
    r = run(x, forbidden=forb)
    assert np.isnan(r["clean"][98:102]).all() and np.isnan(r["filt"][98:102]).all()

def test_filter_does_not_cross_gap():
    x = np.where(t < 3, 60.0, 140.0); x[88:100] = np.nan   # step across a 12-frame gap
    r = run(x)
    assert np.allclose(r["filt"][:88], 60, atol=1e-6) and np.allclose(r["filt"][100:], 140, atol=1e-6)

def test_passband_and_stopband():
    lo = 20 * np.sin(2 * np.pi * 1.0 * t); hi = 20 * np.sin(2 * np.pi * 12.0 * t)
    assert np.abs(run(lo + 90)["filt"] - (lo + 90))[20:-20].max() < 1.0
    assert np.abs(run(hi + 90)["filt"] - 90)[20:-20].max() < 1.0

def test_short_run_not_filtered():
    x = np.full(60, np.nan); x[10:20] = 90.0
    r = run(x[:60].copy()) if False else process_series(x, np.ones(60, bool), np.zeros(60, bool), FS, CFG)
    assert r["short"][10:20].all() and np.isnan(r["filt"]).all()

def test_segment_split():
    x = np.where(np.arange(200) < 100, 30.0, 10.0)
    seg = np.where(np.arange(200) < 100, "a", "b")
    r = run(x, seg=seg)
    assert np.allclose(r["filt"][:100], 30, atol=1e-6) and np.allclose(r["filt"][100:], 10, atol=1e-6)

def test_run_of_exactly_padlen_frames_does_not_crash():
    for n in (14, 15, 16):
        x = np.full(80, np.nan); x[20:20 + n] = 90 + np.arange(n) % 3
        r = process_series(x, np.ones(80, bool), np.zeros(80, bool), FS, CFG)
        assert (np.isfinite(r["filt"]).sum() == n) == (n >= 16)   # <=15 left NaN, flagged short
        assert r["short"].sum() == (n if n <= 15 else 0)

if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
