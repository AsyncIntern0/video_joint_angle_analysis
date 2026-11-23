"""Milestone 5: temporal processing of angle time series.

Order per series:  mask invalid -> spike removal (Hampel, per valid run) -> fill short interior
gaps (linear, never inside the not-measurable range) -> Butterworth low-pass per run.
Filtering never crosses a NaN gap. Raw data is never modified (this module returns new arrays).
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt


def runs(mask):
    """Inclusive (start, end) index pairs of consecutive True values."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(np.concatenate([[0], m.view(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def split_runs(rs, segment):
    """Split runs wherever the segment label changes."""
    out = []
    for s, e in rs:
        start = s
        for i in range(s + 1, e + 1):
            if segment[i] != segment[i - 1]:
                out.append((start, i - 1)); start = i
        out.append((start, e))
    return out


def hampel_spikes(x, window=9, sigma=3.0, min_dev=8.0):
    """Boolean mask of spike samples in one gap-free run (rolling median / MAD)."""
    n = len(x)
    if n < 5:
        return np.zeros(n, bool)
    h = window // 2
    spikes = np.zeros(n, bool)
    for i in range(n):
        w = x[max(0, i - h): i + h + 1]
        med = np.median(w)
        mad = 1.4826 * np.median(np.abs(w - med))
        spikes[i] = abs(x[i] - med) > max(sigma * mad, min_dev)
    return spikes


def fill_short_gaps(x, max_gap, forbidden, segment=None):
    """Linearly fill interior NaN gaps of <= max_gap frames. A gap is skipped if it touches a
    forbidden frame (not-measurable range) or, when segment is given, spans a segment change.
    Returns (filled copy, boolean mask of filled samples)."""
    y = x.copy()
    filled = np.zeros(len(x), bool)
    for s, e in runs(np.isnan(x)):
        if s == 0 or e == len(x) - 1:
            continue                      # not bounded on both sides
        if e - s + 1 > max_gap or forbidden[s:e + 1].any():
            continue
        if segment is not None and len(set(segment[s - 1:e + 2])) > 1:
            continue
        y[s:e + 1] = np.interp(np.arange(s, e + 1), [s - 1, e + 1], [x[s - 1], x[e + 1]])
        filled[s:e + 1] = True
    return y, filled


def lowpass_runs(x, fs, cutoff, order, min_run):
    """Zero-phase Butterworth low-pass on each gap-free run separately.
    Returns (filtered, mask of samples in runs that were too short to filter)."""
    y = np.full(len(x), np.nan)
    too_short = np.zeros(len(x), bool)
    sos = butter(order, cutoff, btype="low", fs=fs, output="sos")
    # sosfiltfilt needs len(run) > padlen (15 for order 4), so a run of exactly padlen frames crashes.
    padlen = 3 * (2 * sos.shape[0] + 1)
    min_run = max(min_run, padlen + 1)
    for s, e in runs(~np.isnan(x)):
        if e - s + 1 < min_run:
            too_short[s:e + 1] = True
            continue
        y[s:e + 1] = sosfiltfilt(sos, x[s:e + 1])
    return y, too_short


def process_series(raw, valid, forbidden, fs, cfg, segment=None):
    """raw: angle values; valid: bool mask of trusted samples; forbidden: not-measurable frames.
    segment: pass labels to split runs / forbid gap fill across segments.
    Returns dict of arrays: masked, clean, filt, spike, filled, jump, short."""
    n = len(raw)
    masked = np.where(valid & ~forbidden & np.isfinite(raw), raw, np.nan)

    spike = np.zeros(n, bool)
    rs = runs(~np.isnan(masked))
    if segment is not None:
        rs = split_runs(rs, segment)
    for s, e in rs:
        spike[s:e + 1] = hampel_spikes(masked[s:e + 1], cfg["hampel_window"],
                                       cfg["hampel_sigma"], cfg["hampel_min_deviation_deg"])
    despiked = np.where(spike, np.nan, masked)

    clean, filled = fill_short_gaps(despiked, cfg["max_gap_frames"], forbidden, segment)

    # filter per run; for split series, filter each segment piece on its own
    filt = np.full(n, np.nan)
    short = np.zeros(n, bool)
    rs = runs(~np.isnan(clean))
    if segment is not None:
        rs = split_runs(rs, segment)
    for s, e in rs:
        f, sh = lowpass_runs(clean[s:e + 1], fs, cfg["butterworth_cutoff_hz"],
                             cfg["butterworth_order"], cfg["min_run_frames"])
        filt[s:e + 1] = f
        short[s:e + 1] = sh

    jump = np.zeros(n, bool)                       # flagged only, never removed
    d = np.abs(np.diff(clean)) * fs
    jump[1:] = np.isfinite(d) & (d > cfg["max_velocity_deg_s"])
    return dict(masked=masked, clean=clean, filt=filt, spike=spike, filled=filled,
                jump=jump, short=short)
