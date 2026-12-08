"""Acoustic-only features from a single cued EchoSpeak clip.

Inputs are coherent baseband envelopes ordered [probe tone, time]. No
participant-specific calibration or information from adjacent clips is used.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _spectral_traces(echo, rate):
    """Directional power near the carrier after removing the local static path."""
    width = int(round(0.24 * rate))
    hop = max(1, int(round(0.04 * rate)))
    windows = sliding_window_view(echo, width, axis=-1)[:, ::hop, :]
    taper = np.hanning(width)
    static = np.sum(windows * taper, axis=-1, keepdims=True) / taper.sum()
    spectrum = np.fft.fft((windows - static) * taper, axis=-1) / taper.sum()
    frequency = np.fft.fftfreq(width, 1.0 / rate)
    center = (np.arange(windows.shape[1]) * hop + 0.5 * (width - 1)) / rate
    power = np.abs(spectrum) ** 2
    bands = [(2, 10), (10, 22), (22, 39)]
    def directional_energy(sign):
        return np.stack([
            np.sum(power[..., (sign * frequency >= low) & (sign * frequency < high)], axis=-1)
            for low, high in bands
        ])
    return center, directional_energy(1), directional_energy(-1)


def _temporal_pool(traces, times, edges):
    return np.stack([
        np.mean(traces[..., (times >= lo) & (times < hi)], axis=-1)
        for lo, hi in zip(edges[:-1], edges[1:])
    ], axis=-1)


def _shape_features(trace, times):
    """Center, spread, duration and two-peak structure for each activity band."""
    # A positive activity mass relative to the quieter frames within the event.
    mass = np.maximum(trace - np.percentile(trace, 20, axis=-1, keepdims=True), 0)
    mass /= np.maximum(mass.sum(axis=-1, keepdims=True), 1e-12)
    center = np.sum(times * mass, axis=-1, keepdims=True)
    spread = np.sqrt(np.sum((times - center) ** 2 * mass, axis=-1))
    cdf = np.cumsum(mass, axis=-1)
    quantiles = [times[np.argmax(cdf >= q, axis=-1)] for q in (0.2, 0.5, 0.8)]
    changes = np.diff(trace, axis=-1)
    return np.stack([
        center[:, 0], spread, *quantiles, np.mean(np.abs(changes), axis=-1),
        np.percentile(trace, 90, axis=-1) - np.percentile(trace, 10, axis=-1),
    ])


def motion_features(baseband, rate=500, cue_s=0.75):
    """Build a fixed vector from a three-second clip, cue at 0.75 s by default."""
    baseband = np.asarray(baseband)
    if baseband.ndim != 2 or not np.iscomplexobj(baseband):
        raise ValueError("Expected complex baseband with shape [tones, samples]")
    if rate < 100 or baseband.shape[1] / rate < cue_s + 1.93:
        raise ValueError("Clip too short or baseband rate too low for the motion windows")
    level = np.median(np.abs(baseband), axis=-1, keepdims=True)
    floor = max(1e-12, 0.02 * float(np.median(level)))
    echo = baseband / np.maximum(level, floor)
    times, positive, negative = _spectral_traces(echo, rate)
    times -= cue_s
    quiet = (times > -0.58) & (times < -0.26)
    active = (times > 0.32) & (times < 1.92)
    if np.count_nonzero(quiet) < 2 or np.count_nonzero(active) < 12:
        raise ValueError("Insufficient baseband samples around cue")
    # The frequency bands end below the stationary 44-Hz sidebands observed in
    # the pilot session. Every activity frame also excludes the short GO beep.
    both = positive + negative
    baseline = np.median(both[..., quiet], axis=-1, keepdims=True)
    eps = 1e-12
    snr = np.log((both + eps) / (baseline + eps))
    motion = np.median(snr, axis=1)
    absolute = np.median(np.log(both + eps), axis=1)
    direction = np.median((positive - negative) / (both + eps), axis=1)
    # Spectral shape in each frame and the direction of frequency shifts are
    # portable cues when a participant or a laptop changes.
    color = absolute[1:] - absolute[:-1]
    response = np.vstack([motion, color, direction])
    edges = np.linspace(0.32, 1.92, 9)
    time_profile = _temporal_pool(response, times, edges)
    # Keep within-event shape alongside absolute activity. Carrier levels
    # themselves are excluded; the three absolute features describe movement.
    selected = absolute[:, active]
    shape = _shape_features(motion[:, active], times[active])
    stats = [np.percentile(selected, q, axis=-1) for q in (20, 60, 90)]
    features = np.concatenate([time_profile.ravel(), shape.ravel(), *stats])
    return np.nan_to_num(features).astype(np.float32)


def trajectory_features(baseband, rate=500, cue_s=0.75):
    """Phase-invariant slow-motion trajectories and a summary of event shape."""
    from scipy.ndimage import gaussian_filter1d
    baseband = np.asarray(baseband)
    times = np.arange(baseband.shape[-1]) / rate - cue_s
    quiet = (times > -0.58) & (times < -0.26)
    active = (times >= 0.32) & (times < 1.92)
    level = np.median(np.abs(baseband), axis=-1, keepdims=True)
    echo = baseband / np.maximum(level, max(1e-12, .02 * float(np.median(level))))
    smooth = gaussian_filter1d(echo, max(1.0, .021 * rate), axis=-1)
    # Remove a constant carrier-frequency offset using an interior quiet segment.
    step = smooth[:, 1:] * smooth[:, :-1].conj()
    drift = np.median(np.angle(step[:, quiet[1:]]), axis=1, keepdims=True)
    smooth = smooth * np.exp(-1j * drift * np.arange(baseband.shape[-1]))
    traces = []
    absolute = []
    for lag_s in (.04, .12, .28):
        delta = max(1, int(round(lag_s * rate / 2)))
        motion = np.abs(np.roll(smooth, -delta, axis=1) - np.roll(smooth, delta, axis=1))
        # Circular edges from roll are outside every retained window.
        bg = np.median(motion[:, quiet], axis=1, keepdims=True)
        traces.append(np.median(np.log((motion + 1e-7) / (bg + 1e-7)), axis=0))
        absolute.append(np.median(np.log(motion[:, active] + 1e-7), axis=0))
    traces = np.asarray(traces)
    # Find a soft event center for local shape pooling, allowing natural onset
    # variation across different speakers.
    active_times = times[active]
    selected = traces[:, active]
    middle = np.maximum(selected[1] - np.percentile(selected[1], 30), 0)
    center = np.average(active_times, weights=middle + 1e-8)
    centered_bins = np.linspace(-.50, .50, 6)
    def align_pool(trace):
        return np.interp(center + centered_bins, active_times, trace)
    aligned = np.stack([align_pool(trace) for trace in selected])
    edges = np.linspace(.32, 1.92, 9)
    abundance = np.percentile(absolute, (25, 75, 92), axis=1)
    return np.concatenate([
        _temporal_pool(traces, times, edges).ravel(), _shape_features(selected, active_times).ravel(),
        abundance.ravel(), aligned.ravel(),
    ]).astype(np.float32)


VARIANTS = ("spectral_svm", "motion_svm", "motion_svm_wide", "motion_forest", "motion_kernel")


def build_features(baseband):
    return np.concatenate([motion_features(baseband), trajectory_features(baseband)])


def make_model(kind):
    """Models accept build_features vectors; every transformer is fitted per fold."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import RobustScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.kernel_approximation import Nystroem
    from sklearn.svm import SVC
    from sklearn.ensemble import ExtraTreesClassifier
    if kind not in VARIANTS:
        raise ValueError(f"Unknown model: {kind}")
    steps = []
    n_features = 166
    if kind == "spectral_svm":
        n_features = 94
        steps.append(ColumnTransformer([("spectra", "passthrough", list(range(94)))]))
    if kind == "motion_forest":
        return ExtraTreesClassifier(n_estimators=200, min_samples_leaf=4, max_features=.5,
                                    class_weight="balanced", n_jobs=2, random_state=19)
    steps.append(RobustScaler(quantile_range=(10, 90)))
    if kind == "motion_kernel":
        steps.append(Nystroem(kernel="rbf", gamma=1. / n_features, n_components=240, random_state=19))
        steps.append(LogisticRegression(C=7.0, class_weight="balanced", max_iter=300))
    else:
        # SVM margin-to-probability calibration is fitted entirely on the training partition.
        steps.append(SVC(kernel="rbf", C=3.0 if kind != "motion_svm_wide" else 10.,
                         gamma="scale" if kind != "motion_svm_wide" else 0.35 / n_features,
                         probability=True, class_weight="balanced", random_state=19))
    return make_pipeline(*steps)
