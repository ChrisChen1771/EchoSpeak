"""Carrier-invariant summaries of lip-motion timing and relative echo amplitude.

Takes 3-second clips with a GO cue at 0.75 s. The response features start
at 1.05 s and the reference interval ends at 0.55 s to avoid the audible cue
and resampling transients. No recording metadata is used for prediction.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def features(bb):
    if bb.shape != (8, 1500):
        raise ValueError("Expected eight demodulated tones and 3 seconds at 500 Hz")
    # Equalize the direct speaker-to-microphone path. The floor limits amplification
    # when a carrier is missing (particularly important for the probe-off control).
    gain = np.abs(bb[:, 65:275].mean(axis=1))
    echo = bb / np.maximum(gain, max(1e-7, np.median(gain) * 0.1))[:, None]
    outputs = []
    for width, lag in ((4, 8), (12, 20), (24, 40)):
        smooth = gaussian_filter1d(echo, width, axis=1)
        speed = np.abs(smooth[:, lag:] - smooth[:, :-lag])
        reference = speed[:, 65:260]
        # A robust aggregation of tones is invariant to arbitrary carrier phase.
        activity = speed[:, 525:1375]
        floor = np.maximum(np.median(reference, axis=1), 1e-5)
        relative = activity / floor[:, None]
        quantiles = np.quantile(relative, [0.25, 0.5, 0.75], axis=0)
        motion = np.log1p(quantiles)
        absolute = np.log1p(np.median(activity, axis=0) / 0.001)
        strength = motion[1]
        shape = strength / max(np.quantile(strength, 0.90), 0.05)
        traces = np.vstack([motion, absolute, shape])
        # Preserve the coarse shape and duration while allowing variable response time.
        for window in np.array_split(traces, 10, axis=1):
            outputs.extend(window.mean(axis=1))
        outputs.extend(np.quantile(traces, [0.1, 0.5, 0.8, 0.95], axis=1).ravel())
        mass = strength + 1e-6
        time = np.linspace(0., 1., len(mass))
        centre = np.average(time, weights=mass)
        outputs.extend([centre, np.average((time-centre)**2, weights=mass),
                        np.mean(shape > 0.6), np.mean(shape > 0.9)])
        for lag_frames in (40, 80, 160, 240):
            outputs.append(np.mean(np.abs(shape[lag_frames:] - shape[:-lag_frames])))
    return np.asarray(outputs, dtype=np.float32)


def classifier(name, seed=396):
    if name == 'trees':
        return ExtraTreesClassifier(n_estimators=320, min_samples_leaf=3,
                                    max_features=0.65, n_jobs=2, random_state=seed)
    c = {'svm1': 1., 'svm8': 8., 'svm32': 32.}[name]
    return make_pipeline(StandardScaler(), SVC(C=c, gamma='scale', probability=True,
                                               random_state=seed))
