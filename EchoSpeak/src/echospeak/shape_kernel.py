"""Fixed random convolution kernels on tone-pooled echo-motion trajectories."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


@lru_cache(maxsize=1)
def kernels():
    rng = np.random.default_rng(396)
    banks = []
    for dilation in (1, 2, 4):
        # 0.18, 0.34 and 0.66 s receptive fields at 50 Hz.
        width = 9
        weights = rng.normal(size=(56, 6, width)).astype('float32')
        weights *= (rng.random((56, 6, 1)) < 0.6)
        weights -= weights.mean(axis=2, keepdims=True)
        weights /= np.maximum(np.sqrt((weights**2).sum(axis=(1, 2), keepdims=True)), 1e-6)
        banks.append((dilation, weights))
    return banks


def features(bb):
    if bb.shape != (8, 1500):
        raise ValueError('Expected a 3-second eight-tone baseband clip')
    base = np.abs(bb[:, 60:280].mean(axis=1))
    echo = bb / np.maximum(base, max(1e-7, np.median(base) * .08))[:, None]
    traces = []
    for sigma, lag in ((3, 8), (9, 18), (20, 40)):
        smooth = gaussian_filter1d(echo, sigma=sigma, axis=1)
        diff = np.abs(smooth[:, lag:] - smooth[:, :-lag])
        scale = np.maximum(np.median(diff[:, 60:260], axis=1, keepdims=True), 1e-5)
        # Centers fall 0.32–2.08 s after GO, beyond the cue transient.
        bins = diff[:, 535:1425].reshape(8, 89, 10).mean(axis=-1)
        energy = np.median(np.log1p(bins / scale), axis=0)
        traces.extend([energy, np.median(np.log1p(bins / .001), axis=0)])
    traces = np.asarray(traces, dtype=np.float32)
    quant = np.quantile(traces, [.1,.5,.9], axis=1).astype(np.float32)
    shapes = (traces - quant[1, :, None]) / np.maximum((quant[2]-quant[0])[:,None], .15)
    summary = [quant.flatten(), traces.reshape(6, 89).mean(axis=-1)]
    for dilation, bank in kernels():
        windows = np.lib.stride_tricks.sliding_window_view(shapes, 1+8*dilation, axis=1)
        seq = np.einsum('ctw,ncw->nt', windows[:,:,::dilation], bank, optimize=True)
        quarter = seq.shape[1]//4
        peak = np.argmax(seq, axis=1) / max(1, seq.shape[1]-1)
        summary.extend([seq.max(axis=1), peak, (seq>.3).mean(axis=1),
                        (seq[:, :2*quarter]>.3).mean(axis=1),
                        (seq[:, 2*quarter:]>.3).mean(axis=1)])
    return np.concatenate(summary).astype(np.float32)


def classifier(name):
    if name == 'logistic':
        est = LogisticRegression(C=.025, max_iter=600)
    else:
        est = SVC(C={'shape2':2., 'shape8':8.}[name], probability=True, random_state=396)
    return make_pipeline(StandardScaler(), est)
