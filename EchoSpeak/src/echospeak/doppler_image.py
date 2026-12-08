"""RBF SVM over signed time-frequency images from baseband echoes only."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

CLASSES = ("BACK", "MENU", "BANANA", "GO", "OKAY", "STOP", "NEXT", "APPLE",
           "REST", "CHEWING", "YAWNING", "TALKING")
BAND_GROUPS = ((1,), (2,), (3,), (4,), (5, 6), (7, 8, 9), (13, 14, 15, 16, 17))
PRE = np.arange(90, 291, 25)
POST = np.arange(495, 1421, 25)
WEIGHTS = np.asarray([1., .9, .7, .6, .55, .55], np.float32)


def pool_time(z, bins):
    pieces = [z[..., a].mean(-1) for a in np.array_split(np.arange(z.shape[-1]), bins)]
    return np.stack(pieces, axis=-1).reshape(len(z), -1)


def features(bb):
    """Images start 240 ms after the cue; their 256-ms windows start >=112 ms after it."""
    bb = np.asarray(bb)
    if bb.ndim != 3 or bb.shape[1:] != (8, 1500) or not np.iscomplexobj(bb):
        raise ValueError("Expected [N,8,1500] complex baseband at 500 Hz")
    result = [[] for _ in WEIGHTS]
    taper = np.hanning(128).astype(np.float32)
    for i in range(0, len(bb), 32):
        h = bb[i:i+32]
        carrier = np.median(np.abs(h[..., 20:-20]), axis=-1, keepdims=True)
        h = h / np.maximum(carrier, np.maximum(1e-7, .03*np.median(carrier, axis=1, keepdims=True)))
        all_frame = np.lib.stride_tricks.sliding_window_view(h, 128, axis=-1)
        frame = all_frame[:, :, np.r_[PRE, POST]-64, :]
        local_dc = (frame * taper).sum(axis=-1, keepdims=True)/taper.sum()
        spec = np.fft.fft((frame - local_dc) * taper, axis=-1) / taper.sum()
        power = np.abs(spec)**2
        directional_bands = [power[..., [sgn*j for j in band]].mean(axis=-1)
                             for sgn in (1, -1) for band in BAND_GROUPS]
        p = np.stack(directional_bands, axis=2)  # clips, tones, frequency, time
        b = np.median(p[..., :len(PRE)], axis=-1, keepdims=True)
        p = p[..., len(PRE):]
        floor = np.maximum(2e-10, .02 * np.median(b, axis=(1, 2), keepdims=True))
        change = np.log(p + floor) - np.log(b + floor)
        absolute = np.log(p + floor)
        change = np.median(change, axis=1)
        absolute = np.median(absolute, axis=1)
        signed_pos, signed_neg = np.split(change, 2, axis=1)
        direction = signed_pos - signed_neg
        avg = (signed_pos + signed_neg)*.5
        absolute_pos, absolute_neg = np.split(absolute, 2, axis=1)
        absavg = (absolute_pos + absolute_neg)*.5
        smooth = gaussian_filter1d(avg, 1.3, axis=-1, mode="nearest")
        shape = smooth - smooth.mean(axis=-1, keepdims=True)
        shape /= np.maximum(.45, np.sqrt((shape**2).mean(axis=-1, keepdims=True)))
        feats = [
            pool_time(smooth, 12),
            pool_time(absolute, 7),
            pool_time(direction, 7),
            pool_time(shape, 12),
            np.concatenate((np.quantile(avg, [.15,.5,.85,.96], axis=-1).transpose(1,0,2).reshape(len(h),-1),
                            np.median(absavg, axis=-1), avg.std(-1)), axis=1),
            np.concatenate((pool_time(np.abs(np.diff(smooth,axis=-1)), 6),
                            pool_time(np.abs(direction), 5)),axis=1),
        ]
        for dest, block in zip(result, feats):
            dest.append(block.astype(np.float32))
    return [np.concatenate(batch) for batch in result]


def transform(x, means, scales):
    return np.concatenate([weight * np.clip((group-mu)/scale, -4, 4)/np.sqrt(group.shape[1])
                           for weight, group, mu, scale in zip(WEIGHTS, x, means, scales)],axis=1)
