"""Cross-carrier coherence, signed Doppler spectra, and time-localized motion.

All model inputs come from the eight ultrasonic carrier bands. Short windows are
contained entirely in the response or reference region, away from the cue.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC


def features(bb):
    quiet = bb[:, 60:280]
    gain = np.median(np.abs(quiet), axis=-1, keepdims=True)
    relative = bb / np.maximum(gain, max(1e-7, .04*np.median(gain)))
    widths = (128, 256)
    result = []
    for width in widths:
        # Each active window starts >=250 ms after GO. The longer reference
        # window would not fit before the cue; use a common stationary floor
        # estimated within the response for that resolution.
        sequence = relative[:, 500:1440]
        slices = sliding_window_view(sequence, width, axis=-1)[:, ::16, :]
        window = np.hanning(width)
        local = (slices * window).sum(axis=-1, keepdims=True) / window.sum()
        spectrum = np.fft.fft((slices-local)*window, axis=-1) / window.sum()
        freq = np.fft.fftfreq(width, 1/500.)
        band_traces = []
        for lo, hi in ((1,5),(5,11),(11,22),(22,39),(50,85)):
            for sign in (1,-1):
                power = np.sum(np.abs(spectrum[:,:,(sign*freq>=lo)&(sign*freq<hi)])**2,axis=-1)
                band_traces.append(np.median(np.log(power+1e-13), axis=0))
        traces=np.asarray(band_traces)
        for idx in range(0,len(traces),2):
            a,b=traces[idx:idx+2]
            energy=np.logaddexp(a,b)
            direction=np.tanh((a-b)*.5)
            for seq in (energy, direction):
                result.extend(np.quantile(seq,[.1,.5,.9]))
                result.extend(chunk.mean() for chunk in np.array_split(seq,5))
        # Relative band levels distinguish slow displacements and fast changes,
        # even when all carriers are weaker on one laptop.
        levels=np.logaddexp(traces[::2],traces[1::2])
        result.extend(np.mean(levels-levels[:1],axis=1))
    # Coherent motion modulates multiple tones at once. Principal energy
    # fractions and lag coherence are invariant to fixed per-tone phase rotations.
    smooth=gaussian_filter1d(relative, sigma=5, axis=1)
    delta=smooth[:,15:]-smooth[:,:-15]
    for part in np.array_split(delta[:,510:1390],6,axis=1):
        part=part-part.mean(axis=1,keepdims=True)
        norm=np.sqrt(np.mean(np.abs(part)**2,axis=1,keepdims=True))
        unit=part/np.maximum(norm,1e-7)
        cov=(unit@unit.conj().T)/unit.shape[1]
        eigen=np.linalg.eigvalsh(cov).real[::-1]
        result.extend(eigen[:4] / max(eigen.sum(),1e-8))
        for gap in (1,2,4):
            result.append(np.mean(np.abs(np.diag(cov,k=gap))))
        for lag in (5,15,35):
            corr=(unit[:,lag:]*unit[:,:-lag].conj()).mean(axis=1)
            result.extend((np.median(corr.real),np.median(np.abs(corr.imag))))
    return np.asarray(result,dtype=np.float32)


def classifier(name):
    if name == 'hist':
        return HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=9,
                    learning_rate=.09, l2_regularization=4., max_features=.45,
                    max_bins=48, early_stopping=False, random_state=396)
    c={'spatial2':2., 'spatial8':8.}[name]
    return make_pipeline(RobustScaler(quantile_range=(10,90)),
                         SVC(C=c, probability=True, random_state=396))
