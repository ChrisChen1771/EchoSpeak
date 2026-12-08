"""Echo-path recurrence: how often a mouth shape returns during a word.

Pairwise distances between complex echo vectors preserve returns to earlier
shapes without requiring participants' carrier phases or delays to match.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

from .doppler_summary import motion_features


def features(bb):
    sampled=gaussian_filter1d(bb, sigma=8, axis=1)[:,::5]
    baseline=sampled[:,12:55]
    gain=np.median(np.abs(baseline),axis=1)
    unit=sampled/np.maximum(gain,max(1e-7,np.median(gain)*.03))[:,None]
    drift=np.median(np.angle(unit[:,13:54]*unit[:,12:53].conj()),axis=1)
    unit*=np.exp(-1j*drift[:,None]*np.arange(unit.shape[1]))
    base=unit[:,12:55]
    ref=np.median(base.real,axis=1)+1j*np.median(base.imag,axis=1)
    noise=np.maximum(np.median(np.abs(base-ref[:,None]),axis=1),1e-5)
    # Sixteen successive positions beginning 0.32 s after GO. Each block
    # averages enough samples to suppress stationary electronic sidebands.
    path=unit[:,107:283].reshape(8,16,11).mean(axis=2)
    d=np.abs(path[:,:,None]-path[:,None,:])
    robust=np.median(np.log1p(d/noise[:,None,None]),axis=0)
    amplitude=np.median(d,axis=0)
    shape=amplitude/max(np.quantile(amplitude,.9),1e-6)
    tri=np.triu_indices(16,k=1)
    # Preserve only one triangle of the symmetric self-similarity maps.
    parts=[robust[tri],shape[tri]]
    returns=np.abs(path-ref[:,None])
    parts.extend([np.median(np.log1p(returns/noise[:,None]),axis=0),
                  np.median(returns,axis=0)/max(np.median(returns),1e-6)])
    return np.concatenate([motion_features(bb),*parts]).astype(np.float32)


def classifier(name):
    # Standardize blocks separately, then apply equal total influence to the
    # spectral summaries and both recurrence maps combined.
    from sklearn.compose import ColumnTransformer
    weight={'return25':.5,'return50':1.,'return100':2.}[name]
    groups=ColumnTransformer([
        ('spectrum',RobustScaler(quantile_range=(10,90)),list(range(94))),
        ('recurrence',RobustScaler(quantile_range=(10,90)),list(range(94,366))),
    ],transformer_weights={'spectrum':1.,'recurrence':weight*np.sqrt(94/272)})
    return make_pipeline(groups,SVC(C=3,probability=True,random_state=19))
