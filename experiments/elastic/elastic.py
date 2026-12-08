"""Speaker-independent elastic comparison of ultrasonic Doppler and trajectory sequences."""
from pathlib import Path
import ctypes

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax

LABELS = ('BACK','BANANA','GO','STOP','REST','CHEWING','YAWNING','TALKING')
FRAMES = 24
HERE = Path(__file__).resolve().parent


def product(left, right):
    # Accelerate may emit stale FP flags during finite matrix products.
    with np.errstate(over='ignore',under='ignore',invalid='ignore',divide='ignore'):
        result = left @ right
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite matrix product')
    return result


def temporal_sample(x, start, hop):
    """Match the Doppler/trajectory frame centers in seconds."""
    target = (np.linspace(.99,2.82,FRAMES)-start)/hop
    index = np.floor(target).astype(int)
    frac = target-index
    a = np.take(x,np.clip(index,0,x.shape[-1]-1),axis=-1)
    b = np.take(x,np.clip(index+1,0,x.shape[-1]-1),axis=-1)
    return a + (b-a)*frac.astype('f4')


def standard(z,floor):
    return (z-z.mean(-1,keepdims=True)) / (floor+z.std(-1,keepdims=True))


def representation(image, direction):
    """Two complementary sets of 16-dimensional frame descriptors from each input."""
    a = temporal_sample(gaussian_filter1d(image,.9,axis=-1),.99,.05)
    t = temporal_sample(gaussian_filter1d(direction,.95,axis=-1),.94,.04)
    def grouped(z):
        return np.stack([z[:,s:e].mean(1) for s,e in ((0,2),(2,5),(5,8),(8,12))],1)
    median, absolute = grouped((a[:,0]+a[:,1])*.5), grouped((a[:,2]+a[:,3])*.5)
    asym = grouped(a[:,0]-a[:,1])
    high = grouped((a[:,4]+a[:,5])*.5)-median
    cent = median-median.mean(axis=1,keepdims=True)
    spec = np.concatenate([.80*median, standard(median,.55), .55*asym,
                           .30*(absolute+12.)+.24*high+.50*cent],axis=1)
    # Displacement, short, medium, and long lag speed use four retained pairs.
    rel = t[:,[1,5,9,13]]
    amp = t[:,[0,4,8,12]]+3.5
    curvature = t[:,[32,35,38,41]]
    # Four bands of echo amplitude capture the relative distribution of movement rates.
    bands = t[:,[17,21,25,29]]
    motion = np.concatenate([.85*rel+.25*amp, standard(amp,.25),
                             .6*bands, 1.25*curvature],axis=1)
    return np.ascontiguousarray(np.clip(np.stack((spec,motion),axis=1),-6.,6.).transpose(0,1,3,2),dtype='f4')


def from_baseband(bb):
    from echospeak.image_cnn import features as image
    from echospeak.temporal_cnn import features as temporal
    return representation(image(bb),temporal(bb,directional=True))


def portable_distance(x, support, radius):
    """Vectorized, compiler-free exact inference, comparing one clip with its support set."""
    out = np.empty((len(x),len(support)),dtype=np.float32)
    n = x.shape[1]
    for i, sample in enumerate(x):
        prev=np.full((len(support),n+1),np.inf,dtype='f4')
        prev[:,0]=0.
        curr=np.empty_like(prev)
        for t in range(1,n+1):
            curr.fill(np.inf)
            first=max(1,t-radius)
            last=min(n,t+radius)
            cost = ((support[:,first-1:last]-sample[t-1])**2).mean(-1)
            for s in range(first,last+1):
                d=cost[:,s-first]
                curr[:,s]=np.minimum(prev[:,s-1]+d,np.minimum(prev[:,s],curr[:,s-1])+.5*d+.020)
            prev,curr=curr,prev
        out[i]=prev[:,-1]/n
    return out


def distance(x,support,radius,compiled=None,symmetric=False):
    x=np.ascontiguousarray(x,dtype='f4')
    support=np.ascontiguousarray(support,dtype='f4')
    if compiled is None:
        return portable_distance(x,support,radius)
    lib=ctypes.CDLL(str(Path(compiled).resolve()))
    fn=lib.alignment
    ptr=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    integer=ctypes.c_int
    fn.argtypes=[ptr,integer,ptr,integer,integer,integer,integer,integer,ptr]
    fn.restype=None
    out=np.empty((len(x),len(support)),dtype='f4')
    fn(x,len(x),support,len(support),x.shape[1],x.shape[2],radius,int(symmetric),out)
    return out


def rbf(dist, median, gamma):
    return np.exp((-gamma/median)*dist)


def predict_representation(x, checkpoint, compiled=None):
    radius=checkpoint['radius']
    ds=sum(w*distance(x[:,s],checkpoint['support'][:,s],radius,compiled)
           for s,w in enumerate(checkpoint['views']) if w)
    k=rbf(ds,checkpoint['median'],checkpoint['gamma'])
    return softmax(6*product(k,checkpoint['alpha']),axis=-1).astype('f4')


def predict_baseband(bb, checkpoint):
    return predict_representation(from_baseband(bb),checkpoint)
