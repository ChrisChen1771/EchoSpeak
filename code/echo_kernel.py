"""Compact vocabulary kernel ridge over fixed, per-clip Doppler and trajectory descriptors.

No speaker, session, filename or label is used by the feature extractor. The transformed
training kernel averages the RKHS embeddings of centered, early/fast and late/slow
training views. Each inference clip is represented by its untouched observed view.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import linalg, ndimage
from scipy.special import softmax

WORDS = ('BACK','MENU','BANANA','GO','OKAY','STOP','NEXT','APPLE')
CONTROLS = ('REST','CHEWING','YAWNING','TALKING')
LABELS = WORDS + CONTROLS
PILOTS = (('BACK','BANANA','GO','STOP'),('MENU','OKAY','NEXT','APPLE'),
          ('BACK','BANANA','GO','OKAY','STOP'),('MENU','BANANA','GO','STOP','APPLE'))
TRANSFORMS = ((1.,0.),(.92,-.042),(1.08,.042))
WEIGHTS = {'image': (1.,0.,0.),'both':(.52,.48,0.),'aligned':(.38,.32,.30),
           'timed':(.15,.15,.70),'motion':(.25,.75,0.)}


def interpolate(x, positions):
    positions = np.clip(positions, 0., x.shape[-1]-1)
    left = np.floor(positions).astype(int)
    weight = (positions-left).astype('f4')
    if left.ndim == 2:
        expand = (len(x),)+(1,)*(x.ndim-2)+(left.shape[-1],)
        left = left.reshape(expand)
        weight = weight.reshape(expand)
    else:
        return x[...,left]*(1-weight) + x[...,np.minimum(left+1,x.shape[-1]-1)]*weight
    return (np.take_along_axis(x,left,axis=-1)*(1.-weight)
            + np.take_along_axis(x,np.minimum(left+1,x.shape[-1]-1),axis=-1)*weight)


def adjust(x, transform):
    scale, shift = transform
    if scale==1. and shift==0.:
        return x
    n=x.shape[-1]
    t=np.linspace(0.,1.,n,dtype='f4')
    return interpolate(x,(.22+(t-.22)*scale+shift)*(n-1))


def pool(z,n):
    return np.stack([z[...,i].mean(axis=-1) for i in np.array_split(np.arange(z.shape[-1]),n)],axis=-1)


def normalized(z, floor):
    return (z-z.mean(axis=-1,keepdims=True)) / np.maximum(z.std(axis=-1,keepdims=True),floor)


def pack(groups):
    energy=sum(w*w for w,_ in groups)
    blocks=[]
    for w,x in groups:
        x=np.asarray(x,dtype='f4').reshape(len(x),-1)
        x=np.clip(x,-8.,8.)*(w/np.sqrt(x.shape[1]*energy))
        blocks.append(x.astype('f4'))
    return np.ascontiguousarray(np.concatenate(blocks,axis=1))


def describe(image, temporal, transform=(1.,0.)):
    """Each view is a unit-scaled, Euclidean feature with no training-set statistics."""
    a=adjust(image,transform)
    t=adjust(temporal,transform)
    relative=ndimage.gaussian_filter1d((a[:,0]+a[:,1])*.5,.85,axis=-1,mode='nearest')
    absolute=(a[:,2]+a[:,3])*.5
    diff=a[:,0]-a[:,1]
    high=(a[:,4]+a[:,5])*.5
    spectral=relative-relative.mean(axis=1,keepdims=True)
    rel_shape=normalized(relative,.55)
    img=pack([(1.0,pool(relative,10)/1.55),(.6,pool(absolute+12.,7)/1.8),
              (.65,pool(diff,7)/1.4),(.75,pool(rel_shape,12)),
              (.50,pool(np.abs(np.diff(relative,axis=-1)),5)/.70),(.5,pool(spectral,8)/1.35),
              (.46,pool(high-relative,6)/1.30),(.6,np.quantile(relative,[.15,.5,.82,.96],axis=-1).transpose(1,0,2)/1.55)])
    amp=t[:,:32:2]
    rel=t[:,1:32:2]
    trig=t[:,32:]
    motion=pack([(.75,pool(amp+3.5,8)/1.05),(1.,pool(rel,10)),
                 (.65,pool(normalized(amp,.24),10)),
                 (.45,pool(np.abs(np.diff(amp,axis=-1)),5)/.24),
                 (.6,pool(trig,8)/.43),(.38,pool(normalized(trig,.18),10))])
    # The activity mass is computed from one clip at a time. A cumulative-energy
    # coordinate aligns the motion itself while keeping absolute timing in other views.
    sal=np.maximum(relative.mean(axis=1)-np.quantile(relative.mean(axis=1),.18,axis=1)[:,None],0)
    sal=ndimage.gaussian_filter1d(sal,1.3,axis=-1,mode='nearest')
    sal=.22+sal/np.maximum(.5,sal.mean(axis=1,keepdims=True))
    cumulative=np.cumsum(sal,axis=-1)-.5*sal
    cumulative/=sal.sum(axis=1,keepdims=True)
    levels=np.linspace(.02,.98,32)
    frames=np.arange(sal.shape[1])
    positions=np.stack([np.interp(levels,c,frames) for c in cumulative]).astype('f4')
    timing=(positions/(sal.shape[1]-1)-levels)*5.
    align=pack([(.7,pool(interpolate(relative,positions),8)/1.55),
                (.67,pool(interpolate(rel_shape,positions),10)),
                (.55,pool(interpolate(diff,positions),7)/1.4),
                (.85,pool(interpolate(rel,positions*(t.shape[-1]-1)/(sal.shape[1]-1)),9)),
                (.47,pool(interpolate(trig,positions*(t.shape[-1]-1)/(sal.shape[1]-1)),7)/.43),
                (.75,timing)])
    return img,motion,align


def features_batch(image,temporal,transform):
    result=[[],[],[]]
    for i in range(0,len(image),64):
        for dest,block in zip(result,describe(image[i:i+64],temporal[i:i+64],transform)):
            dest.append(block)
    return tuple(np.concatenate(v) for v in result)


def distance(x,z):
    # Accelerate can leave floating-point flags set following finite SGEMM calls.
    with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
        dot = x @ z.T
    if not np.all(np.isfinite(dot)):
        raise ValueError('Nonfinite pairwise dot product')
    return np.maximum(np.sum(x*x,axis=1)[:,None]+np.sum(z*z,axis=1)[None,:]-2.*dot,0.)


def train_kernel_sum(distances, recipe):
    weights=WEIGHTS[recipe['view']]
    d=sum(w*dist for w,dist in zip(weights,distances) if w)
    return np.exp(-recipe['gamma']*d).astype('f4')


def solve(gram,y,num,reg):
    k=np.asfortranarray(gram,dtype='f8')
    k.flat[::len(k)+1]+=reg
    # All training inventories are balanced. An unpenalized class prior cancels
    # from argmax; centering targets gives more stable scores far from training data.
    targets=np.eye(num)[y]-1./num
    factor=linalg.cho_factor(k,lower=True,overwrite_a=True,check_finite=False)
    return linalg.cho_solve(factor,targets,check_finite=False).astype('f4')


def probabilities(raw):
    # Fixed softmax temperature is common to all classes; top-1 is unaffected.
    return softmax(raw*5.,axis=1).astype('f4')


def queries(source, support, recipe):
    result=None
    for reference in support:
        k=train_kernel_sum([distance(x,z) for x,z in zip(source,reference)],recipe)
        result=k if result is None else result+k
    return result/len(support)


def predict_checkpoint(bb, checkpoint):
    from echospeak.image_cnn import features as image
    from echospeak.temporal_cnn import features as directional
    x=features_batch(image(bb),directional(bb,directional=True),TRANSFORMS[0])
    with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
        raw=queries(x,checkpoint['support'],checkpoint['recipe'])@checkpoint['alpha']
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite checkpoint predictions')
    return probabilities(raw)
