"""Fold-local supervised weighting favoring label effects shared between speakers."""
import numpy as np
from scipy.special import softmax
from carrier import distances


def transforms(x,y,who,weight_power):
    center=x.mean(axis=0)
    scale=x.std(axis=0)
    scale=np.maximum(scale,np.quantile(scale,.10)+1e-7)
    z=np.clip((x-center)/scale,-5.,5.)
    sep=[]
    for u in np.unique(who):
        means=np.stack([z[(who==u)&(y==k)].mean(0) for k in range(8)])
        # Contrast class means within each participant, reducing voice/device offsets.
        words=means[:4]-means[:4].mean(0)
        broad=means-means.mean(0)
        sep.append(np.concatenate((words,broad*.7),axis=0))
    sep=np.stack(sep)
    nu=len(sep)
    cross=(sep.sum(axis=0)**2-(sep**2).sum(0))/(nu*(nu-1))
    signal=np.maximum(cross.mean(axis=0),0)
    weight=((signal+.02)/(np.mean(signal)+.02)).clip(.15,6.)**weight_power
    return center,scale,weight


def apply(x,transform):
    center,scale,w=transform
    z=np.clip((x-center)/scale,-5.,5.)*w
    norm=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-6)
    return np.ascontiguousarray(z/norm,dtype='f4')


def features(h,old):
    import subspace,carrier
    s=list(subspace.describe(h))
    c=carrier.describe(h)
    # Covariance-only model was weak; use the complementary per-carrier signals.
    c=[c[0],c[1],c[2]]
    return list(old)+s+c


def prob(k,head):
    a,b=head
    with np.errstate(all='ignore'):
        v=k@a+b
    return softmax(6.*v,axis=1).astype('f4')


def kernels(x,refs,weights,gamma):
    d=distances(x,refs)
    return np.exp(-gamma*sum(w*z for w,z in zip(weights,d)))


def predict_windows(h,checkpoint):
    from echospeak.image_cnn import features as im
    from echospeak.temporal_cnn import features as td
    from echo_kernel import features_batch
    x=features(h,features_batch(im(h),td(h,directional=True),(1.,0.)))
    xs=[apply(v,t) for v,t in zip(x,checkpoint['transforms'])]
    k=kernels(xs,checkpoint['refs'],checkpoint['weights'],checkpoint['gamma'])
    return prob(k,checkpoint['head'])
