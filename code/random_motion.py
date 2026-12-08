"""Multiscale random temporal convolutions on motion features, with independently fitted kernel ridge heads."""
from functools import lru_cache

import numpy as np
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax
import torch
from torch.nn import functional as F

SEED = 39681
LABELS = ('BACK','MENU','BANANA','GO','OKAY','STOP','NEXT','APPLE','REST','CHEWING','YAWNING','TALKING')
ANCHORS = ((0,2,3,5),(1,4,6,7),(0,2,3,4,5),(1,2,3,5,7))
CONTROLS = (8,9,10,11)


def traces(image,directional):
    """Per-recording scaling and temporal smoothing use only that input."""
    n=len(image)
    a=image.reshape(n,-1,image.shape[-1])
    b=directional
    a=gaussian_filter1d(a,.72,axis=-1)
    b=gaussian_filter1d(b,.72,axis=-1)
    aligned=F.interpolate(torch.from_numpy(a),size=b.shape[-1],mode='linear',align_corners=True).numpy()
    z=np.concatenate([aligned,b],axis=1)
    center=z.mean(axis=2,keepdims=True)
    scale=z.std(axis=2,keepdims=True)
    # Retain both soft amplitude and normalized temporal shape, suppressing
    # unstable high-frequency variation when the probe sees very little motion.
    floor=np.full(z.shape[1],.46,dtype=np.float32)
    floor[96+32:]=.16
    shape=(z-center)/(scale+floor[None,:,None])
    return np.clip(shape,-4,4).astype(np.float32), z


def unit_rows(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-7)


@lru_cache(maxsize=4)
def filter_banks(channels):
    rng=np.random.default_rng(SEED)
    filters=[]
    for width,dilation in ((3,1),(5,1),(7,2),(9,3)):
        count=144
        weights=np.zeros((count,channels,width),np.float32)
        for i in range(count):
            group = np.arange(96) if i%3==0 else (np.arange(96,channels) if i%3==1 else np.arange(channels))
            cols=rng.choice(group,size=min(12,len(group)),replace=False)
            w=rng.normal(size=(len(cols),width))
            if i%4!=0:
                w-=w.mean(axis=1,keepdims=True)
            weights[i,cols]=w/np.sqrt(np.square(w).sum())
        filters.append((width,dilation,torch.from_numpy(weights)))
    return filters


def convolve(shape):
    """Time-local positive-response and peak pooling over fixed sparse filters."""
    shape=torch.as_tensor(shape)
    blocks=[]
    for width,dilation,w in filter_banks(shape.shape[1]):
        pad=width//2*dilation
        parts=[]
        for batch in shape.split(64):
            z=F.conv1d(F.pad(batch,(pad,pad),mode='replicate'),w,dilation=dilation)
            sm=F.avg_pool1d(z,3,stride=1,padding=1,count_include_pad=False)
            vals=[]
            for bins in (1,3,6):
                vals.extend([F.adaptive_avg_pool1d(torch.relu(z),bins),
                             F.adaptive_avg_pool1d(torch.relu(-z),bins),
                             F.adaptive_max_pool1d(sm,bins),
                             F.adaptive_avg_pool1d((z>.28).float(),bins)])
            parts.append(torch.cat([v.flatten(1) for v in vals],dim=1).numpy())
        blocks.append(unit_rows(np.concatenate(parts)))
    return np.concatenate(blocks,axis=1)/np.sqrt(np.float32(len(blocks)))


def time_blocks(raw):
    """Mean, scale and temporal contrasts on absolute and relative feature tracks."""
    blocks=[]
    for subset in (raw[:,:24],raw[:,24:48],raw[:,48:72],raw[:,72:96],raw[:,96:128],raw[:,128:]):
        mean=subset.mean(-1,keepdims=True)
        center=(subset-mean)/(subset.std(-1,keepdims=True)+.4)
        # Bound absolute levels in physical feature space, independently per clip.
        for arr in (np.tanh(subset/3),center):
            sub=torch.from_numpy(arr)
            stats=[F.adaptive_avg_pool1d(sub,b).flatten(1).numpy() for b in (1,3,7)]
            blocks.append(unit_rows(np.concatenate(stats,axis=1)))
    return np.concatenate(blocks,axis=1)/np.sqrt(np.float32(len(blocks)))


def descriptors(image,directional):
    shape,raw=traces(image,directional)
    return convolve(shape),time_blocks(raw)


def product(a,b):
    # Apple Accelerate may leave overflow flags set after a finite BLAS call.
    # Check the actual outputs before using the dot products.
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        result=a@b
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite motion-feature dot product")
    return result


def similarities(left,right):
    return [np.clip(product(a,b.T),-1,1) for a,b in zip(left,right)]


def kernel(sim,recipe):
    # RBF of cosine distance and two independently normalized feature banks.
    scale,alpha,view=recipe
    return (view*np.exp((sim[0]-1)*scale)+(1-view)*np.exp((sim[1]-1)*scale)).astype(np.float64)


def fit_head(gram, train, y, ix, alpha, users=None, equal_speakers=False):
    """Fit a centered multiclass ridge system on only the supplied vocabulary."""
    k=gram[np.ix_(train,train)].copy()
    labels=np.searchsorted(ix,y[train])
    Y=np.eye(len(ix))[labels]
    mean=k.mean(axis=0)
    k-=mean[None,:];k-=mean[:,None];k+=mean.mean()
    penalty=np.full(len(train),alpha)
    if equal_speakers:
        _,inverses,counts=np.unique(users[train],return_inverse=True,return_counts=True)
        penalty*=counts[inverses]/(len(train)/len(counts))
    k.flat[::len(k)+1]+=penalty
    coeff=solve(k,Y-Y.mean(0),assume_a='pos',check_finite=False)
    # Scores can now be inferred from uncentered train/test cross-kernels.
    return coeff,Y.mean(0)-product(mean,coeff)+mean.mean()*coeff.sum(0)


def infer_head(gram, train, val, head):
    coef,bias=head
    cross=gram[np.ix_(val,train)]
    return product(cross,coef)-cross.mean(1,keepdims=True)*coef.sum(0)+bias


def evaluate_dev(k,y,users,folds,ix,alpha,equal_speakers):
    ix=np.asarray(ix)
    p=np.empty((len(y),len(ix)))
    keep=np.isin(y,ix)
    for fold in range(4):
        tr=np.flatnonzero(keep & (folds!=fold))
        va=np.flatnonzero(folds==fold)
        head=fit_head(k,tr,y,ix,alpha,users,equal_speakers)
        p[va]=infer_head(k,tr,va,head)
    return softmax(p*6.,axis=1)


def metrics(p,y,users,ix):
    ix=np.asarray(ix)
    correct=ix[p.argmax(1)]==y
    keep=np.isin(y,ix)
    word=keep & (y<8)
    def calc(which):
        return float(np.mean([correct[which & (users==u)].mean() for u in np.unique(users)]))
    return calc(word),calc(keep)
