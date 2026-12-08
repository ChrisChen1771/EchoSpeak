"""Carrier-resolved motion representation for a cued 3 s EchoSpeak recording."""
import numpy as np
from scipy import fft, linalg, ndimage, signal
from scipy.special import softmax

LABELS = ('BACK','BANANA','GO','STOP','REST','CHEWING','YAWNING','TALKING')
# FFT windows never touch the GO beep (.75 to .83 s).
PRE_CENTERS = np.arange(136, 245, 14)
POST_CENTERS = np.arange(530, 1375, 20)


def tile(x, n):
    return np.stack([a.mean(axis=-1) for a in np.array_split(x,n,axis=-1)],axis=-1)


def unit_time(x, floor=.5):
    return (x-x.mean(axis=-1,keepdims=True))/np.maximum(floor,x.std(axis=-1,keepdims=True))


def pack(parts):
    vectors=[]
    for w,x in parts:
        x=np.nan_to_num(x, posinf=7., neginf=-7.).astype('f4').reshape(len(x),-1).clip(-7,7)
        vectors.append(x*(w/(np.sqrt(x.shape[1])*np.sqrt(sum(w*w for w,_ in parts)))))
    return np.ascontiguousarray(np.concatenate(vectors,axis=1),dtype='f4')


def collect_spectra(h):
    groups=[[] for _ in range(3)]
    for size in (96,192):
        # Separately frequency-resolve the approaching and receding echo.
        centers=np.r_[PRE_CENTERS,POST_CENTERS]
        frames=np.lib.stride_tricks.sliding_window_view(h,size,axis=-1)[:,:,centers-size//2,:]
        window=signal.windows.hann(size,sym=False).astype('f4')
        local_mean=(frames*window).sum(-1,keepdims=True)/window.sum()
        spec=np.abs(fft.fft((frames-local_mean)*window,axis=-1)/window.sum())**2
        bands=((1,8),(8,16),(16,30),(30,49),(49,77))
        hz=fft.fftfreq(size,1/500)
        power=np.stack([spec[..., (s*hz>=lo)&(s*hz<hi)].mean(-1)
                        for s in (1,-1) for lo,hi in bands],axis=2)
        base=np.median(power[...,:len(PRE_CENTERS)],axis=-1,keepdims=True)
        noise=np.maximum(2e-10,.015*np.median(base,axis=(1,2),keepdims=True))
        logp=np.log(power[...,len(PRE_CENTERS):]+noise)
        rel=(logp-np.log(base+noise)).clip(-8,12)
        pos,neg=np.split(rel,2,axis=2)
        amp=(pos+neg)*.5
        direction=(pos-neg)*.5
        # A persistent carrier identity may help for phase-cancelled or weak tones.
        # Also include bandwise differences between the upper and lower four probes.
        for x,w,scale in ((amp,1.,1.8),(direction,.6,1.25),(unit_time(amp),.65,1.)):
            groups[0].extend([(w,tile(x,9)/scale),
                              (.5*w,tile(x[:,:4].mean(1)-x[:,4:].mean(1),9)/scale)])
        med=np.median(amp,axis=1)
        q=np.quantile(amp,[.15,.85],axis=1)
        groups[1].extend([(1.,tile(med,12)/1.8),(.8,tile(unit_time(med),12)),
                          (.55,tile(q[1]-q[0]-2,8)/1.3),
                          (.65,tile(np.median(direction,axis=1),10)),
                          (.55,tile(np.mean(np.abs(direction),axis=1)-1.,8)),
                          (.5,tile(np.diff(med,axis=-1),8)),
                          (.6,tile(np.median(logp,axis=1)+12.,8)/2)])
        # Modulations of each observed envelope characterize fast and slow gestures.
        series=np.concatenate((med,np.median(direction,axis=1)),axis=1)
        for sigma in (1.,2.,4.):
            g=ndimage.gaussian_filter1d(series,sigma,order=1,axis=-1)*sigma
            groups[2].extend([(.7,tile(np.abs(g),7)),(.65,tile(g,9))])
        groups[2].extend([(.8,tile(med-med.mean(1,keepdims=True),8)),
                          (.65,tile(unit_time(med),10))])
    return [pack(part) for part in groups]


def covariance(h):
    """Eigenvalues of local dynamic cross-carrier covariance, plus lagged coherence."""
    blocks=[]
    z=signal.resample_poly(h,1,5,axis=-1)
    centers=np.r_[np.arange(25,53,5),np.arange(101,278,5)]
    for low,high in ((1.5,7),(7,20),(20,38)):
        sos=signal.butter(3,[low,high],btype='bandpass',fs=100,output='sos')
        b=signal.sosfiltfilt(sos,z,axis=-1).astype('c8')
        local=np.lib.stride_tricks.sliding_window_view(b,19,axis=-1)[:,:,centers-9,:]
        local=np.moveaxis(local,1,2)
        norm=np.sqrt(np.maximum(1e-13,np.mean(abs(local)**2,axis=-1,keepdims=True)))
        unit=local/norm
        c=unit @ np.swapaxes(unit.conj(),-1,-2)/unit.shape[-1]
        eig=np.linalg.eigvalsh(c).clip(0,8)
        pair=np.abs(c[...,np.triu_indices(8,1)[0],np.triu_indices(8,1)[1]])
        e=2.*np.stack([eig[...,-1]/3,eig[...,-2]/2,eig[...,-3],
                        pair.mean(-1),pair.std(-1),np.quantile(pair,.85,axis=-1)],axis=1)
        p=2*np.log(norm[...,0]+1e-7).transpose(0,2,1)
        split=6
        for seq,w,scale in ((e,1.,.6),(p,.85,2.)):
            delta=seq[...,split:]-np.median(seq[...,:split],axis=-1,keepdims=True)
            blocks.extend([(w,tile(delta,9)/scale),(.6*w,tile(unit_time(delta,scale/2.),10))])
        # Cross-carrier complex coherences may have arbitrary fixed phases.
        # Their changes over time are meaningful even in the presence of this rotation.
        ref=c[:,:split].mean(axis=1,keepdims=True)
        consistency=np.abs(c[:,split:]-ref)
        acc=np.stack([np.diagonal(consistency,offset=i,axis1=-2,axis2=-1).mean(-1)
                      for i in (1,2,3,4)],axis=1)
        blocks.append((.8,tile(acc,9)))
    return pack(blocks)


def describe(bb):
    h=np.asarray(bb)
    if h.ndim!=3 or h.shape[1:]!=(8,1500) or not np.iscomplexobj(h):
        raise ValueError('Expected complex baseband [batch,8,1500] at 500 Hz')
    pieces=[[] for _ in range(4)]
    for i in range(0,len(h),24):
        z=h[i:i+24]
        gain=np.median(np.abs(z[...,60:295]),axis=-1,keepdims=True)
        z=z/np.maximum(gain,np.maximum(1e-7,.03*np.median(gain,axis=1,keepdims=True)))
        parts=collect_spectra(z)+[covariance(z)]
        for dest,part in zip(pieces,parts):
            dest.append(part)
    return tuple(np.concatenate(p,axis=0) for p in pieces)


def distances(parts, refs):
    out=[]
    for x,z in zip(parts,refs):
        with np.errstate(all='ignore'):
            d=np.sum(x*x,axis=1)[:,None]+np.sum(z*z,axis=1)[None,:]-2.*(x@z.T)
        if not np.isfinite(d).all():
            raise ValueError('Non-finite kernel distances')
        out.append(np.maximum(0.,d))
    return out


def fit(K, ids, y, reg):
    a=np.asfortranarray(K[np.ix_(ids,ids)],dtype='f8')
    a.flat[::len(a)+1]+=reg
    # Center the kernel and targets to leave the intercept unregularized.
    targets=np.eye(8)[y[ids]]
    ones=np.ones((len(ids),1))
    sol=linalg.cho_solve(linalg.cho_factor(a,lower=True,check_finite=False,overwrite_a=True),
                         np.column_stack((targets,ones)),check_finite=False)
    bias=sol[:,:8].sum(0)/sol[:,-1].sum()
    alpha=(sol[:,:8]-sol[:,8:9]*bias).astype('f4')
    return alpha,bias.astype('f4')


def score(K,alpha,bias):
    with np.errstate(all='ignore'):
        raw=K@alpha+bias
    return softmax(6.*raw,axis=-1).astype('f4')


def predict_windows(bb,checkpoint):
    return predict_features(describe(bb),checkpoint)


def predict_features(parts, checkpoint):
    d=distances(parts,checkpoint['refs'])
    weights=checkpoint['weights']
    k=np.exp(-checkpoint['gamma']*sum(w*z for w,z in zip(weights,d)))
    return score(k,checkpoint['alpha'],checkpoint['bias'])
