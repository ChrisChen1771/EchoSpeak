"""Adaptive spatial filtering across the eight complex carriers of each individual clip."""
import numpy as np
from scipy import fft, ndimage, signal
from carrier import pack, tile, unit_time, predict_features


def safe_cov(x):
    with np.errstate(all='ignore'):
        result=(x@x.conj().transpose(0,2,1))/x.shape[-1]
    if not np.isfinite(result).all():
        raise ValueError('Non-finite carrier covariance')
    return result


def subspaces(h):
    # Generalized-eigenvalue spatial filter emphasizes motion directions above
    # the pre-cue noise covariance; shrinkage stabilizes quiet probe channels.
    low=signal.resample_poly(h,1,5,axis=-1)
    low=signal.sosfiltfilt(signal.butter(2,[1.3,34.],fs=100,btype='bandpass',output='sos'),low,axis=-1)
    ref=safe_cov(low[...,11:59])
    ev,vec=np.linalg.eigh(ref)
    floor=.13*ev.mean(axis=-1,keepdims=True)+.06*ev[:,-1:]+1e-11
    whiten=(vec*(1/np.sqrt(np.maximum(ev,0)+floor))[:,None,:]).conj().transpose(0,2,1)
    white=whiten@low[...,96:284]
    energy,vec2=np.linalg.eigh(safe_cov(white))
    beam=vec2[:,:,::-1].conj().transpose(0,2,1)@whiten
    with np.errstate(all='ignore'):
        traces=beam@h
    if not np.isfinite(traces).all():
        raise ValueError('Non-finite filtered traces')
    return traces,energy[:,::-1]


def features_batch(h):
    s,e=subspaces(h)
    s=s[:,:5]
    parts=[[],[],[]]
    for size in (96,192):
        before=np.arange(125,259,16)
        after=np.arange(519,1399,18)
        centers=np.r_[before,after]
        frame=np.lib.stride_tricks.sliding_window_view(s,size,axis=-1)[:,:,centers-size//2,:]
        win=signal.windows.hann(size,sym=False).astype('f4')
        spec=np.abs(fft.fft((frame-(frame*win).sum(-1,keepdims=True)/win.sum())*win,axis=-1)/win.sum())**2
        hz=fft.fftfreq(size,1/500)
        bands=((1,7),(7,13),(13,22),(22,38),(38,62))
        band=np.stack([spec[..., (sign*hz>=lo)&(sign*hz<hi)].mean(-1)
                       for sign in (1,-1) for lo,hi in bands],axis=2)
        # Two most motion-dominant components kept separately; the remaining
        # components and differences characterize distributed or incoherent motion.
        base=np.mean(band[...,:len(before)],axis=-1,keepdims=True)
        noise=np.maximum(1e-8,.03*np.median(base,axis=(1,2),keepdims=True))
        x=np.log(band[...,len(before):]+noise)-np.log(base+noise)
        amp=(x[:,:,:5]+x[:,:,5:])*.5
        direction=(x[:,:,:5]-x[:,:,5:])*.5
        for seq,w,scale in [(amp[:,:2],1.,2.2),
                            (amp[:,2:].mean(1),.62,2.2),
                            (direction[:,:2],.68,1.2),
                            (amp[:,0]-amp[:,1:3].mean(1),.45,1.7)]:
            parts[0].extend([(w,tile(seq,10)/scale),(.8*w,tile(unit_time(seq),12))])
        amp=np.mean(amp[:,:2],axis=1)
        dirs=direction[:,:2].mean(1)
        o=np.stack([np.quantile(amp,q,axis=2) for q in (.13,.5,.85)],axis=2)
        parts[1].extend([(1.,o/2.2),(.6,np.log1p(np.maximum(e,0.))/2)])
        for sig in (1.,2.5,5.):
            for seq,w in [(amp,1.),(dirs,.5)]:
                g=ndimage.gaussian_filter1d(seq,sig,order=1,axis=-1)*sig
                parts[1].extend([(w,tile(np.abs(g),7)),(.7*w,tile(g,9))])
        # A within-clip normalized saliency axis handles variation in the onset
        # and speed of motions while retaining the absolute position separately.
        sal=ndimage.gaussian_filter1d(amp.mean(axis=1),1.5,axis=-1)
        sal=(sal-np.quantile(sal,.18,axis=-1,keepdims=True)).clip(0,15)
        sal=.16+sal/np.maximum(.5,sal.mean(axis=-1,keepdims=True))
        c=(np.cumsum(sal,axis=-1)-.5*sal)/sal.sum(axis=1,keepdims=True)
        levels=np.linspace(.02,.98,24)
        pos=np.stack([np.interp(levels,row,np.arange(len(row))) for row in c])
        parts[2].append((.7,(pos/(sal.shape[-1]-1)-levels)*5.))
        for seq,w,scale in [(amp,1.,2.2),(unit_time(amp),.8,1.),(dirs,.5,1.4)]:
            interp=np.stack([[np.interp(row,np.arange(len(trace)),trace) for trace in xx]
                             for row,xx in zip(pos,seq)])
            parts[2].append((w,tile(interp,9)/scale))
    return [pack(x) for x in parts]


def describe(batch):
    group=[[] for _ in range(3)]
    for i in range(0,len(batch),24):
        h=np.asarray(batch[i:i+24])
        amp=np.median(abs(h[...,60:290]),axis=-1,keepdims=True)
        h=h/np.maximum(amp,np.maximum(1e-7,.03*np.median(amp,axis=1,keepdims=True)))
        for a,b in zip(group,features_batch(h)):
            a.append(b)
    return tuple(np.concatenate(a) for a in group)


def predict_windows(bb,checkpoint):
    return predict_features(describe(bb),checkpoint)
