"""Align Doppler trajectories to class templates learned only on training speakers."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax
from elastic import product, representation, temporal_sample, standard


def body_features(image,direction):
    sm=temporal_sample(gaussian_filter1d(image,.85,axis=-1),.99,.05)
    di=temporal_sample(gaussian_filter1d(direction,.9,axis=-1),.94,.04)
    rel=(sm[:,0]+sm[:,1])*.5
    high=(sm[:,4]+sm[:,5])*.5
    amp=di[:,::2][:,:16]
    z=np.concatenate((rel*.8, (sm[:,0]-sm[:,1])*.55, (sm[:,2]+sm[:,3]+24.)*.24,
                      .7*standard(rel,.45), (rel-rel.mean(1,keepdims=True))*.65, (high-rel)*.55,
                      .85*di[:,1:32:2], .6*(amp+3.5),.75*standard(amp,.28),di[:,32:]*1.25),1)
    return np.ascontiguousarray(np.clip(z,-5.,5.).transpose(0,2,1))


def path_features(image,direction):
    z=representation(image,direction)
    return np.ascontiguousarray(z.transpose(0,2,1,3).reshape(len(z),24,32))


def align(x,template,radius):
    """Map every template time to an interpolable frame in each query, using DTW."""
    n,l,_=x.shape
    steps=np.zeros((n,l,l),dtype='i1')
    prev=np.full((n,l+1),1e10,dtype='f4')
    prev[:,0]=0.
    each=np.arange(n)
    for t in range(1,l+1):
        curr=np.full_like(prev,1e10)
        for s in range(max(1,t-radius),min(l,t+radius)+1):
            d=np.mean((x[:,s-1]-template[t-1])**2,axis=1)
            costs=np.stack((prev[:,s-1]+d,prev[:,s]+.5*d+.035,curr[:,s-1]+.5*d+.035),axis=1)
            move=costs.argmin(1)
            steps[:,t-1,s-1]=move
            curr[:,s]=costs[each,move]
        prev=curr
    t=np.full(n,l-1,dtype='i4')
    s=np.full(n,l-1,dtype='i4')
    count=np.zeros((n,l),dtype='f4')
    pos=np.zeros_like(count)
    while (t>=0).any():
        live=np.flatnonzero(t>=0)
        pos[live,t[live]]+=s[live]
        count[live,t[live]]+=1.
        move=steps[live,t[live],s[live]]
        t[live]-=(move!=2)
        s[live]-=(move!=1)
    assert np.min(count)>=1
    return pos/count


def sample(x,positions):
    each=np.arange(len(x))[:,None]
    a=np.maximum(0,np.minimum(positions.astype('i4'),x.shape[1]-1))
    frac=(positions-a)[...,None]
    return np.asarray(x[each,a]*(1.-frac)+x[each,np.minimum(a+1,x.shape[1]-1)]*frac,dtype='f4')


def mean_templates(path,y,users,support,radius):
    templates=[]
    for label in range(8):
        selected=support[y[support]==label]
        names=users[selected]
        vals=path[selected]
        def mean_speakers(a):
            return np.mean([np.mean(a[names==u],axis=0) for u in np.unique(names)],axis=0)
        mx=mean_speakers(vals)
        # Barycenter update with equal speaker contribution.
        for _ in range(2):
            positions=align(vals,mx,radius)
            mx=mean_speakers(sample(vals,positions))
        templates.append(mx)
    return np.array(templates)


def pool(x,n):
    return np.stack([x[:,i].mean(1) for i in np.array_split(np.arange(x.shape[1]),n)],axis=1).reshape(len(x),-1)


def block(path,body,mx,radius,shrink=.8):
    positions=align(path,mx,radius)
    clock=np.arange(path.shape[1])[None,:]
    body=sample(body,shrink*positions+(1.-shrink)*clock)
    level=pool(body,8)
    derivative=pool(np.diff(body,axis=1),8)
    energy=pool(np.abs(np.diff(body,axis=1)),4)
    timing=(positions-clock)/radius
    return np.concatenate([level,.75*derivative,.55*energy,2.5*timing],axis=1).astype('f4')


def build(path,body,templates,radius,support,state=None):
    train=state is None
    nref=len(support) if train else len(state[0]['ref'])
    k=np.zeros((len(path),nref),dtype='f4')
    diag=np.zeros(len(path),dtype='f4')
    saved=[]
    for i,mx in enumerate(templates):
        z=block(path,body,mx,radius)
        if train:
            mu=z[support].mean(0)
            scale=z[support].std(0)+.23
        else:
            mu,scale=state[i]['mu'],state[i]['scale']
        z=np.clip((z-mu)/scale,-4.,4.)
        ref=z[support] if train else state[i]['ref']
        k+=product(z,ref.T)/(len(templates)*z.shape[1])
        diag+=(z*z).mean(1)/len(templates)
        if train:
            saved.append(dict(mu=mu,scale=scale,ref=ref))
    return k,diag,saved


def kernel(k,d,ds,gamma):
    dsq=np.maximum(d[:,None]+ds[None,:]-2.*k,0.)
    return np.exp(-gamma*dsq)


def predict_baseband(bb,checkpoint):
    from echospeak.image_cnn import features as image
    from echospeak.temporal_cnn import features as temporal
    return predict_arrays(image(bb),temporal(bb,directional=True),checkpoint)


def predict_arrays(img,di,m):
    path=path_features(img,di)
    body=body_features(img,di)
    k,d,_=build(path,body,m['templates'],m['radius'],None,m['state'])
    gram=kernel(k,d,m['diagonal'],m['gamma'])
    return softmax(6*product(gram,m['alpha']),axis=-1).astype('f4')
