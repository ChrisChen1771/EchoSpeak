"""Train-speaker-derived temporal shapelets and a regularized discriminative classifier."""
import numpy as np
from scipy.special import softmax
from scipy.linalg import cho_factor, cho_solve
from elastic import product, from_baseband

WINDOWS=(4,8,14)
# Each block uses a different physically interpretable subset of channels.
CHANNELS=((0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),
          (16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31))


def frame_data(x):
    return np.ascontiguousarray(x.transpose(0,2,1,3).reshape(len(x),24,32))


def window_features(x):
    """Represent windows as a mixture of absolute level, centered shape and frame differences."""
    avg=x.mean(2,keepdims=True)
    residual=x-avg
    diff=np.diff(x,axis=2)
    length=x.shape[2]
    # Normalize over time (per carrier-aggregated feature) without magnifying quiescence.
    shape=residual/(.48+np.sqrt((residual*residual).mean(axis=2,keepdims=True)))
    return np.concatenate((.8*x.reshape(*x.shape[:2],-1),
                           .8*shape.reshape(*x.shape[:2],-1),
                           .65*diff.reshape(*x.shape[:2],-1)),axis=-1)/np.sqrt(length*x.shape[-1])


def gather_windows(x,channels,size):
    z=np.take(x,channels,axis=-1)
    return np.lib.stride_tricks.sliding_window_view(z,size,axis=1).transpose(0,1,3,2)


def choose_templates(x,y,people,training):
    rng=np.random.default_rng(3962026)
    groups=[training[(people[training]==u)&(y[training]==c)] for u in np.unique(people[training]) for c in range(8)]
    blocks=[]
    for channels in CHANNELS:
        for length in WINDOWS:
            # Eight windows per training subject and class, spread over motion and response times.
            count=len(groups)*8
            index=np.concatenate([rng.choice(g,8,replace=len(g)<8) for g in groups])
            grid=rng.uniform(0,24-length+1,(len(groups),8))
            starts=np.floor(grid).astype(int).ravel()
            w=gather_windows(x[index],channels,length)[np.arange(count),starts]
            template=window_features(w[:,None]).squeeze(1)
            blocks.append({'size':length,'channels':channels,'starts':starts,'templates':template.astype('f4')})
    return blocks


def block_features(x,block):
    wsize=block['size']
    templates=block['templates']
    norms=(templates*templates).sum(1)
    splits=np.array_split(np.arange(25-wsize),3)
    out=[]
    for i in range(0,len(x),32):
        w=gather_windows(x[i:i+32],block['channels'],wsize)
        w=window_features(w).astype('f4')
        shape=w.shape[:2]
        flat=w.reshape(-1,w.shape[-1])
        d=((flat*flat).sum(1)[:,None]+norms-2*product(flat,templates.T)).reshape(*shape,-1)
        np.maximum(d,0.,out=d)
        vals=np.stack([np.sqrt(d[:,ix].min(axis=1)+.02) for ix in splits],axis=1)
        # Coarse relative clock preserves order while the local minimum tolerates timing shifts.
        out.append(np.concatenate((vals.reshape(len(w),-1),vals.min(1)),axis=1))
    return np.concatenate(out)


def normalize_kernel(g,diag_query,diag_ref,mix):
    normalized=g/(np.sqrt(np.maximum(diag_query,.02)[:,None]*np.maximum(diag_ref,.02)[None,:]))
    radial=np.exp(-np.maximum(0.,diag_query[:,None]+diag_ref[None,:]-2*g))
    return mix*normalized+(1.-mix)*radial


def build(ds,support,templates):
    gram=np.zeros((len(ds),len(support)),dtype='f4')
    diag=np.zeros(len(ds),dtype='f4')
    state=[]
    for b in templates:
        z=block_features(ds,b)
        mu=z[support].mean(0)
        scale=z[support].std(0)+.07
        z=np.clip((z-mu)/scale,-4,4)
        ref=z[support]
        gram+=product(z,ref.T)/(z.shape[1]*len(templates))
        diag+=(z*z).mean(1)/len(templates)
        state.append(dict(**b,mu=mu,scale=scale,reference=ref.astype('f4')))
    return gram,diag,state


def solve(k,y,people,reg):
    _,inverse,counts=np.unique(people,return_inverse=True,return_counts=True)
    diagreg=reg*len(counts)*counts[inverse]/len(y)
    k=np.array(k,dtype='f8',order='F')
    k.flat[::len(y)+1]+=diagreg
    target=np.eye(8)[y]-.125
    return cho_solve(cho_factor(k,lower=True,check_finite=False),target,check_finite=False).astype('f4')


def compact_model(model):
    """Fold a linear normalized-kernel head into the window features for deployment."""
    if model['mix'] != 1.:
        return model
    model=dict(model)
    weights=model.pop('alpha')/np.sqrt(np.maximum(model.pop('diagonal'),.02))[:,None]
    compact=[]
    for block in model['state']:
        item=dict(block)
        ref=item.pop('reference')
        item['coef']=product(ref.T,weights)/(ref.shape[1]*len(model['state']))
        compact.append(item)
    model['state']=compact
    return model


def predict_representation(x,model):
    data=frame_data(x)
    state=model['state']
    compact='coef' in state[0]
    total=np.zeros((len(x),8 if compact else len(state[0]['reference'])),dtype='f4')
    diag=np.zeros(len(x),dtype='f4')
    for b in state:
        z=block_features(data,b)
        z=np.clip((z-b['mu'])/b['scale'],-4,4)
        if compact:
            total+=product(z,b['coef'])
        else:
            total+=product(z,b['reference'].T)/(z.shape[1]*len(state))
        diag+=(z*z).mean(1)/len(state)
    if compact:
        scores=total/np.sqrt(np.maximum(diag,.02))[:,None]
    else:
        k=normalize_kernel(total,diag,model['diagonal'],model['mix'])
        scores=product(k,model['alpha'])
    return softmax(6*scores,axis=1).astype('f4')


def predict_baseband(bb,checkpoint):
    return predict_representation(from_baseband(bb),checkpoint)
