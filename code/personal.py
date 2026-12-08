"""Optional speaker enrollment using labelled clips from an earlier session."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax
from echo_kernel import distance, features_batch, TRANSFORMS

def embedded(doppler,direction):
    parts=features_batch(doppler,direction,TRANSFORMS[0])
    return np.concatenate([x*np.sqrt(w) for x,w in zip(parts,(.38,.32,.30))],axis=1).astype('f4')

def kernel(x,z,gamma):
    return np.exp(-gamma*distance(x,z)).astype('f8')

def enroll(x,p,y,setting):
    if len(x)!=len(p) or len(y)!=len(x) or set(np.unique(y))!=set(range(8)):
        raise ValueError('Enrollment requires examples of every demo label')
    x=np.ascontiguousarray(x)
    gamma,ridge,prior=setting
    gram=kernel(x,x,gamma)
    gram.flat[::len(gram)+1]+=ridge
    # For an unseen person with no matches, retain the speaker-independent scores.
    # Subtract the distribution assigned to each labeled reference by the base model.
    target=np.eye(8)[y] - p
    coef=cho_solve(cho_factor(gram,lower=True),target)
    return dict(x=x,coef=coef,gamma=gamma,prior=prior)

def adapt(x,p,profile):
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        delta=kernel(x,profile['x'],profile['gamma'])@profile['coef']
    scores=p + profile['prior']*delta
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite enrollment adjustment')
    # Normalization preserves the top prediction. Profiles are used for cued trials only.
    cleaned=np.maximum(scores,1.e-9)
    return cleaned/cleaned.sum(axis=1,keepdims=True)
