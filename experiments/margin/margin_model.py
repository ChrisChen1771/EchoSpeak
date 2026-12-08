"""Speaker-regularized classification and pairwise margin coupling on movement kernels."""
from itertools import combinations
import numpy as np
from scipy.special import expit, softmax
from scipy.linalg import solve
from sklearn.svm import SVC

LABELS = ('BACK','BANANA','GO','STOP','REST','CHEWING','YAWNING','TALKING')
PAIRS = list(combinations(range(8), 2))

def fit(gram, target, persons, config):
    """The person-specific component is only active on training kernels."""
    _, who, freq = np.unique(persons, return_inverse=True, return_counts=True)
    weights = len(who) / (len(freq) * freq[who])
    same_person = (who[:, None] == who[None, :])
    deviation = config['deviation']
    k = np.asarray(gram * (1 + deviation * same_person) + deviation * same_person, dtype='f8')
    reg = config['regularization']
    if config['family'] == 'ridge':
        n = len(k)
        extended = np.zeros((n+1, n+1))
        extended[:n, :n] = k
        extended.flat[:n*(n+2):n+2] += reg / weights
        extended[n,:n] = extended[:n,n] = 1.
        response = np.vstack((np.eye(8)[target], np.zeros((1,8))))
        parameters = solve(extended, response, assume_a='sym', check_finite=False)
        return parameters[:-1], parameters[-1]
    # Equal-weight speakers. The final binary task estimates the probability of any word.
    coef = np.zeros((len(k), len(PAIRS)+1))
    bias = np.zeros(coef.shape[1])
    for task, pair in enumerate(PAIRS+[None]):
        rows = np.arange(len(k)) if pair is None else np.flatnonzero(np.isin(target, pair))
        positive = (target[rows] < 4) if pair is None else (target[rows] == pair[0])
        model = SVC(C=reg, kernel='precomputed', tol=1.e-4)
        model.fit(k[np.ix_(rows,rows)], positive, sample_weight=weights[rows])
        coef[rows[model.support_], task] = model.dual_coef_[0]
        bias[task] = model.intercept_[0]
    return coef, bias

def coupled(scores, classes, scale):
    """MM iterations for the Bradley–Terry pairwise likelihood of class probabilities."""
    inds = [i for i,(a,b) in enumerate(PAIRS) if a in classes and b in classes]
    left, right = np.triu_indices(len(classes),1)
    wins = np.zeros((len(scores), len(classes)))
    binary = expit(scale*scores[:,inds])
    for j,(a,b) in enumerate(zip(left,right)):
        wins[:,a] += binary[:,j]
        wins[:,b] += 1-binary[:,j]
    p = np.full_like(wins, 1./len(classes))
    for _ in range(30):
        inverse = 1./np.maximum(p[:,left]+p[:,right],1.e-10)
        sums = np.zeros_like(wins)
        for j,(a,b) in enumerate(zip(left,right)):
            sums[:,a] += inverse[:,j]
            sums[:,b] += inverse[:,j]
        p = wins/sums
        p /= p.sum(axis=1,keepdims=True)
    return p

def probabilities(scores, config):
    if config['family'] == 'ridge':
        return softmax(scores*6, axis=1)
    scale = 1.7
    flat = coupled(scores, range(8), scale)
    mix = config['hierarchy']
    if mix == 0:
        return flat
    is_word = expit(scale*scores[:,-1:])
    word = coupled(scores,range(4),scale)
    action = coupled(scores,range(4,8),scale)
    return (1-mix)*flat + mix*np.hstack((word*is_word,action*(1-is_word)))

def predict(cross_aligned, cross_random, checkpoint):
    c=checkpoint['config']
    cross=c['aligned']*cross_aligned + (1-c['aligned'])*cross_random
    with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
        scores=cross@checkpoint['coef'] + checkpoint['bias']
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite margin predictions')
    return probabilities(scores,c)
