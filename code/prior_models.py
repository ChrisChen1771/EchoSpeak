"""Compact support of the two kernels for the eight-label demo."""
import numpy as np
from scipy.special import softmax
from echo_kernel import features_batch, TRANSFORMS, queries, probabilities as aligned_probabilities
from random_motion import descriptors,similarities,kernel,product

def compress(kernel_bank,random_bank,key):
    kh=kernel_bank['heads'][key]
    index,coeff,bias=random_bank['heads'][key]['full']
    windex,wcoef,wbias=random_bank['heads'][key]['words']
    np.testing.assert_array_equal(index,kh['rows'])
    inner=np.searchsorted(index,windex)
    np.testing.assert_array_equal(index[inner],windex)
    return dict(aligned=[tuple(z[index] for z in view) for view in kernel_bank['support']],
                random=[z[index] for z in random_bank['support']],aligned_recipe=kernel_bank['recipe'],
                random_recipe=random_bank['recipe'],aligned_coef=kh['alpha'],random_head=(coeff,bias),
                word_head=(inner,wcoef,wbias),rows=index)

def cross(doppler,direction,model):
    aligned=features_batch(doppler,direction,TRANSFORMS[0])
    ka=queries(aligned,model['aligned'],model['aligned_recipe'])
    r=model['random_recipe']
    kr=kernel(similarities(descriptors(doppler,direction),model['random']),(r['scale'],r['alpha'],r['view']))
    return ka,kr

def prior(ka,kr,m):
    def ridge(k,coef,bias):
        return softmax(6*(product(k,coef)-k.mean(1,keepdims=True)*coef.sum(0)+bias),axis=1)
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        a=aligned_probabilities(ka@m['aligned_coef'])
    r=ridge(kr,*m['random_head'])
    i,coef,bias=m['word_head']
    conditional=ridge(kr[:,i],coef,bias)
    p=.5*a.astype('f8')+.5*r
    p[:,:4]=.5*p[:,:4]+.5*p[:,:4].sum(1,keepdims=True)*conditional
    return p
