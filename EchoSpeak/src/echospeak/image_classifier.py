"""Doppler image learners; group scaling is always fitted on training examples."""
import numpy as np
from sklearn.svm import SVC
from . import doppler_image

# Width of each feature block produced by doppler_image.features.
BLOCKS = (84,98,49,84,42,77)


def encode(bb):
    blocks = doppler_image.features(bb)
    if tuple(x.shape[1] for x in blocks) != BLOCKS:
        raise ValueError('Unexpected Doppler image feature layout')
    return np.concatenate(blocks,axis=1)


def as_blocks(x):
    return np.split(x,np.cumsum(BLOCKS)[:-1],axis=1)


class ImageClassifier:
    def __init__(self, name='image', seed=396):
        self.name = name
        self.seed = seed

    def fit(self, x, y):
        blocks = as_blocks(x)
        self.means = [g.mean(axis=0) for g in blocks]
        self.scales = [np.maximum(g.std(axis=0), .12) for g in blocks]
        z = doppler_image.transform(blocks,self.means,self.scales)
        params = {'image':(5.,.65), 'image_fine':(12.,.95),
                  'image_smooth':(4.,.3), 'hierarchical':(5.,.65)}
        c, gamma = params[self.name]
        def svm():
            return SVC(C=c, gamma=gamma/np.sum(doppler_image.WEIGHTS**2),
                       probability=True,random_state=self.seed)
        if self.name == 'hierarchical':
            words = y < 8
            self.gate = svm().fit(z,words)
            self.words = svm().fit(z[words],y[words])
            self.controls = svm().fit(z[~words],y[~words])
        else:
            self.svm = svm().fit(z,y)
        return self

    def predict_proba(self,x):
        z = doppler_image.transform(as_blocks(x),self.means,self.scales)
        if self.name == 'hierarchical':
            p = self.gate.predict_proba(z)[:,1,None]
            return np.hstack((p*self.words.predict_proba(z),(1-p)*self.controls.predict_proba(z)))
        return self.svm.predict_proba(z)
