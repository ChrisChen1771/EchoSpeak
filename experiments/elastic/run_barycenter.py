import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from elastic import product, LABELS
from run import metrics,data
from shapelet import solve
from barycenter import body_features,path_features,mean_templates,build,kernel,predict_arrays

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def arrays(cache,stage):
    return tuple(np.load(cache/f'{stage}_{tag}.npy') for tag in ('image_cnn','directional'))


def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    if a.mode=='test':
        model=joblib.load(a.out/'barycenter.joblib')
        p=predict_arrays(*arrays(a.cache,'test'),model)
        np.savez_compressed(a.out/'barycenter_test.npz',p=p,ids=np.load(a.cache/'test_ids.npy'),labels=LABELS)
        return
    ids,people,y,folds=data(a.cache,a.manifest,a.split)
    img,di=arrays(a.cache,'dev')
    path=path_features(img,di)
    body=body_features(img,di)
    radii=(2,5)
    gammas=(.3,1.,2.5)
    regs=(.03,.18,.8)
    probs={(rad,g,r):np.zeros((len(y),8),dtype='f4') for rad in radii for g in gammas for r in regs}
    if a.mode=='fit':
        best=json.loads((a.out/'barycenter_best.json').read_text())
        radii=[best['radius']]
    for rad in radii:
        fs=range(4) if a.mode=='train' else [None]
        for f in fs:
            tr=np.flatnonzero((folds!=f)&(y>=0)) if f is not None else np.flatnonzero(y>=0)
            va=np.flatnonzero(folds==f) if f is not None else np.arange(len(path))
            templates=mean_templates(path,y,people,tr,rad)
            k,d,state=build(path,body,templates,rad,tr)
            if f is None:
                g=best['gamma']
                r=best['reg']
                gram=kernel(k[tr],d[tr],d[tr],g)
                model=dict(labels=LABELS,radius=rad,gamma=g,reg=r,diagonal=d[tr],state=state,
                           templates=templates,alpha=solve(gram,y[tr],people[tr],r))
                joblib.dump(model,a.out/'barycenter.joblib',compress=3)
                return
            for g in gammas:
                gram=kernel(k,d,d[tr],g)
                for r in regs:
                    head=solve(gram[tr],y[tr],people[tr],r)
                    probs[rad,g,r][va]=softmax(6*product(gram[va],head),axis=1)
            print('complete',rad,f,flush=True)
    results=[dict(radius=rad,gamma=g,reg=r,**metrics(y,p,people)) for (rad,g,r),p in probs.items()]
    best=max(results,key=lambda b:b['objective'])
    (a.out/'barycenter_best.json').write_text(json.dumps(best,indent=2))
    (a.out/'barycenter_results.json').write_text(json.dumps(results,indent=2))
    p=probs[best['radius'],best['gamma'],best['reg']]
    assert np.isfinite(p).all()
    np.savez_compressed(a.out/'barycenter_dev.npz',p=p,ids=ids,labels=LABELS)
    print(best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('train','test','fit'))
    p.add_argument('--cache',type=Path,default=ROOT/'work/named_refits')
    p.add_argument('--manifest',type=Path,default=Path('/Users/xiang1err_/Desktop/data/manifest.csv'))
    p.add_argument('--split',type=Path,default=ROOT/'outputs/EchoSpeak/experiment/splits.json')
    p.add_argument('--out',type=Path,default=HERE)
    with threadpool_limits(limits=1,user_api='blas'):
        run(p.parse_args())
