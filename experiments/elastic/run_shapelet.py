import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from elastic import product, LABELS
from run import data,get_repr,metrics
from shapelet import frame_data,choose_templates,build,normalize_kernel,solve,predict_representation,compact_model

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def run(args):
    cache=args.cache
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if args.mode=='test':
        model=joblib.load(out/'shapelet.joblib')
        p=predict_representation(get_repr(cache,'test'),model)
        np.savez_compressed(out/'shapelet_test.npz',p=p,ids=np.load(cache/'test_ids.npy'),labels=LABELS)
        return
    ids,people,y,folds=data(cache,args.manifest,args.split)
    x=frame_data(get_repr(cache,'dev'))
    mixes=(.1,.55,1.)
    regs=(.02,.12,.6)
    probs={(m,r):np.zeros((len(x),8),dtype='f4') for m in mixes for r in regs}
    fold_ids=(range(4) if args.mode=='train' else [None])
    for f in fold_ids:
        tr=np.flatnonzero((folds!=f)&(y>=0)) if f is not None else np.flatnonzero(y>=0)
        va=np.flatnonzero(folds==f) if f is not None else np.arange(len(x))
        templates=choose_templates(x,y,people,tr)
        gram,diag,state=build(x,tr,templates)
        print('constructed shapelet features',f,len(tr),flush=True)
        if f is None:
            best=json.loads((out/'shapelet_best.json').read_text())
            m,r=best['mix'],best['reg']
            k=normalize_kernel(gram[tr],diag[tr],diag[tr],m)
            alpha=solve(k,y[tr],people[tr],r)
            model=dict(mix=m,reg=r,state=state,diagonal=diag[tr],alpha=alpha,labels=LABELS)
            portable=compact_model(model)
            sample=get_repr(cache,'dev')[:3]
            prob=predict_representation(sample,model)
            assert np.max(np.abs(prob-predict_representation(sample,portable)))<5e-5
            joblib.dump(portable,out/'shapelet.joblib',compress=3)
            return
        for m in mixes:
            k=normalize_kernel(gram,diag,diag[tr],m)
            for r in regs:
                alpha=solve(k[tr],y[tr],people[tr],r)
                probs[m,r][va]=softmax(6*product(k[va],alpha),axis=1)
    scores=[dict(mix=m,reg=r,**metrics(y,p,people)) for (m,r),p in probs.items()]
    best=max(scores,key=lambda v:v['objective'])
    (out/'shapelet_best.json').write_text(json.dumps(best,indent=2))
    (out/'shapelet_results.json').write_text(json.dumps(scores,indent=2))
    p=probs[best['mix'],best['reg']]
    assert np.isfinite(p).all()
    np.savez_compressed(out/'shapelet_dev.npz',p=p,ids=ids,labels=LABELS)
    print('best shapelet',best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('train','fit','test'))
    p.add_argument('--cache',type=Path,default=ROOT/'work/named_refits')
    p.add_argument('--manifest',type=Path,default=Path('/Users/xiang1err_/Desktop/data/manifest.csv'))
    p.add_argument('--split',type=Path,default=ROOT/'outputs/EchoSpeak/experiment/splits.json')
    p.add_argument('--out',type=Path,default=HERE)
    with threadpool_limits(limits=1,user_api='blas'):
        run(p.parse_args())
