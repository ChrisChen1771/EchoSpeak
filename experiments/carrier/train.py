"""Fit carrier-focused classifiers on the locked EchoSpeak development speakers."""
from pathlib import Path
import argparse
import csv
import json
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from carrier import LABELS, describe, distances, fit, score, predict_features

VIEWS={
    'carrier':[1,0,0,0],
    'robust':[0,.75,.25,0],
    'cov':[0,0,0,1],
    'coherent':[.15,.2,.15,.5],
    'mixed':[.25,.4,.2,.15],
    'signed':[.4,.4,.2,0],
}
HERE=Path(__file__).resolve().parent


def summary(p,y,who):
    pred=p.argmax(axis=1)
    word=(y>=0)&(y<4)
    all_=y>=0
    def measure(which):
        return (float(np.mean(pred[which]==y[which])),
                float(np.mean([np.mean(pred[which&(who==u)]==y[which&(who==u)]) for u in np.unique(who)])))
    w,pw=measure(word)
    a,pa=measure(all_)
    return dict(word=w,overall=a,person_word=pw,person_all=pa,objective=(pw+pa)/2)


def features(cache,idx):
    return describe(cache[idx])


def run(args):
    data=list(csv.DictReader(args.manifest.open()))
    dev_ids=np.load(args.id_dir/'dev_ids.npy')
    y=np.array([LABELS.index(data[i]['label']) if data[i]['label'] in LABELS else -1 for i in dev_ids])
    who=np.array([data[i]['participant'] for i in dev_ids])
    folds=json.loads(args.splits.read_text())['validation_users']
    assert set(who)==set(sum(folds,[]))
    bb=np.load(args.bb,mmap_mode='r')
    featurefile=HERE/'dev_features.npz'
    if featurefile.exists():
        dev=list(np.load(featurefile).values())
    else:
        dev=features(bb,dev_ids)
        np.savez(featurefile,*dev)
    d=distances(dev,dev)
    results=[]
    best={}
    for view,weights in VIEWS.items():
        dsum=sum(w*z for w,z in zip(weights,d))
        # Per-fold scale is fit on retained training rows only.
        for gamma in (.35,1.2):
            for reg in (.025,.12,.55):
                p=np.zeros((len(y),8),dtype='f4')
                for people in folds:
                    va=np.isin(who,people)
                    tr=np.flatnonzero((~va)&(y>=0))
                    scale=np.median(dsum[np.ix_(tr,tr)])
                    kval=np.exp(-dsum*(gamma/scale))
                    alpha,bias=fit(kval,tr,y,reg)
                    p[va]=score(kval[np.ix_(va,tr)],alpha,bias)
                perf=summary(p,y,who)
                rec=dict(view=view,weights=weights,gamma=gamma,reg=reg,**perf)
                results.append(rec)
                if view not in best or perf['objective']>best[view][0]['objective']:
                    best[view]=rec,p
        print('Finished',view,best[view][0],flush=True)
    results.sort(key=lambda d:-d['objective'])
    (HERE/'candidates.json').write_text(json.dumps(results,indent=2))
    for view,(res,p) in best.items():
        np.savez(HERE/f'dev_{view}.npz',p=p,ids=dev_ids,labels=LABELS)
    rec=results[0]
    np.savez(HERE/'dev.npz',p=best[rec['view']][1],ids=dev_ids,labels=LABELS)
    (HERE/'selected.json').write_text(json.dumps(rec,indent=2))
    full(args,rec,bb,dev,y)


def full(args,rec,bb,dev,y):
    tr=np.flatnonzero(y>=0)
    refs=tuple(z[tr] for z in dev)
    d=distances(refs,refs)
    weights=rec['weights']
    g=sum(w*z for w,z in zip(weights,d))
    gamma=rec['gamma']/np.median(g)
    kernel=np.exp(-gamma*g)
    alpha,bias=fit(kernel,np.arange(len(tr)),y[tr],rec['reg'])
    ck=dict(weights=weights,gamma=float(gamma),refs=refs,alpha=alpha,bias=bias,labels=LABELS)
    joblib.dump(ck,HERE/'checkpoint.joblib',compress=3)
    test_ids=np.load(args.id_dir/'test_ids.npy')
    p=predict_features(features(bb,test_ids),ck)
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1.,atol=1e-6)
    np.savez(HERE/'test.npz',p=p,ids=test_ids,labels=LABELS)
    print('Saved OOF, full checkpoint and unscored test predictions',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bb',type=Path,default=Path('work/model_cache/bb.npy'))
    parser.add_argument('--id-dir',type=Path,default=Path('work/named_refits'))
    parser.add_argument('--manifest',type=Path,default=Path('/Users/xiang1err_/Desktop/data/manifest.csv'))
    parser.add_argument('--splits',type=Path,default=Path('outputs/EchoSpeak/experiment/splits.json'))
    with threadpool_limits(1):
        run(parser.parse_args())
