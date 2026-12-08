"""Fit and validate the elastic eight-label model. All recipe decisions use disjoint development speakers."""
import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from elastic import product, LABELS, representation, distance, rbf, predict_representation

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def data(cache,manifest,split_file):
    with manifest.open() as stream:
        rows=list(csv.DictReader(stream))
    folds=json.loads(split_file.read_text())['validation_users']
    ids=np.load(cache/'dev_ids.npy')
    people=np.array([rows[i]['participant'] for i in ids])
    labels=np.array([LABELS.index(rows[i]['label']) if rows[i]['label'] in LABELS else -1 for i in ids])
    split=np.array([next(k for k,g in enumerate(folds) if p in g) for p in people])
    return ids,people,labels,split


def get_repr(cache,group):
    img=np.load(cache/(group+'_image_cnn.npy'))
    direction=np.load(cache/(group+'_directional.npy'))
    return representation(img,direction)


def geometry(x, radius, view, out, compiled):
    path=out/f'distance_r{radius}_v{view}.npy'
    if not path.exists():
        a=x[:,view]
        d=distance(a,a,radius,compiled,True)
        assert np.max(np.abs(d-d.T))<1e-5 and d.min()>=0 and np.isfinite(d).all()
        np.save(path,d)
    return np.load(path)


def fit_system(d,train,labels,people,gamma):
    dist=d[np.ix_(train,train)]
    scale=float(np.median(dist))
    k=rbf(dist,scale,gamma).astype('f8')
    # Weight each speaker equally for classes represented by more sessions.
    _,inverse,counts=np.unique(people[train],return_inverse=True,return_counts=True)
    weight=(len(train)/(len(counts)*counts[inverse]))**.5
    w,u=eigh(k*weight[:,None]*weight[None],check_finite=False,driver='evd')
    target=np.eye(len(LABELS))[labels[train]]-1/len(LABELS)
    ut=product(u.T,weight[:,None]*target)
    return scale,w,u*weight[:,None],ut


def alpha(system,reg):
    scale,w,wu,ut=system
    # Warp kernels can have negative eigenvalues; fit ridge in their positive eigenspace.
    factor=np.where(w>1e-7,1/(np.maximum(w,0)+reg),0.)
    return product(wu,ut*factor[:,None]).astype('f4')


def metrics(y,p,people):
    retained=y>=0
    pred=p.argmax(1)
    correct=(pred==y)
    speaker=lambda mask: np.mean([correct[mask&(people==q)].mean() for q in np.unique(people)])
    return {'objective':float((speaker(retained)+speaker(retained&(y<4)))/2),
            'overall':float(correct[retained].mean()),'words':float(correct[retained&(y<4)].mean()),
            'activities':float(correct[retained&(y>=4)].mean())}


def train(args):
    cache=args.cache
    ids,people,y,folds=data(cache,args.manifest,args.split)
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    x=get_repr(cache,'dev')
    fold_pairs=[(np.flatnonzero((folds!=f)&(y>=0)),np.flatnonzero(folds==f)) for f in range(4)]
    results=[]
    best=-np.inf
    for radius in (2,5):
        by_view=[geometry(x,radius,v,out,args.compiled) for v in (0,1)]
        print('geometry complete',radius,flush=True)
        for mix in (.25,.65,1.):
            views=(mix,1.-mix)
            d=sum(a*b for a,b in zip(views,by_view) if a)
            for gamma in (.65,1.8,3.5):
                oofs={r:np.zeros((len(y),len(LABELS)),dtype='f4') for r in (.035,.20,.85)}
                for tr,va in fold_pairs:
                    system=fit_system(d,tr,y,people,gamma)
                    k=rbf(d[np.ix_(va,tr)],system[0],gamma)
                    for reg,probs in oofs.items():
                        probs[va]=softmax(6*product(k,alpha(system,reg)),axis=1)
                for reg,p in oofs.items():
                    recipe=dict(radius=radius,views=views,gamma=gamma,reg=reg)
                    result=dict(recipe=recipe,**metrics(y,p,people))
                    results.append(result)
                    if result['objective']>best:
                        best=result['objective']
                        np.savez_compressed(out/'dev.npz',p=p,ids=ids,labels=LABELS)
                        (out/'best.json').write_text(json.dumps(result,indent=2))
        print('best',json.loads((out/'best.json').read_text()),flush=True)
    (out/'results.json').write_text(json.dumps(results,indent=2))
    r=json.loads((out/'best.json').read_text())['recipe']
    support=np.flatnonzero(y>=0)
    d=sum(w*geometry(x,r['radius'],i,out,args.compiled) for i,w in enumerate(r['views']) if w)
    sys=fit_system(d,support,y,people,r['gamma'])
    checkpoint=dict(**r,support=x[support],median=sys[0],alpha=alpha(sys,r['reg']),labels=LABELS)
    joblib.dump(checkpoint,out/'elastic.joblib',compress=3)
    print('full model fitted on',len(support),flush=True)


def predict_test(args):
    model=joblib.load(args.out/'elastic.joblib')
    x=get_repr(args.cache,'test')
    p=predict_representation(x,model,args.compiled)
    np.savez_compressed(args.out/'test.npz',p=p,ids=np.load(args.cache/'test_ids.npy'),labels=LABELS)
    print('blind test prediction file written',p.shape,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('train','test'))
    parser.add_argument('--cache',type=Path,default=ROOT/'work/named_refits')
    parser.add_argument('--manifest',type=Path,default=Path('/Users/xiang1err_/Desktop/data/manifest.csv'))
    parser.add_argument('--split',type=Path,default=ROOT/'outputs/EchoSpeak/experiment/splits.json')
    parser.add_argument('--compiled',type=Path,default=HERE/'alignment.so')
    parser.add_argument('--out',type=Path,default=HERE)
    args=parser.parse_args()
    with threadpool_limits(limits=1,user_api='blas'):
        (train if args.mode=='train' else predict_test)(args)
