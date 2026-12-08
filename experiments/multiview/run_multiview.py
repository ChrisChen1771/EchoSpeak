"""Verify fold-specific incumbent replication and measure three/five-view inference."""
import argparse
import csv
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def dependencies(root):
    for d in (root/'work/further_study',root/'work/kernel_lab',root/'work/echo89'):
        if d.exists(): sys.path.insert(0,str(d))

dependencies(ROOT)
from echo_kernel import solve,queries
from random_motion import fit_head
from multiview import FAMILIES,VIEWS,view_cross,combine,predict_arrays

LABELS=('BACK','BANANA','GO','STOP','REST','CHEWING','YAWNING','TALKING')


def arrays(cache,stage):
    return [np.load(cache/(stage+'_'+key+'.npy')) for key in ('image_cnn','directional')]


def development_metadata(args):
    ids=np.load(args.cache/'dev_ids.npy')
    devset=set(ids)
    with args.manifest.open() as s:
        rows={i:r for i,r in enumerate(csv.DictReader(s)) if i in devset}
    u=np.array([rows[i]['participant'] for i in ids])
    y=np.array([LABELS.index(rows[i]['label']) if rows[i]['label'] in LABELS else -1 for i in ids])
    split=json.loads(args.split.read_text())['validation_users']
    fold=np.array([next(k for k,group in enumerate(split) if person in group) for person in u])
    return ids,u,y,fold


def measure(y,u,p):
    correct=y==p.argmax(1)
    mask=y>=0
    words=mask&(y<4)
    def macro(m):return np.mean([correct[m&(u==person)].mean() for person in np.unique(u)])
    return dict(objective=float((macro(words)+macro(mask))*.5),words=float(correct[words].mean()),
                overall=float(correct[mask].mean()),activities=float(correct[mask&~words].mean()))


def folds_and_heads(ka,kr,rows,y,u,fold,aligned,random):
    result=[]
    support_y=y[rows]
    for f in range(4):
        subset=np.flatnonzero(fold[rows]!=f)
        words=np.flatnonzero((fold[rows]!=f)&(support_y<4))
        assert np.all(support_y>=0)
        val=np.flatnonzero(fold==f)
        assert not set(u[rows[subset]])&set(u[val])
        a=solve(ka[np.ix_(subset,subset)],support_y[subset],8,aligned['reg'])
        r=fit_head(kr,subset,support_y,np.arange(8),random['alpha'],u[rows],random['equal_speakers'])
        w=fit_head(kr,words,support_y,np.arange(4),random['alpha'],u[rows],random['equal_speakers'])
        result.append((val,subset,dict(aligned_coef=a,random_head=r,word_head=(np.searchsorted(subset,words),*w))))
    return result


def train(args):
    ids,u,y,f=development_metadata(args)
    model=joblib.load(args.model)
    rows=model['rows']
    assert np.array_equal(rows,np.flatnonzero(y>=0))
    image,direction=arrays(args.cache,'dev')
    # Train-to-train Gram matrices include only the retained vocabulary.
    ka=sum(queries(v,model['aligned'],model['aligned_recipe']) for v in model['aligned'])/len(model['aligned'])
    kr=np.load(args.random_k,mmap_mode='r')[np.ix_(rows,rows)]
    folds=folds_and_heads(ka,kr,rows,y,u,f,model['aligned_recipe'],model['random_recipe'])
    base=np.load(args.incumbent)
    np.testing.assert_array_equal(ids,base['ids'])
    np.testing.assert_array_equal(LABELS,base['labels'])
    cross={}
    for name in VIEWS:
        cross[name]=view_cross(image,direction,model,name)
        if name=='identity':
            trial=np.empty_like(base['p'])
            for val,sub,m in folds:
                both=tuple(z[np.ix_(val,sub)] for z in cross[name])
                trial[val]=combine([both],m,'probs')
            err=float(abs(trial-base['p']).max())
            print('identity exact-recipe max probability difference',err,flush=True)
            assert err<2.e-4 and np.array_equal(trial.argmax(1),base['p'].argmax(1))
        print('evaluated',name,flush=True)
    trials=[]
    predictions={}
    for family,views in FAMILIES.items():
        for pool in ('probs','scores'):
            p=np.empty_like(base['p'])
            for val,sub,m in folds:
                vv=[tuple(z[np.ix_(val,sub)] for z in cross[view]) for view in views]
                p[val]=combine(vv,m,pool)
            assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=3e-6)
            trials.append(dict(family=family,pool=pool,n_views=len(views),alone=measure(y,u,p),
                               blend=measure(y,u,.75*base['p']+.25*p)))
            predictions[family,pool]=p
    # Highest fixed 25% mixture score wins; ties prefer fewer views, then stronger standalone score.
    best=max(trials,key=lambda r:(r['blend']['objective'],-r['n_views'],r['alone']['objective']))
    output=dict(recipe=best,selection='Highest equal-speaker word/overall objective at fixed 25% branch + 75% original; fewer views and then standalone objective break ties.',
                identity_check_max_difference=err,candidates=trials)
    (args.out/'nominated.json').write_text(json.dumps(output,indent=2))
    p=predictions[best['family'],best['pool']]
    np.savez_compressed(args.out/'dev.npz',p=p,ids=ids,labels=LABELS)
    print('final',best,flush=True)


def blind_test(args):
    m=joblib.load(args.model)
    rec=json.loads((args.out/'nominated.json').read_text())['recipe']
    p=predict_arrays(*arrays(args.cache,'test'),m,rec)
    ids=np.load(args.cache/'test_ids.npy')
    assert p.shape==(len(ids),len(LABELS)) and np.isfinite(p).all() and np.allclose(p.sum(1),1.,atol=3.e-6)
    np.savez_compressed(args.out/'test.npz',p=p,ids=ids,labels=LABELS)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('train','test'))
    p.add_argument('--cache',type=Path,default=ROOT/'work/named_refits')
    p.add_argument('--manifest',type=Path,default=Path('/Users/xiang1err_/Desktop/data/manifest.csv'))
    p.add_argument('--split',type=Path,default=ROOT/'outputs/EchoSpeak/experiment/splits.json')
    p.add_argument('--model',type=Path,default=ROOT/'work/further_study/prior.joblib')
    p.add_argument('--incumbent',type=Path,default=ROOT/'work/echo89/atlas_dev.npz')
    p.add_argument('--random-k',type=Path,default=ROOT/'work/echo89/random/k_dev.npy')
    p.add_argument('--out',type=Path,default=HERE)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=1,user_api='blas'):
        (train if args.mode=='train' else blind_test)(args)
