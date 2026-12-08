"""Word-only refit for adaptive carrier subspace with an external eight-way word gate."""
import argparse
import csv
import json
from pathlib import Path
import joblib
import numpy as np
from scipy import linalg
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import carrier
import subspace
from train import summary

HERE=Path(__file__).resolve().parent


def fit_word(k,y,ix,reg):
    t=np.asfortranarray(k[np.ix_(ix,ix)],dtype='f8')
    t.flat[::len(t)+1]+=reg
    a=linalg.cho_solve(linalg.cho_factor(t,lower=True,overwrite_a=True,check_finite=False),
                       np.column_stack((np.eye(4)[y[ix]],np.ones(len(ix)))),check_finite=False)
    b=a[:,:4].sum(0)/a[:,4].sum()
    return (a[:,:4]-a[:,4:]*b).astype('f4'),b.astype('f4')


def run(args):
    users=json.loads(args.splits.read_text())['validation_users']
    dev_ids=np.load(args.id_dir/'dev_ids.npy')
    labels=carrier.LABELS
    records=list(csv.DictReader(args.manifest.open()))
    y=np.array([labels.index(records[i]['label']) if records[i]['label'] in labels else -1 for i in dev_ids])
    who=np.array([records[i]['participant'] for i in dev_ids])
    atlas=np.load(args.atlas)
    assert np.array_equal(atlas['ids'],dev_ids) and tuple(atlas['labels'])==labels
    base=atlas['p']
    all_= []
    best=0.
    for folder,views,source in [(HERE,[[.25,.45,.20,.10],[.65,.20,.05,.1]],'carrier'),
                                (HERE/'subspace',[[.5,.15,.35],[.2,.1,.7]],'subspace')]:
        vectors=list(np.load(folder/'dev_features.npz').values())
        d=carrier.distances(vectors,vectors)
        for weights in views:
            dist=sum(a*b for a,b in zip(weights,d))
            for gamma,reg in ((.4,.08),(1.2,.04),(.45,.3)):
                head=np.zeros((len(y),4),'f4')
                for val_users in users:
                    va=np.isin(who,val_users)
                    tr=np.flatnonzero((~va)&(y>=0)&(y<4))
                    k=np.exp(-gamma/np.median(dist[np.ix_(tr,tr)])*dist)
                    a,b=fit_word(k,y,tr,reg)
                    head[va]=carrier.score(k[np.ix_(va,tr)],a,b)
                for w in (.25,.5,.75):
                    m=base.copy()
                    m[:,:4]=(1.-w)*m[:,:4]+w*m[:,:4].sum(1,keepdims=True)*head
                    s=summary(m,y,who)
                    res=dict(source=source,weights=weights,gamma=gamma,reg=reg,head_weight=w,**s)
                    all_.append(res)
                    if s['objective']>best:
                        best=s['objective']
                        recipe=res
                        np.savez(HERE/'word_head_dev.npz',p=m,ids=dev_ids,labels=labels,head=head)
    (HERE/'word_head.json').write_text(json.dumps(sorted(all_,key=lambda a:-a['objective']),indent=2))
    print('Selected',recipe,flush=True)
    if best<=summary(base,y,who)['objective']:
        print('Base surpassed all conditional-head candidates.')
        return
    source=recipe['source']
    where=HERE if source=='carrier' else HERE/'subspace'
    tr=np.flatnonzero((y>=0)&(y<4))
    refs=[v[tr] for v in np.load(where/'dev_features.npz').values()]
    d=carrier.distances(refs,refs)
    w=recipe['weights']
    dist=sum(a*b for a,b in zip(w,d))
    scale=recipe['gamma']/np.median(dist)
    k=np.exp(-scale*dist)
    a,b=fit_word(k,y[tr],np.arange(len(tr)),recipe['reg'])
    ck=dict(source=source,refs=refs,weights=w,gamma=float(scale),alpha=a,bias=b,head_weight=recipe['head_weight'])
    joblib.dump(ck,HERE/'word_head.joblib',compress=3)
    test_ids=np.load(args.id_dir/'test_ids.npy')
    h=np.load(args.bb,mmap_mode='r')
    head=predict_word_windows(h[test_ids],ck)
    np.savez(HERE/'word_head_test.npz',head=head,ids=test_ids,labels=labels[:4])


def predict_word_windows(h,ck):
    module=carrier if ck['source']=='carrier' else subspace
    return carrier.predict_features(module.describe(h),ck)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--bb',type=Path,default=Path('work/model_cache/bb.npy'))
    p.add_argument('--id-dir',type=Path,default=Path('work/named_refits'))
    p.add_argument('--manifest',type=Path,default=Path('/Users/xiang1err_/Desktop/data/manifest.csv'))
    p.add_argument('--splits',type=Path,default=Path('outputs/EchoSpeak/experiment/splits.json'))
    p.add_argument('--atlas',type=Path,default=Path('work/echo89/atlas_dev.npz'))
    with threadpool_limits(1):
        run(p.parse_args())
