"""Fit and development-select a speaker-regularized margin or ridge classifier."""
from pathlib import Path
import argparse, csv, json, sys
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
from margin_model import LABELS, fit, probabilities

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'work/kernel_lab'))
from study import collect_views, distances, kernels

def run(root, manifest, cache, random, old_model, splits):
    with manifest.open() as f:
        rows=list(csv.DictReader(f))
    ids=np.load(cache/'dev_ids.npy')
    labels=np.array([LABELS.index(rows[i]['label']) if rows[i]['label'] in LABELS else -1 for i in ids])
    people=np.array([rows[i]['participant'] for i in ids])
    groups=json.loads(splits.read_text())['validation_users']
    fold=np.array([next(i for i,g in enumerate(groups) if p in g) for p in people])
    bank=joblib.load(old_model)
    ar=bank['recipe']
    del bank
    kg,qg=kernels(distances(collect_views(cache,'dev',True)),ar)
    kr=np.load(random/'k_dev.npy')
    baseline_data=np.load(root/'previous_dev.npz')
    np.testing.assert_array_equal(ids,baseline_data['ids'])
    baseline=baseline_data['p']
    scores=[]
    best=None
    preds={}
    for frac in (.0,.5,1.):
        gram=frac*kg+(1-frac)*kr
        query=frac*qg+(1-frac)*kr
        for mode,regularization in [('ridge',(.02,.12,.7)),('pairwise',(1.,5.,25.))]:
            for dev in (0.,.4,1.5):
                for penalty in regularization:
                    config=dict(aligned=frac,family=mode,deviation=dev,regularization=penalty)
                    oof=np.empty((len(ids),8 if mode=='ridge' else 29))
                    for f in range(4):
                        tr=np.flatnonzero((labels>=0)&(fold!=f))
                        val=np.flatnonzero(fold==f)
                        coef,bias=fit(gram[np.ix_(tr,tr)],labels[tr],people[tr],config)
                        oof[val]=query[np.ix_(val,tr)]@coef+bias
                    for h in ((0.,.5) if mode=='pairwise' else (0.,)):
                        c=dict(config,hierarchy=h)
                        p=probabilities(oof,c)
                        right=p.argmax(1)==labels
                        def speaker(mask):
                            return np.mean([right[mask&(people==u)].mean() for u in np.unique(people)])
                        keep=labels>=0
                        word=keep & (labels<4)
                        quality=(speaker(word)+speaker(keep))/2
                        entry=dict(config=c,standalone=float(quality),word=int(right[word].sum()),overall=int(right[keep].sum()))
                        right=(.75*baseline+.25*p).argmax(1)==labels
                        quality=(speaker(word)+speaker(keep))/2
                        entry['criterion']=float(quality)
                        scores.append(entry)
                        if best is None or (quality,entry['overall'])>(best['criterion'],best['overall']):
                            best=entry
                            preds=p.copy()
        print('Finished aligned kernel weight',frac,'current best',best,flush=True)
    c=best['config']
    tr=np.flatnonzero(labels>=0)
    gram=c['aligned']*kg+(1-c['aligned'])*kr
    coef,bias=fit(gram[np.ix_(tr,tr)],labels[tr],people[tr],c)
    joblib.dump(dict(config=c,coef=coef,bias=bias,labels=LABELS,train_ids=ids[tr]),root/'checkpoint.joblib')
    np.savez_compressed(root/'dev.npz',p=preds,ids=ids,labels=LABELS)
    (root/'selection.json').write_text(json.dumps(dict(chosen=best,candidates=scores),indent=2))

if __name__=='__main__':
    pa=argparse.ArgumentParser(description=__doc__)
    for key,default in [('out',HERE),('manifest',Path('/Users/xiang1err_/Desktop/data/manifest.csv')),('cache',ROOT/'work/named_refits'),('random',ROOT/'work/echo89/random'),('old-model',ROOT/'outputs/EchoSpeak-8-9/models/kernel_bank.joblib'),('splits',ROOT/'outputs/EchoSpeak-8-9/splits.json')]:
        pa.add_argument('--'+key,type=Path,default=default)
    a=pa.parse_args()
    with threadpool_limits(limits=1,user_api='blas'),np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        run(a.out,a.manifest,a.cache,a.random,a.old_model,a.splits)
