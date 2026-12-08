from pathlib import Path
import argparse,csv,json,sys
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
import carrier,domain,subspace
from train import summary

HERE=Path(__file__).resolve().parent
VIEWS={'spatial':[0,0,0,.30,.12,.18,.10,.22,.08],
       'hybrid':[.15,.22,.18,.12,.07,.10,.04,.08,.04],
       'old':[.33,.34,.33,0,0,0,0,0,0]}
SETTINGS=[(gamma,reg) for gamma in (.3,1.) for reg in (.025,.12,.5)]


def inputs(args,s):
    from echo_kernel import features_batch
    old=features_batch(np.load(args.id_dir/f'{s}_image_cnn.npy',mmap_mode='r'),np.load(args.id_dir/f'{s}_directional.npy',mmap_mode='r'),(1.,0.))
    if s=='dev':
        space=list(np.load(HERE/'subspace'/'dev_features.npz').values())
        carr=list(np.load(HERE/'dev_features.npz').values())[:3]
        return list(old)+space+carr
    ids=np.load(args.id_dir/'test_ids.npy')
    bb=np.load(args.bb,mmap_mode='r')[ids]
    return domain.features(bb,old)


def run(args):
    sys.path.insert(0,str(args.old_code))
    records=list(csv.DictReader(args.manifest.open()))
    dev_ids=np.load(args.id_dir/'dev_ids.npy')
    y=np.array([carrier.LABELS.index(records[i]['label']) if records[i]['label'] in carrier.LABELS else -1 for i in dev_ids])
    who=np.array([records[i]['participant'] for i in dev_ids])
    users=json.loads(args.splits.read_text())['validation_users']
    x=inputs(args,'dev')
    results=[]
    atlas=np.load(args.atlas)
    assert tuple(atlas['labels'])==carrier.LABELS and np.array_equal(atlas['ids'],dev_ids)
    base=atlas['p']
    for pw in (0.,.45):
        storage={(v,g,r):np.zeros((len(y),8),'f4') for v in VIEWS for g,r in SETTINGS}
        for va_u in users:
            va=np.isin(who,va_u)
            tr=np.flatnonzero((~va)&(y>=0))
            transforms=[domain.transforms(v[tr],y[tr],who[tr],pw) for v in x]
            ptr=[domain.apply(v[tr],t) for v,t in zip(x,transforms)]
            pva=[domain.apply(v[va],t) for v,t in zip(x,transforms)]
            ds=carrier.distances(ptr,ptr)
            dv=carrier.distances(pva,ptr)
            for name,w in VIEWS.items():
                d=sum(a*b for a,b in zip(w,ds))
                dd=sum(a*b for a,b in zip(w,dv))
                for gamma,reg in SETTINGS:
                    a,b=carrier.fit(np.exp(-gamma*d),np.arange(len(tr)),y[tr],reg)
                    storage[name,gamma,reg][va]=carrier.score(np.exp(-gamma*dd),a,b)
        for (view,g,r),p in storage.items():
            perf=summary(p,y,who)
            blend=summary(.75*base+.25*p,y,who)
            recipe=dict(blend_objective=blend['objective'],blend_word=blend['word'],blend_overall=blend['overall'],view=view,weights=VIEWS[view],power=pw,gamma=g,reg=r,**perf)
            results.append(recipe)
            if view!='old' and (not any(a['view']!='old' for a in results[:-1]) or blend['objective']>max(a['blend_objective'] for a in results[:-1] if a['view']!='old')):
                bestp=p.copy()
        print('powers through',pw,sorted(results,key=lambda a:-a['blend_objective'])[0],flush=True)
    results.sort(key=lambda d:-d['blend_objective'])
    (HERE/'domain.json').write_text(json.dumps(results,indent=2))
    recipe=next(r for r in results if r['view']!='old')
    (HERE/'domain_selected.json').write_text(json.dumps(recipe,indent=2))
    np.savez(HERE/'domain_dev.npz',p=bestp,ids=dev_ids,labels=carrier.LABELS)
    tr=np.flatnonzero(y>=0)
    transforms=[domain.transforms(v[tr],y[tr],who[tr],recipe['power']) for v in x]
    ref=[domain.apply(v[tr],t) for v,t in zip(x,transforms)]
    k=domain.kernels(ref,ref,recipe['weights'],recipe['gamma'])
    a,b=carrier.fit(k,np.arange(len(tr)),y[tr],recipe['reg'])
    ck=dict(transforms=transforms,weights=recipe['weights'],gamma=recipe['gamma'],refs=ref,head=(a,b))
    joblib.dump(ck,HERE/'domain.joblib',compress=3)
    test=inputs(args,'test')
    xt=[domain.apply(v,t) for v,t in zip(test,transforms)]
    kt=domain.kernels(xt,ref,recipe['weights'],recipe['gamma'])
    prob=carrier.score(kt,a,b)
    np.savez(HERE/'domain_test.npz',p=prob,ids=np.load(args.id_dir/'test_ids.npy'),labels=carrier.LABELS)
    print('Full fit and unscored probabilities saved.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--bb',type=Path,default=Path('work/model_cache/bb.npy'))
    p.add_argument('--id-dir',type=Path,default=Path('work/named_refits'))
    p.add_argument('--manifest',type=Path,default=Path('/Users/xiang1err_/Desktop/data/manifest.csv'))
    p.add_argument('--splits',type=Path,default=Path('outputs/EchoSpeak/experiment/splits.json'))
    p.add_argument('--atlas',type=Path,default=Path('work/echo89/atlas_dev.npz'))
    p.add_argument('--old-code',type=Path,default=Path('outputs/EchoSpeak-8-9/code'))
    with threadpool_limits(1):
        run(p.parse_args())
