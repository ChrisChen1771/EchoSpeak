"""Refit the selected eight-label classifier on the designated development participants."""
import argparse
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'code'),str(HERE/'EchoSpeak/src')]
from echospeak.config import Config
from echospeak.data import read_manifest,load_basebands
from echospeak.image_cnn import features as doppler_features
from echospeak.temporal_cnn import features as directional_features


def inputs(a,labels):
    rows=read_manifest(a.manifest)
    splits=json.loads(a.splits.read_text())
    train=set(sum(splits['validation_users'],[]))
    if train.intersection(splits['test_users']): raise ValueError('Development and test speaker IDs overlap')
    ids=np.array([i for i,r in enumerate(rows) if r.probe=='on' and r.participant in train and r.label in labels])
    training=[rows[i] for i in ids]
    y=np.array([labels.index(r.label) for r in training])
    who=np.array([r.participant for r in training])
    if set(who)!=train or set(y)!=set(range(8)): raise ValueError('Missing training speakers or labels')
    if a.feature_cache:
        available=np.load(a.feature_cache/'dev_ids.npy')
        positions=np.searchsorted(available,ids)
        np.testing.assert_array_equal(available[positions],ids)
        image=np.load(a.feature_cache/'dev_image_cnn.npy',mmap_mode='r')[positions]
        direction=np.load(a.feature_cache/'dev_directional.npy',mmap_mode='r')[positions]
    else:
        batches=load_basebands(training,Config(),a.out/'baseband-cache')
        bb=np.stack([batches[r.clip] for r in training])
        image=doppler_features(bb)
        direction=directional_features(bb,directional=True)
    return image,direction,y,who,ids,len(splits['validation_users'])


def fit_kernels(image,direction,y,who):
    from echo_kernel import features_batch,TRANSFORMS,train_kernel_sum,distance,solve
    from random_motion import descriptors,similarities,kernel,fit_head
    kr={'view':'aligned','gamma':.24,'augment':True,'reg':.06}
    rr={'scale':2.,'alpha':.1,'view':.8,'equal_speakers':True}
    av=[features_batch(image,direction,t) for t in TRANSFORMS]
    ka=None
    for i,v in enumerate(av):
        for j in range(i,len(av)):
            s=train_kernel_sum([distance(l,r) for l,r in zip(v,av[j])],kr)
            if ka is None: ka=s.copy()
            else: ka+=s
            if i!=j: ka+=s.T
    ka/=len(av)**2
    rs=descriptors(image,direction)
    rk=kernel(similarities(rs,rs),(rr['scale'],rr['alpha'],rr['view']))
    idx=np.arange(len(y));words=np.flatnonzero(y<4)
    model={'aligned':av,'random':rs,'aligned_recipe':kr,'random_recipe':rr,'aligned_coef':solve(ka,y,8,kr['reg']),
           'random_head':fit_head(rk,idx,y,np.arange(8),rr['alpha'],who,True),
           'word_head':(words,*fit_head(rk,words,y,np.arange(4),rr['alpha'],who,True)),
           'rows':idx}
    return model,ka,rk


def fit_neural(image,direction,y,who,folds,path,threads,mix):
    from temporal_attention import features,train,LABELS
    from speaker_metric import describe,train_metric
    x=features(image,direction)
    members=[]
    for member,weight in mix.items():
        if member=='metric':
            mx=describe(x)
            net,prototypes=train_metric(mx,y,who,folds,threads)
            members.append(dict(kind='metric',weight=weight,labels=LABELS,model=net.state_dict(),prototypes=prototypes,input_size=mx.shape[1]))
        else:
            seed_offset={'a':0,'b':101,'c':211}[member[0]]
            expected=int(member[1:])
            def save(epoch,model):
                if epoch==expected:
                    members.append(dict(kind='attention',weight=weight,labels=LABELS,epoch=epoch,model=model.state_dict()))
            train(x,y,who,folds,save,threads,seed_offset=seed_offset,max_epochs=expected)
    torch.save({'members':members,'labels':LABELS},path)


def run(a):
    recipe=json.loads((HERE/'model.json').read_text())
    w=recipe['weights']
    a.out.mkdir(parents=True,exist_ok=False)
    image,direction,y,who,ids,folds=inputs(a,recipe['labels'])
    print(f'Fitting on {len(y)} eligible clips from {len(set(who))} development participants.',flush=True)
    if any(w.get(k) for k in ('previous','margin','multiview')):
        prior,ka,kr=fit_kernels(image,direction,y,who)
        joblib.dump(prior,a.out/'prior.joblib',compress=3)
        if w.get('margin'):
            from margin_model import fit
            c=recipe['margin']
            factor=c['aligned']
            coef,bias=fit(factor*ka+(1-factor)*kr,y,who,c)
            joblib.dump(dict(config=c,coef=coef,bias=bias,labels=recipe['labels'],train_ids=ids),a.out/'margin.joblib')
    if w.get('neural'):
        fit_neural(image,direction,y,who,folds,a.out/'neural_family.pt',a.threads,recipe['neural'])
    if w.get('multiview'):
        (a.out/'multiview.json').write_text(json.dumps(recipe['multiview'],indent=2))
    if w.get('pretrain'):
        from pretrain_runtime import refit
        refit(image,direction,y,who,folds,a.out,recipe['pretrain'])
    print('Saved the refitted classifier to',a.out)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True,help='New model directory')
    ap.add_argument('--splits',type=Path,default=HERE/'experiments/splits.json')
    ap.add_argument('--feature-cache',type=Path,help='Use an existing verified feature cache from this manifest')
    ap.add_argument('--threads',type=int,default=1)
    a=ap.parse_args()
    torch.set_num_threads(a.threads)
    with threadpool_limits(limits=1,user_api='blas'):run(a)
