"""Same-speaker folds, eligibility and optimization for matched masked pretraining and scratch."""
import argparse
import copy
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from masked_model import Denoiser,LABELS,features,predict_features,supervised_augment

HERE=Path(__file__).resolve().parent
EPOCHS_PRE=72
EPOCHS_TUNE=36
CHECKS=(18,36)
SEED=87391
VARIANTS=('scratch18','scratch36','pre18','pre36')


def metrics(p,y,users):
    idx=p.argmax(1)
    keep=y>=0
    words=keep&(y<4)
    correct=(idx==y)
    def pm(m):return float(np.mean([correct[m&(users==u)].mean() for u in np.unique(users)]))
    pw,pa=pm(words),pm(keep)
    return {'word_correct':int(correct[words].sum()),'overall_correct':int(correct[keep].sum()),
            'word_accuracy':float(correct[words].mean()),'accuracy':float(correct[keep].mean()),
            'person_word':pw,'person_overall':pa,'objective':.5*(pw+pa)}


def pretrain(net,x,seed):
    torch.manual_seed(seed+129)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.02)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,EPOCHS_PRE,eta_min=.00015)
    curve={}
    clean=net.norm(x)
    for epoch in range(1,EPOCHS_PRE+1):
        net.train()
        loss_sum=0.
        for ix in torch.randperm(len(x)).split(96):
            optimizer.zero_grad(set_to_none=True)
            loss=net.reconstruction_loss(clean[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.5)
            optimizer.step();loss_sum+=float(loss.detach())*len(ix)
        schedule.step()
        if epoch in (1,18,36,72):curve[epoch]=loss_sum/len(x)
    return curve


def classify(net,x,y,who,seed,save_epochs):
    # Reset the RNG for identical downstream mini-batches and corruptions between arms.
    torch.manual_seed(seed+271)
    rng=np.random.default_rng(seed+271)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00145,weight_decay=.045)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,EPOCHS_TUNE,eta_min=.00013)
    clean=net.norm(x)
    partner={(lab,u):np.flatnonzero((y==lab)&(who!=u)) for lab,u in sorted(set(zip(y,who)))}
    yt=torch.from_numpy(y)
    keep={}
    for epoch in range(1,EPOCHS_TUNE+1):
        net.train()
        mates=np.arange(len(y))
        for (lab,u),pool in partner.items():
            chosen=np.flatnonzero((y==lab)&(who==u)&(rng.random(len(y))<.38))
            if len(chosen) and len(pool):mates[chosen]=rng.choice(pool,len(chosen))
        for ix in torch.randperm(len(x)).split(80):
            alpha=torch.rand(len(ix),1,1)*.38
            batch=(1-alpha)*clean[ix]+alpha*clean[mates[ix.numpy()]]
            optimizer.zero_grad(set_to_none=True)
            logits=net.logits(supervised_augment(batch))
            loss=F.cross_entropy(logits,yt[ix],label_smoothing=.065)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.5)
            optimizer.step()
        schedule.step()
        if epoch in save_epochs:keep[epoch]=copy.deepcopy(net.state_dict())
        if epoch>=max(save_epochs):break
    return keep


def train_fold(x,y,users,fold,arms):
    seed=SEED+fold*97
    torch.manual_seed(seed)
    t=torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float32)
    original=Denoiser()
    original.center.copy_(t.mean((0,1),keepdim=True))
    original.scale.copy_(t.std((0,1),keepdim=True).clamp_min(.09))
    stored={}
    curve={}
    for arm in ('pre','scratch'):
        marks=[e for e in CHECKS if f'{arm}{e}' in arms]
        if not marks:continue
        net=copy.deepcopy(original)
        if arm=='pre':
            curve=pretrain(net,t,seed)
        for e,state in classify(net,t,y,users,seed,marks).items():
            stored[f'{arm}{e}']=state
    return stored,curve


def fcache(cache,s):
    return features(np.load(cache/f'{s}_image_cnn.npy',mmap_mode='r'),np.load(cache/f'{s}_directional.npy',mmap_mode='r'))


def study(args):
    torch.set_num_threads(args.threads)
    records=list(csv.DictReader(args.manifest.open()))
    split=json.loads(args.splits.read_text())
    ids=np.load(args.cache/'dev_ids.npy')
    assert all(records[i]['probe']=='on' for i in ids)
    who=np.array([records[i]['participant'] for i in ids])
    y=np.array([LABELS.index(records[i]['label']) if records[i]['label'] in LABELS else -1 for i in ids])
    x=fcache(args.cache,'dev')
    base=np.load(args.incumbent)
    assert np.array_equal(base['ids'],ids) and tuple(base['labels'])==LABELS
    p={k:np.zeros((len(y),len(LABELS)),'f4') for k in VARIANTS}
    logs=[]
    t0=time.monotonic()
    for fold,users in enumerate(split['validation_users']):
        torch.set_num_threads(2 if fold==0 else args.threads)
        va=np.isin(who,users)
        tr=(~va)&(y>=0)
        assert not set(who[va])&set(who[tr]) and set(y[tr])==set(range(8))
        saved=HERE/f'fold_{fold}.npz'
        if saved.exists():
            dat=np.load(saved); assert np.array_equal(dat['ids'],ids[va])
            for k in VARIANTS:p[k][va]=dat[k]
            curve=json.loads(str(dat['curve']))
        else:
            store,curve=train_fold(x[tr],y[tr],who[tr],fold,VARIANTS)
            for k,state in store.items():
                n=Denoiser();n.load_state_dict(state)
                p[k][va]=predict_features(n,x[va])
            np.savez(saved,ids=ids[va],curve=json.dumps(curve),**{k:v[va] for k,v in p.items()})
        logs.append({'fold':fold,'pretrain_and_finetune_clips':int(tr.sum()),'train_speakers':sorted(set(who[tr])),'validation_speakers':users,'masked_loss':curve})
        print('fold',fold,'elapsed',round(time.monotonic()-t0,1),'masked loss',curve,flush=True)
    candidates={k:(k,) for k in VARIANTS}
    candidates['pre_snapshots']=('pre18','pre36')
    candidates['mixed36']=('pre36','scratch36')
    rows=[]
    for name,members in candidates.items():
        pred=np.mean([p[m] for m in members],axis=0)
        blend=.75*base['p']+.25*pred
        rows.append({'name':name,'members':members,'standalone':metrics(pred,y,who),'blend25':metrics(blend,y,who)})
        np.savez(HERE/f'dev_{name}.npz',p=pred,ids=ids,labels=LABELS)
    rows.sort(key=lambda r:(-r['blend25']['objective'],len(r['members']),-r['standalone']['objective']))
    chosen=rows[0]
    recipe={'selected':chosen,'development':rows,'folds':logs,'pretrain_epochs':EPOCHS_PRE,'fine_tune_epochs':EPOCHS_TUNE,'seed':SEED}
    (HERE/'selection.json').write_text(json.dumps(recipe,indent=2))
    print('Locked',chosen,flush=True)
    np.savez(HERE/'dev.npz',p=np.mean([p[m] for m in chosen['members']],axis=0),ids=ids,labels=LABELS)
    tr=y>=0
    store,_=train_fold(x[tr],y[tr],who[tr],4,chosen['members'])
    test=fcache(args.cache,'test'); test_ids=np.load(args.cache/'test_ids.npy')
    out=[]
    for member in chosen['members']:
        state=store[member]
        torch.save({'weights':state,'labels':LABELS},HERE/f'{member}.pt')
        net=Denoiser();net.load_state_dict(state)
        out.append(predict_features(net,test))
    test_p=np.mean(out,axis=0)
    assert np.isfinite(test_p).all() and np.allclose(test_p.sum(1),1,atol=1e-5)
    np.savez(HERE/'test.npz',p=test_p,ids=test_ids,labels=LABELS)
    print('Full model and unscored probabilities ready',round(time.monotonic()-t0,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=Path('work/named_refits'))
    p.add_argument('--manifest',type=Path,default=Path('/Users/xiang1err_/Desktop/data/manifest.csv'))
    p.add_argument('--splits',type=Path,default=Path('outputs/EchoSpeak/experiment/splits.json'))
    p.add_argument('--incumbent',type=Path,default=Path('work/echo89/atlas_dev.npz'))
    p.add_argument('--threads',type=int,default=1)
    with threadpool_limits(1,user_api='blas'):
        study(p.parse_args())
