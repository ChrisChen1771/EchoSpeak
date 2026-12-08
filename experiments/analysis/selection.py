"""Select a convex ensemble on development speakers, then lock recipe before evaluation."""
from pathlib import Path
from itertools import product
import argparse, csv, json
import numpy as np

FAMILIES=('previous','margin','carrier','elastic','neural','pretrain','multiview')

def stage_meta(manifest,ids,labels):
    with Path(manifest).open() as f:
        rows=list(csv.DictReader(f))
    s=[rows[i] for i in ids]
    y=np.array([labels.index(r['label']) if r['label'] in labels else -1 for r in s])
    who=np.array([r['participant'] for r in s])
    return y,who,s

def collect(path,ids,labels):
    z=np.load(path)
    np.testing.assert_array_equal(z['ids'],ids)
    np.testing.assert_array_equal(z['labels'],labels)
    p=z['p'].astype('f8')
    assert p.shape==(len(ids),len(labels)) and np.isfinite(p).all() and p.min()>=0
    np.testing.assert_allclose(p.sum(1),1.,atol=3e-5)
    return p

def measures(p,y,people,subset=None):
    correct=p.argmax(1)==y
    include=np.ones(len(y),bool) if subset is None else subset
    known=(y>=0)&include
    words=(y<4)&known
    controls=(y>=4)&known
    unique=np.unique(people[known])
    def person(mask):
        return float(np.mean([correct[mask&(people==u)].mean() for u in unique]))
    pw,pa=person(words),person(known)
    return dict(criterion=(pw+pa)/2,person_words=pw,person_overall=pa,
                words=int(correct[words].sum()),overall=int(correct[known].sum()),activities=int(correct[controls].sum()),
                n_words=int(words.sum()),n_all=int(known.sum()))

def pool(weights,models):
    return sum(w*p for w,p in zip(weights,models) if w)

def enumerate_weights(n):
    for w in product(range(5),repeat=n):
        if sum(w)==4:
            yield np.array(w)/4
    yield np.full(n,1/n)

def select(models,y,who,subset=None):
    benchmark=measures(models[0],y,who,subset)
    entries=[]
    for weight in enumerate_weights(len(models)):
        m=measures(pool(weight,models),y,who,subset)
        allowed=m['words']>=benchmark['words'] and m['overall']>=benchmark['overall']
        entries.append(dict(weights=weight.tolist(),**m,allowed=allowed))
    winner=max((r for r in entries if r['allowed']),key=lambda r:(r['criterion'],r['overall'],-sum(bool(w) for w in r['weights'])))
    return winner,entries

def gate_counts(p,y,threshold):
    pred=p.argmax(1)
    word=(y>=0)&(y<4)
    trigger=(pred<4)&(p.max(1)>=threshold)
    return dict(word_correct=int(np.sum(trigger&word&(pred==y))),word_wrong=int(np.sum(trigger&word&(pred!=y))),
                word_abstain=int(np.sum(~trigger&word)),action_false=int(np.sum(trigger&(y>=4))),
                action_n=int(np.sum(y>=4)),omitted_false=int(np.sum(trigger&(y==-1))),omitted_n=int(np.sum(y==-1)))

def threshold(p,y):
    for i in range(101):
        t=i/100
        r=gate_counts(p,y,t)
        if r['action_false']<=.02*r['action_n'] and r['omitted_false']<=.02*r['omitted_n']:
            return t
    return 1.

def read_inputs(a):
    cfg=json.loads(a.inputs.read_text())
    protocol=json.loads(a.protocol.read_text())
    labels=protocol['labels']
    ids=np.load(a.ids)
    y,who,_=stage_meta(a.manifest,ids,labels)
    models=[collect(cfg[f],ids,labels) for f in FAMILIES]
    return labels,ids,y,who,models

def main(a):
    labels,ids,y,who,models=read_inputs(a)
    chosen,entries=select(models,y,who)
    weights=chosen['weights']
    pred=pool(weights,models)
    result=dict(families=FAMILIES,selected=chosen,threshold=threshold(pred,y),
        individual={f:measures(p,y,who) for f,p in zip(FAMILIES,models)},candidates=entries,stability=[])
    for group in json.loads(a.splits.read_text())['validation_users']:
        outside=~np.isin(who,group)
        fit,_=select(models,y,who,outside)
        m=measures(pool(fit['weights'],models),y,who,~outside)
        base=measures(models[0],y,who,~outside)
        result['stability'].append(dict(held_group=group,weights=fit['weights'],held=m,baseline=base))
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/'recipe.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(a.out/'dev.npz',ids=ids,labels=labels,p=pred)
    print(chosen, 'threshold', result['threshold'])

if __name__=='__main__':
    pa=argparse.ArgumentParser(description=__doc__)
    for k in ['manifest','ids','inputs','protocol','splits','out']:
        pa.add_argument('--'+k,type=Path,required=True)
    main(pa.parse_args())
