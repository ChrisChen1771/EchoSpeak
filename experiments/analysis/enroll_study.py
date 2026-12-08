"""Select enrollment regularization on development S2 clips, evaluate separately on test S2."""
import argparse,csv,itertools,json,sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from selection import stage_meta,measures
from personal import embedded,kernel,enroll,adapt

def slice_sessions(y,who,rows,shots):
    session=np.array([x['session'] for x in rows])
    trial=np.array([int(x['trial']) for x in rows])
    splits=[]
    for person in sorted(set(who[session=='S1'])&set(who[session=='S2'])):
        first=(who==person)&(session=='S1')
        refs=[]
        for label in range(8):
            which=np.flatnonzero(first&(y==label))
            refs.extend(which[np.argsort(trial[which])][:shots])
        held=np.flatnonzero((who==person)&(session=='S2')&(y>=0))
        assert len(held)==80 and len(refs)==shots*8
        splits.append((person,np.array(refs),held))
    return splits

def run(a):
    ds=np.load(a.pred)
    p=ds['p']; ids=ds['ids']; labels=list(ds['labels'])
    y,who,rows=stage_meta(a.manifest,ids,labels)
    np.testing.assert_array_equal(ids,np.load(a.cache/f'{a.stage}_ids.npy'))
    x=embedded(np.load(a.cache/f'{a.stage}_image_cnn.npy'),np.load(a.cache/f'{a.stage}_directional.npy'))
    sets={s:slice_sessions(y,who,rows,s) for s in (1,3,5,10)}
    def check(shots,params,detail=False):
        allp=[];inds=[];by_speaker={}
        for person,refs,held in sets[shots]:
            profile=enroll(x[refs],p[refs],y[refs],params)
            pr=adapt(x[held],p[held],profile)
            allp.append(pr);inds.extend(held)
            if detail:
                by_speaker[person]={'cold':measures(p[held],y[held],who[held]),'enrolled':measures(pr,y[held],who[held])}
        indices=np.array(inds)
        out=measures(np.concatenate(allp),y[indices],who[indices])
        return (out,by_speaker,indices,np.concatenate(allp)) if detail else out
    if a.stage=='dev':
        params=list(itertools.product((.15,.6,1.5),(.035,.18,.65),(0.,.55,1.,1.5)))
        rank=[]
        for s in params:
            measures_each=[check(n,s)['criterion'] for n in sets]
            rank.append({'parameters':s,'mean':float(np.mean(measures_each)),'by_size':measures_each})
        choice=max(rank,key=lambda v:v['mean'])
        (a.out/'enrollment_recipe.json').write_text(json.dumps({'selected':choice,'settings':rank,'shot_sizes':[1,3,5,10]},indent=2))
    else:
        choice=json.loads((a.out/'enrollment_recipe.json').read_text())['selected']
    results={}
    for n in sets:
        m,people,ind,pred=check(n,choice['parameters'],True)
        results[str(n)]={'cold':measures(p[ind],y[ind],who[ind]),'enrolled':m,'speakers':people}
        np.savez_compressed(a.out/f'{a.stage}_enroll_{n}.npz',ids=ids[ind],p=pred,labels=labels,y=y[ind],people=who[ind])
    (a.out/f'{a.stage}_enrollment.json').write_text(json.dumps(results,indent=2))
    print(a.stage,choice,'cold and enrolled',[(n,v['cold']['overall'],v['enrolled']['overall']) for n,v in results.items()])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','cache','pred','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--stage',required=True,choices=('dev','test'))
    a=parser.parse_args()
    with threadpool_limits(limits=1,user_api='blas'):
        run(a)
