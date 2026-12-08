"""Score the locked recipe, export paired predictions, and draw labeled confusion matrices."""
import csv,json,argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from selection import stage_meta,collect,pool,gate_counts,measures

def confusion(p,y,n):
    valid=y>=0
    return np.bincount(y[valid]*n+p[valid].argmax(1),minlength=n*n).reshape(n,n)

def breakdown(p0,p,y,who):
    metrics={}
    for name,mask in [('pooled',np.ones(len(y),bool))]+[(u,who==u) for u in np.unique(who)]:
        base=measures(p0,y,who,mask)
        new=measures(p,y,who,mask)
        b=p0.argmax(1)==y
        w=p.argmax(1)==y
        pairs={}
        for label,which in [('words',(y>=0)&(y<4)),('overall',y>=0)]:
            pairs[label]=dict(gained=int((~b&w&which&mask).sum()),lost=int((b&~w&which&mask).sum()))
        metrics[str(name)]={'previous':base,'selected':new,'paired':pairs}
    return metrics

def chart(mats,labels,split,filename):
    figures,axes=plt.subplots(1,2,figsize=(14.8,7.2))
    figures.subplots_adjust(top=.78,bottom=.20,left=.085,right=.985,wspace=.30)
    for ax,mat,caption in zip(axes,mats,['Previous model','Selected model']):
        pct=mat/mat.sum(axis=1,keepdims=True)
        ax.imshow(pct,cmap='Blues',vmin=0,vmax=1)
        for i in range(len(mat)):
            for j in range(len(mat)):
                ax.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if pct[i,j]>.53 else '#172737',fontsize=10,
                        weight='bold' if i==j else 'normal')
        ax.set_xticks(range(len(labels)),labels,rotation=37,ha='right',fontsize=9)
        ax.set_yticks(range(len(labels)),labels,fontsize=9)
        ax.set_xticks(np.arange(-.5,len(labels),1),minor=True);ax.set_yticks(np.arange(-.5,len(labels),1),minor=True)
        ax.grid(which='minor',lw=.7,color='white');ax.tick_params(which='both',length=0)
        for s in ax.spines.values():s.set_visible(False)
        ax.set_title(f"{caption}   ·   {mat.trace()}/{mat.sum()} correct ({100*mat.trace()/mat.sum():.1f}%)",loc='center',fontsize=12)
        ax.set_xlabel('Predicted label',fontsize=10);ax.set_ylabel('Actual label',fontsize=10)
    figures.suptitle(f'EchoSpeak   |   {split}',fontsize=21,x=.06,ha='left',weight='bold',y=.96)
    figures.text(.06,.865,'Each cell counts clips. Darker cells contain a larger share of the actual label’s trials.',fontsize=12)
    figures.text(.06,.035,'Rows sum to '+str(mats[0].sum(1)[0])+' clips each. Exact-word accuracy uses the first four diagonal counts divided by all actual word trials.',fontsize=10)
    figures.savefig(filename,dpi=160,facecolor='white');plt.close(figures)

def run(a):
    locked=json.loads(a.recipe.read_text())
    fam=locked['families']
    weight=locked['selected']['weights']
    new_t=locked['threshold']
    labels=json.loads(a.protocol.read_text())['labels']
    final={}
    conf=[]
    paired=[]
    for split in ['dev','test']:
        cfg=json.loads((a.files/f'{split}_files.json').read_text())
        ids=np.load(a.cache/f'{split}_ids.npy')
        y,who,rows=stage_meta(a.manifest,ids,labels)
        old=collect(cfg['previous'],ids,labels)
        p=pool([v for v in weight if v],[collect(cfg[f],ids,labels) for f,v in zip(fam,weight) if v])
        if split=='dev':
            np.testing.assert_allclose(p,np.load(a.recipe.parent/'dev.npz')['p'],atol=1.e-9)
        else:
            np.savez_compressed(a.recipe.parent/'test.npz',p=p,ids=ids,labels=labels)
        mats=[confusion(q,y,len(labels)) for q in (old,p)]
        for key,mat in zip(('previous','selected'),mats):
            for i,l in enumerate(labels):
                for j,k in enumerate(labels):conf.append([split,key,l,k,int(mat[i,j]),int(mat[i].sum()),float(mat[i,j]/mat[i].sum())])
        for i,r in enumerate(rows):
            paired.append([split,int(ids[i]),who[i],r['session'],r['label'],int(y[i]>=0),labels[old[i].argmax()],labels[p[i].argmax()],float(p[i].max())])
        final[split]=dict(per_person=breakdown(old,p,y,who),gate={'previous':gate_counts(old,y,.84),'selected':gate_counts(p,y,new_t)},
                          matrices={'previous':mats[0].tolist(),'selected':mats[1].tolist()})
        chart(mats,labels,'Development speakers' if split=='dev' else 'Previously evaluated test speakers',a.out/f'{split}-confusion.png')
    for filename,header,table in [('confusion_counts.csv',['split','model','actual','predicted','count','row_total','row_fraction'],conf),('paired_predictions.csv',['split','manifest_index','participant','session','actual','eligible','previous_top1','selected_top1','selected_score'],paired)]:
        with (a.out/filename).open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(header);writer.writerows(table)
    (a.out/'metrics.json').write_text(json.dumps(final,indent=2))
    print({s:(v['per_person']['pooled']['selected'],v['gate']) for s,v in final.items()})

if __name__=='__main__':
    pa=argparse.ArgumentParser(description=__doc__)
    for k in ('recipe','protocol','files','cache','manifest','out'):
        pa.add_argument('--'+k,type=Path,required=True)
    run(pa.parse_args())
