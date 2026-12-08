"""Classify a cued three-second EchoSpeak WAV, or enroll a speaker from an earlier session."""
import argparse
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'code'),str(HERE/'EchoSpeak/src')]
from echospeak.config import Config
from echospeak.audio import open_wav_frames
from echospeak.streaming import clip_windows
from echospeak.image_cnn import features as doppler_features
from echospeak.temporal_cnn import features as directional_features
from personal import embedded,enroll,adapt

class DemoModel:
    def __init__(self,root=HERE,model_dir=None,previous=False):
        self.package=root
        self.run=json.loads((root/'model.json').read_text())
        self.classes=self.run['labels']
        self.n_commands=4
        self.cfg=Config()
        self.cfg.data.window_s=3.
        self.cfg.data.eval_offset_s=0.
        self.cfg.data.edge_margin_s=0.
        self.cfg.train.tta_shifts_s=[0.]
        self.cfg.data.commands=self.classes[:4]
        self.cfg.data.non_commands=self.classes[4:]
        self.gate=self.cfg.gate
        self.gate.threshold=self.run['previous_threshold'] if previous else self.run['threshold']
        m=model_dir if model_dir is not None else root/'models'
        self.weights={'previous':1.} if previous else self.run['weights']
        self.loaders={}
        if any(self.weights.get(k) for k in ('previous','margin','multiview')):
            self.kernels=joblib.load(m/'prior.joblib')
        if self.weights.get('margin'):
            self.margin=joblib.load(m/'margin.joblib')
        # New modules are imported only for the branches in the final blend.
        for name in ('elastic','carrier','neural','pretrain'):
            if self.weights.get(name):
                import importlib
                adapter=importlib.import_module(name+'_runtime')
                self.loaders[name]=adapter.load(m)

        if self.weights.get('multiview'):
            from multiview_runtime import load
            self.multiview=load(m)

    def score(self,bb,*,get_embedding=False):
        bb=np.asarray(bb)
        if bb.ndim==2: bb=bb[None]
        if bb.ndim!=3 or bb.shape[1:]!=(8,1500) or not np.iscomplexobj(bb):
            raise ValueError('Expected a batch of three-second complex probe windows')
        image=doppler_features(bb)
        direction=directional_features(bb,directional=True)
        branches={}
        if any(self.weights.get(k) for k in ('previous','margin','multiview')):
            from prior_models import cross,prior
            ka,kr=cross(image,direction,self.kernels)
            if self.weights.get('previous'):
                branches['previous']=prior(ka,kr,self.kernels)
            if self.weights.get('multiview'):
                branches['multiview']=self.multiview(image,direction,self.kernels,ka,kr)
            if self.weights.get('margin'):
                from margin_model import predict
                branches['margin']=predict(ka,kr,self.margin)
        for name,func in self.loaders.items():
            branches[name]=func(bb,image,direction)
        p=sum(self.weights[name]*part.astype('f8') for name,part in branches.items())
        if p.shape!=(len(bb),8) or not np.isfinite(p).all() or np.max(abs(1.-p.sum(1)))>3.e-5:
            raise ValueError('Invalid output from classifier')
        return (p,embedded(image,direction)) if get_embedding else p

    def predict_windows(self,bb): return self.score(bb)

    def read_wav(self,path):
        with open_wav_frames(path) as (rate,n,read):
            if abs(n/rate-3.)>.05:
                raise ValueError('Expected a three-second EchoSpeak recording-kit WAV')
            return clip_windows(read(0,n),rate,self.cfg)[0]

    def enroll_file(self,manifest,person,session,shots,dest):
        with manifest.open() as f: rows=list(csv.DictReader(f))
        subset=[r for r in rows if r['participant']==person and r['session']==session and r['probe']=='on']
        if not subset: raise ValueError(f'No probe-on recordings for {person} in {session}')
        x=[];p=[];y=[]
        for i,label in enumerate(self.classes):
            chosen=sorted((r for r in subset if r['label']==label),key=lambda r:int(r['trial']))[:shots]
            if len(chosen)!=shots: raise ValueError(f'Need {shots} recordings of {label} in enrollment session')
            xs=np.stack([self.read_wav(manifest.parent/r['clip']) for r in chosen])
            prob,emb=self.score(xs,get_embedding=True)
            x.append(emb);p.append(prob);y.extend([i]*len(chosen))
        profile=enroll(np.concatenate(x),np.concatenate(p),np.array(y),self.run['enrollment'])
        profile.update(version=self.run['version'],labels=np.array(self.classes),shots=shots)
        # Refuse overwriting profiles inadvertently.
        with dest.open('xb') as f:np.savez_compressed(f,**profile)
        print(f'Created {dest} using {shots} earlier-session clips for each of eight labels.')

def main():
    pa=argparse.ArgumentParser(description=__doc__)
    group=pa.add_mutually_exclusive_group(required=True)
    group.add_argument('--wav',type=Path)
    group.add_argument('--live',action='store_true',help='display predictions from the laptop microphone')
    group.add_argument('--enroll',type=Path,metavar='MANIFEST.CSV')
    pa.add_argument('--previous',action='store_true',help='Compare the earlier demo checkpoint on a WAV or in display-only mode')
    pa.add_argument('--models',type=Path,help='Use a model directory made by refit.py')
    pa.add_argument('--participant')
    pa.add_argument('--session',default='S1')
    pa.add_argument('--shots',type=int,choices=(1,3,5,10),default=3)
    pa.add_argument('--save-profile',type=Path)
    pa.add_argument('--profile',type=Path,help='Optional enrolled profile to use for a cued WAV')
    args=pa.parse_args()
    if args.enroll and (not args.participant or not args.save_profile):
        pa.error('--enroll requires --participant and --save-profile')
    if args.previous and (args.profile or args.enroll): pa.error('Enrolled mode uses the selected model')
    if args.profile and not args.wav: pa.error('Use --profile with --wav')
    torch.set_num_threads(2)
    model=DemoModel(model_dir=args.models,previous=args.previous)
    try:
        if args.enroll:
            model.enroll_file(args.enroll,args.participant,args.session,args.shots,args.save_profile)
        elif args.live:
            from echospeak.live import run_live
            run_live(model,threshold=model.gate.threshold,action='none',gui=False)
        else:
            bb=model.read_wav(args.wav)
            if args.profile:
                with np.load(args.profile,allow_pickle=False) as z:
                    if str(z['version'])!=model.run['version'] or list(z['labels'])!=model.classes:
                        raise ValueError('Profile belongs to a different model version')
                    base,features=model.score(bb,get_embedding=True)
                    p=adapt(features,base,z)[0]
            else:
                p=model.score(bb)[0]
            i=p.argmax()
            print(f'Top label  {model.classes[i]}  ·  score {p[i]:.3f}')
            if not args.profile:
                event=model.classes[i] if i<4 and p[i]>=model.gate.threshold else 'no action'
                print(f'Action decision  {event}  ·  threshold {model.gate.threshold:.2f}')
    except (OSError,ValueError) as e:
        pa.exit(1,f'{e}\n')

if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'): main()
