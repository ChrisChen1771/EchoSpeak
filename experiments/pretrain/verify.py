"""Check fitted checkpoint probabilities from raw baseband against cached export."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from masked_model import LABELS,MaskedRecognizer

HERE=Path(__file__).resolve().parent


def check(args):
    sys.path.insert(0,str(args.src))
    torch.set_num_threads(2)
    opt=json.loads((HERE/'selection.json').read_text())
    model=MaskedRecognizer([HERE/f'{key}.pt' for key in opt['selected']['members']])
    test=np.load(HERE/'test.npz')
    dev=np.load(HERE/'dev.npz')
    for group,count in ((test,480),(dev,1680)):
        assert tuple(group['labels'])==LABELS
        assert group['p'].shape==(count,len(LABELS))
        assert np.isfinite(group['p']).all() and np.all(group['p']>=0)
        assert np.allclose(group['p'].sum(1),1.,atol=1e-6)
    ix=np.unique(np.linspace(0,len(test['ids'])-1,13).astype(int))
    bb=np.load(args.bb,mmap_mode='r')[test['ids'][ix]]
    p=model.predict_windows(bb)
    max_error=float(np.max(abs(p-test['p'][ix])))
    np.testing.assert_allclose(p,test['p'][ix],atol=4e-6,rtol=1e-5)
    print(f'{len(ix)} loaded baseband checkpoints, maximum probability difference {max_error:.8f}')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--src',type=Path,default=Path('outputs/EchoSpeak-8-9/EchoSpeak/src'))
    p.add_argument('--bb',type=Path,default=Path('work/model_cache/bb.npy'))
    with threadpool_limits(1,user_api='blas'):
        check(p.parse_args())
