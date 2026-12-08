"""Run OOF selection for the within-trial spatial-filtering model using train.py."""
from pathlib import Path
import argparse
from threadpoolctl import threadpool_limits
import train
import subspace

if __name__=='__main__':
    train.HERE=Path(__file__).resolve().parent/'subspace'
    train.HERE.mkdir(exist_ok=True)
    train.describe=subspace.describe
    train.VIEWS={'principal':[1,0,0],'aligned':[0,0,1],
                 'mix':[.48,.20,.32],'shape':[.20,.12,.68]}
    parser=argparse.ArgumentParser()
    parser.add_argument('--bb',type=Path,default=Path('work/model_cache/bb.npy'))
    parser.add_argument('--id-dir',type=Path,default=Path('work/named_refits'))
    parser.add_argument('--manifest',type=Path,default=Path('/Users/xiang1err_/Desktop/data/manifest.csv'))
    parser.add_argument('--splits',type=Path,default=Path('outputs/EchoSpeak/experiment/splits.json'))
    with threadpool_limits(1):
        train.run(parser.parse_args())
