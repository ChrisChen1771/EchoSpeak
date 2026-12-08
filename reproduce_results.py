"""Rebuild the locked comparison from the included out-of-fold and test predictions."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
EXP=HERE/'experiments'
sys.path.insert(0,str(EXP/'analysis'))
from selection import FAMILIES,collect,pool,measures,stage_meta,select,threshold,gate_counts

def main():
    labels=json.loads((EXP/'protocol.json').read_text())['labels']
    model=json.loads((HERE/'model.json').read_text())
    metrics=json.loads((HERE/'metrics.json').read_text())
    weights=[model['weights'].get(f,0.) for f in FAMILIES]
    for stage in ('dev','test'):
        ids=np.load(EXP/'predictions'/f'{stage}_previous.npz')['ids']
        y,people,_=stage_meta(EXP/'trials.csv',ids,labels)
        models=[collect(EXP/'predictions'/f'{stage}_{family}.npz',ids,labels) for family in FAMILIES]
        if stage=='dev':
            selection,_=select(models,y,people)
            np.testing.assert_allclose(selection['weights'],weights)
        p=pool(weights,models)
        m=measures(p,y,people)
        assert m==metrics[stage]['per_person']['pooled']['selected']
        gate=model['threshold']
        if stage=='dev':
            assert threshold(p,y)==gate
        assert gate_counts(p,y,gate)==metrics[stage]['gate']['selected']
        kept=y>=0
        cm=np.bincount(y[kept]*8+p[kept].argmax(1),minlength=64).reshape(8,8)
        np.testing.assert_array_equal(cm,metrics[stage]['matrices']['selected'])
        print(f"{stage:4}  {m['words']}/{m['n_words']} exact words,  {m['overall']}/{m['n_all']} all labels")
    print('Recipe, held-speaker predictions, confusion counts and gates verified.')

if __name__=='__main__':
    main()
