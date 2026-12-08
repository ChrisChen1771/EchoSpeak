"""Fit the cross-speaker metric using the locked person folds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from speaker_metric import describe, predict_metric, train_metric
from temporal_attention import LABELS
from train_attention import HERE, ROOT, stage


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--features', type=Path, default=ROOT/'work/named_refits')
    ap.add_argument('--manifest', type=Path, default=Path('/Users/xiang1err_/Desktop/data/manifest.csv'))
    ap.add_argument('--splits', type=Path, default=ROOT/'outputs/EchoSpeak/experiment/splits.json')
    ap.add_argument('--out', type=Path, default=HERE)
    args = ap.parse_args()
    ids, x = stage(args, 'dev')
    x = describe(x)
    groups = json.loads(args.splits.read_text())['validation_users']
    with args.manifest.open(newline='') as f:
        rows = list(csv.DictReader(f))
    people = np.array([rows[i]['participant'] for i in ids])
    y = np.array([LABELS.index(rows[i]['label']) if rows[i]['label'] in LABELS else -1 for i in ids])
    keep = y >= 0
    oof = np.zeros((len(ids), 8), dtype='f4')
    for fold, group in enumerate(groups):
        val = np.isin(people, group)
        fit = (~val) & keep
        assert set(people[fit]).isdisjoint(set(people[val]))
        model, centers = train_metric(x[fit], y[fit], people[fit], fold)
        oof[val] = predict_metric(model, centers, x[val])
        print('metric fold', fold, flush=True)
    np.testing.assert_allclose(oof.sum(1), 1., atol=1e-6)
    np.savez_compressed(args.out/'dev_metric.npz', ids=ids, labels=LABELS, p=oof)
    pred = oof.argmax(1)
    word = keep & (y < 4)
    print('metric counts', int((pred[keep] == y[keep]).sum()), int((pred[word] == y[word]).sum()), flush=True)
    model, centers = train_metric(x[keep], y[keep], people[keep], len(groups))
    torch.save({'labels':LABELS, 'model':model.state_dict(), 'prototypes':centers, 'input_size':x.shape[1]}, args.out/'metric.pt')
    test_ids, tx = stage(args, 'test')
    np.savez_compressed(args.out/'test_metric.npz', ids=test_ids, labels=LABELS, p=predict_metric(model, centers, describe(tx)))


if __name__ == '__main__':
    main()
