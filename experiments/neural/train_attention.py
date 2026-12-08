"""Speaker-disjoint development and label-blind evaluation probability export."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from temporal_attention import LABELS, SNAPSHOTS, features, predict, train

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def stage(a, split):
    ids = np.load(a.features / (split + '_ids.npy'))
    x = features(np.load(a.features / (split + '_image_cnn.npy')), np.load(a.features / (split + '_directional.npy')))
    return ids, x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--features', type=Path, default=ROOT/'work/named_refits')
    ap.add_argument('--manifest', type=Path, default=Path('/Users/xiang1err_/Desktop/data/manifest.csv'))
    ap.add_argument('--splits', type=Path, default=ROOT/'outputs/EchoSpeak/experiment/splits.json')
    ap.add_argument('--out', type=Path, default=HERE)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--seed-offset', type=int, default=0)
    ap.add_argument('--max-epochs', type=int, choices=SNAPSHOTS, default=max(SNAPSHOTS))
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4], help='4 refits on all development people.')
    ap.add_argument('--merge', action='store_true')
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    ids, x = stage(a, 'dev')
    people_groups = json.loads(a.splits.read_text())['validation_users']
    with a.manifest.open(newline='') as f:
        rows = list(csv.DictReader(f))
    people = np.array([rows[i]['participant'] for i in ids])
    y = np.array([LABELS.index(rows[i]['label']) if rows[i]['label'] in LABELS else -1 for i in ids])
    keep = y >= 0
    assert all(rows[i]['probe'] == 'on' for i in ids)
    assert set(people) == set(sum(people_groups, [])) and len(ids) == len(np.unique(ids))
    for fold in a.folds if not a.merge else []:
        if fold == 4:
            fit = keep
            query_ids, query_x = stage(a, 'test')
            def save(epoch, model):
                ckpt = a.out / f'attention_{epoch}.pt'
                torch.save({'labels': LABELS, 'model': model.state_dict(), 'epoch': epoch}, ckpt)
                p = predict(model, query_x)
                np.savez_compressed(a.out / f'test_{epoch}.npz', ids=query_ids, labels=LABELS, p=p)
                print('full', epoch, flush=True)
        else:
            val = np.isin(people, people_groups[fold])
            fit = (~val) & keep
            assert set(people[fit]).isdisjoint(set(people[val]))
            def save(epoch, model):
                p = predict(model, x[val])
                np.savez_compressed(a.out / f'fold{fold}_{epoch}.npz', ids=ids[val], labels=LABELS, p=p)
                print('fold', fold, 'epoch', epoch, flush=True)
        train(x[fit], y[fit], people[fit], fold, save, a.threads, a.seed_offset, a.max_epochs)
    if a.merge:
        for epoch in (ep for ep in SNAPSHOTS if ep <= a.max_epochs):
            p = np.zeros((len(ids), 8), dtype='f4')
            for fold, group in enumerate(people_groups):
                val = np.isin(people, group)
                with np.load(a.out / f'fold{fold}_{epoch}.npz') as m:
                    np.testing.assert_array_equal(m['ids'], ids[val])
                    p[val] = m['p']
            np.testing.assert_allclose(p.sum(1), 1., atol=1e-6)
            np.savez_compressed(a.out / f'dev_{epoch}.npz', p=p, ids=ids, labels=LABELS)
            pred = p.argmax(1)
            word = keep & (y < 4)
            print(epoch, int((pred[keep] == y[keep]).sum()), int((pred[word] == y[word]).sum()), flush=True)


if __name__ == '__main__':
    main()
