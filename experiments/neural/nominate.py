"""Compare neural branches using fixed prior mixture and development labels; export winner."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from neural_family import NeuralFamily
from temporal_attention import LABELS

HERE = Path(__file__).resolve().parent
MEMBERS = {
    'a16': ('.', '16', 'attention'), 'a40': ('.', '40', 'attention'),
    'a80': ('.', '80', 'attention'), 'b40': ('rep1', '40', 'attention'),
    'c40': ('rep2', '40', 'attention'), 'metric': ('.', 'metric', 'metric'),
}
RECIPES = {
    'attention16': {'a16': 1.}, 'attention40': {'a40': 1.},
    'attention80': {'a80': 1.}, 'metric': {'metric': 1.},
    'attention40_three_seed': {'a40': 1/3, 'b40': 1/3, 'c40': 1/3},
    'attention40_metric': {'a40': .5, 'metric': .5},
    'attention40_three_seed_metric': {'a40': 1/6, 'b40': 1/6, 'c40': 1/6, 'metric': .5}
}


def scores(probs, y, people):
    correct = probs.argmax(1) == y
    eligible = y >= 0
    word = eligible & (y < 4)
    values = [np.mean([correct[mask & (people == name)].mean() for name in sorted(set(people))]) for mask in [word, eligible]]
    return {'overall_correct': int(correct[eligible].sum()), 'word_correct': int(correct[word].sum()),
            'speaker_word': float(values[0]), 'speaker_overall': float(values[1]), 'score': float(np.mean(values))}


def prob(weights, stage, where):
    p = 0.
    ids = None
    for name, weight in weights.items():
        folder, code, _ = MEMBERS[name]
        with np.load(where/folder/f'{stage}_{code}.npz') as f:
            if ids is None:
                ids = f['ids']
            np.testing.assert_array_equal(ids, f['ids'])
            np.testing.assert_array_equal(f['labels'], LABELS)
            p = p + weight * f['p'].astype('f8')
    return ids, p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline-dev', type=Path, default=HERE.parent/'echo89/atlas_dev.npz')
    ap.add_argument('--manifest', type=Path, default=Path('/Users/xiang1err_/Desktop/data/manifest.csv'))
    ap.add_argument('--out', type=Path, default=HERE)
    ap.add_argument('--stage', choices=('nominate', 'package'), required=True)
    args = ap.parse_args()
    out = args.out
    if args.stage == 'nominate':
        base = np.load(args.baseline_dev)
        ids = base['ids']
        with args.manifest.open(newline='') as f:
            rows = list(csv.DictReader(f))
        y = np.asarray([LABELS.index(rows[i]['label']) if rows[i]['label'] in LABELS else -1 for i in ids])
        people = np.asarray([rows[i]['participant'] for i in ids])
        rows = {}
        for name, weights in RECIPES.items():
            candidate_ids, p = prob(weights, 'dev', out)
            np.testing.assert_array_equal(candidate_ids, ids)
            rows[name] = dict(alone=scores(p, y, people), blend=scores(.75 * base['p'] + .25 * p, y, people))
        winner = max(rows, key=lambda k: (rows[k]['blend']['score'], -len(RECIPES[k]), rows[k]['alone']['score']))
        result = dict(primary='Mean across speakers of the mean of word and overall accuracy in a fixed 75% previous + 25% candidate blend. Ties favor a smaller number of members then standalone score.', winner=winner, weights=RECIPES[winner], results=rows)
        (out/'neural_selection.json').write_text(json.dumps(result, indent=2)+'\n')
        _, p = prob(RECIPES[winner], 'dev', out)
        np.savez_compressed(out/'dev_family.npz', p=p, ids=ids, labels=LABELS)
        print(winner, result['results'][winner])
    else:
        selected = json.loads((out/'neural_selection.json').read_text())
        names = selected['weights']
        member_states = []
        for name, weight in names.items():
            folder, code, kind = MEMBERS[name]
            path = out/folder/(f'attention_{code}.pt' if kind == 'attention' else 'metric.pt')
            state = torch.load(path, map_location='cpu', weights_only=True)
            member_states.append(dict(kind=kind, weight=weight, **state))
        torch.save(dict(members=member_states, labels=LABELS, selection=selected['winner']), out/'neural_family.pt')
        ids, p = prob(names, 'test', out)
        np.savez_compressed(out/'test_family.npz', p=p, ids=ids, labels=LABELS)


if __name__ == '__main__':
    main()
