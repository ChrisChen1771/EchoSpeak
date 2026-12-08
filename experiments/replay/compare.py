"""Paired offline replay of the fixed demo and previous gate on identical continuous takes."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def batch_id(windows):
    return hashlib.blake2b(np.asarray(windows).tobytes(order='C'), digest_size=16).digest()


class PairedScorer:
    def __init__(self, model, prior_support):
        self.model = model
        self.prior_support = prior_support
        self.history = []
        self.first_window_check = None
        self.cursor = 0

    def current(self, windows):
        from echospeak.image_cnn import features as image
        from echospeak.temporal_cnn import features as directional
        import prior_models
        support = getattr(self.model, 'kernels', None)
        if support is None:
            support = self.prior_support
        cross_fn = prior_models.cross
        captured = []
        def capture(*args, **kwargs):
            kernels = cross_fn(*args, **kwargs)
            captured.append(kernels)
            return kernels
        with patch.object(prior_models, 'cross', capture):
            p = self.model.predict_windows(windows)
        if captured:
            if len(captured) != 1:
                raise RuntimeError('Expected one shared previous kernel calculation per batch.')
            ka, kr = captured[0]
        else:
            ka, kr = cross_fn(image(windows), directional(windows, directional=True), support)
        previous = prior_models.prior(ka, kr, support)
        if previous.shape != p.shape or not np.allclose(previous.sum(1), 1., atol=1e-5):
            raise ValueError('Invalid previous-model probabilities.')
        if not self.history:
            # Independently rebuild all five prior predictions on a real replay window.
            # This tests that instrumentation captures the prior on the identity view
            # while the selected model still averages its transformed query paths.
            if self.model.weights.get('multiview') and set(k for k,w in self.model.weights.items() if w) == {'neural','previous','multiview'}:
                from echo_kernel import adjust
                from multiview import FAMILIES, VIEWS
                recipe=json.loads((self.model.package/'models'/'multiview.json').read_text())
                one=windows[:1]
                im=image(one)
                dr=directional(one,directional=True)
                vv=[]
                for name in FAMILIES[recipe['family']]:
                    tf=VIEWS[name]
                    kv=cross_fn(adjust(im,tf),adjust(dr,tf),support)
                    vv.append(prior_models.prior(*kv,support))
                assert recipe['pool']=='probs' and len(vv)==5
                mean_views=np.mean(vv,axis=0)
                neural=self.model.loaders['neural'](one,im,dr)
                w=self.model.weights
                combined=w['previous']*vv[0]+w['neural']*neural+w['multiview']*mean_views
                checks=dict(independent_view_count=len(vv), selected_max_abs=float(np.max(abs(combined-p[:1]))),
                            previous_max_abs=float(np.max(abs(vv[0]-previous[:1]))),
                            five_view_vs_identity_max_abs=float(np.max(abs(mean_views-vv[0]))))
                if checks['selected_max_abs']>2e-4 or checks['previous_max_abs']>2e-4:
                    raise ValueError(f'Independent first-window check failed {checks}')
                self.first_window_check=checks
        self.history.append((batch_id(windows), np.array(previous, copy=True)))
        return p

    def previous(self, windows):
        signature, values = self.history[self.cursor]
        self.cursor += 1
        if signature != batch_id(windows):
            raise RuntimeError('The previous model received different windows.')
        return values


def view(model, predict, threshold):
    return SimpleNamespace(cfg=model.cfg, gate=SimpleNamespace(threshold=threshold,
                           min_consecutive=model.gate.min_consecutive, cooldown_s=model.gate.cooldown_s),
                           n_commands=model.n_commands, classes=model.classes, predict_windows=predict)


def combine(results, mode):
    per = [d[mode] for d in results]
    output = {'by_class': {}, 'events': sum((d['events'] for d in per), []),
              'skipped': sum((d['skipped'] for d in per), [])}
    for label in ('ALL', *per[0]['by_class']):
        fields = ['events', 'windows', 'takes', 'observed_seconds', 'effective_seconds']
        subset = [s['overall'] if label == 'ALL' else s['by_class'][label] for s in per]
        totals = {k: sum(r[k] for r in subset) for k in fields}
        totals['events_per_minute'] = 60. * totals['events'] / totals['effective_seconds'] if totals['effective_seconds'] else None
        if label == 'ALL':
            output['overall'] = totals
        else:
            output['by_class'][label] = totals
    for k in ('hop_seconds', 'window_seconds', 'edge_trim_seconds', 'gate', 'denominator'):
        output[k] = per[0][k]
        assert all(s[k] == output[k] for s in per)
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--package', type=Path, default=ROOT/'outputs/EchoSpeak-demo-followup')
    ap.add_argument('--old-package', type=Path, default=ROOT/'outputs/EchoSpeak-8-9')
    ap.add_argument('--manifest', type=Path, default=Path('/Users/xiang1err_/Desktop/data/manifest.csv'))
    ap.add_argument('--splits', type=Path, default=ROOT/'outputs/EchoSpeak/experiment/splits.json')
    ap.add_argument('--prior-support', type=Path, default=ROOT/'work/further_study/prior.joblib')
    ap.add_argument('--out', type=Path, default=HERE)
    ap.add_argument('--person', nargs='+', help='Optional processing subset; aggregate only the listed people.')
    ap.add_argument('--aggregate', action='store_true', help='Only aggregate completed result files by participant.')
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    people = args.person or json.loads(args.splits.read_text())['test_users']
    if not args.aggregate:
        sys.path.insert(0, str(args.package))
        from predict import DemoModel
        from echospeak.replay import replay_negatives
        from echospeak.data import read_manifest
        torch.set_num_threads(1)
        model = DemoModel(args.package)
        old_key = '_'.join(model.classes[:model.n_commands])
        old_threshold = json.loads((args.old_package/'thresholds.json').read_text())[old_key]['threshold']
        support = None if hasattr(model, 'kernels') else joblib.load(args.prior_support)
        clips = read_manifest(args.manifest)
        with threadpool_limits(limits=1, user_api='blas'):
            for person in people:
                start = time.monotonic()
                subset = [c for c in clips if c.participant == person]
                paired = PairedScorer(model, support)
                current = replay_negatives(view(model, paired.current, model.gate.threshold), subset, hop_s=.1)
                old = replay_negatives(view(model, paired.previous, old_threshold), subset, hop_s=.1)
                if len(paired.history) != paired.cursor:
                    raise ValueError('Different counts of replay batches.')
                for label in current['by_class']:
                    for field in ('windows', 'takes', 'effective_seconds', 'observed_seconds'):
                        if current['by_class'][label][field] != old['by_class'][label][field]:
                            raise ValueError('Exposure mismatch.')
                record = dict(participant=person, previous=old, selected=current,
                              matched_batches=paired.cursor, first_window_check=paired.first_window_check, elapsed_seconds=round(time.monotonic()-start, 2))
                (args.out/(person+'.json')).write_text(json.dumps(record, indent=2)+'\n')
                print(person, paired.cursor, 'batches done', flush=True)
    records = [json.loads((args.out/(p+'.json')).read_text()) for p in people]
    if len(records) < 2:
        return
    report = {mode: combine(records, mode) for mode in ('previous', 'selected')}
    report['participants'] = people
    report['first_window_checks'] = {r['participant']:r['first_window_check'] for r in records}
    report['matched_batches'] = sum(d['matched_batches'] for d in records)
    (args.out/'replay.json').write_text(json.dumps(report, indent=2)+'\n')
    with (args.out/'replay.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model','participant','activity','takes','windows','effective_seconds','false_events','false_events_per_minute'])
        for person, source in [(r['participant'], r) for r in records] + [('ALL', report)]:
            for mode in ('previous', 'selected'):
                for label, values in [('ALL', source[mode]['overall']), *source[mode]['by_class'].items()]:
                    w.writerow([mode,person,label,values['takes'],values['windows'],round(values['effective_seconds'],2),
                                values['events'],values['events_per_minute']])


if __name__ == '__main__':
    main()
