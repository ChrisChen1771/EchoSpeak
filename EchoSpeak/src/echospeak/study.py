"""Train, compare and evaluate participant-disjoint EchoSpeak recognition models.

    python -m echospeak.study --help
"""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .data import load_basebands, read_manifest
from .metrics import macro_f1, confusion, trigger_metrics, summarize
from .recognizer import FAMILIES, MotionBundle, family_of, probabilities, train_estimator, transform


def read_split(path, rows):
    split = json.loads(Path(path).read_text())
    val = [p for fold in split['validation_users'] for p in fold]
    test = split['test_users']
    if (len(set(val + test)) != len(val + test) or
        set(val+test) != {r.participant for r in rows} or
        any(not fold for fold in split['validation_users'])):
        raise ValueError('Each participant must belong to exactly one validation fold or the final test')
    return split


def development_indices(rows, split):
    return [i for i,r in enumerate(rows) if r.probe == 'on' and r.participant not in split['test_users']]


def labels(rows):
    mapping = {k:i for i,k in enumerate(Config().classes)}
    return np.array([mapping[r.label] for r in rows])


def score(p, rows):
    y = labels(rows)
    match = p.argmax(1)==y
    users = np.array([r.participant for r in rows])
    per_user = {u: float(match[users==u].mean()) for u in sorted(set(users))}
    return dict(accuracy=float(match.mean()), participant_mean=float(np.mean(list(per_user.values()))),
                macro_f1=macro_f1(confusion(y,p.argmax(1),p.shape[1])), per_user=per_user)


def compare(rows, bb, split, names, out):
    ids = development_indices(rows,split)
    dev = [rows[i] for i in ids]
    x = bb[ids]
    y = labels(dev)
    groups = np.array([r.participant for r in dev])
    results = {}
    for name in names:
        out_of_fold = np.zeros((len(y),len(Config().classes)))
        features = transform(name,x)
        for fold,users in enumerate(split['validation_users']):
            valid = np.isin(groups,users)
            model = train_estimator(name,features[~valid],y[~valid],
                                    [r for r,v in zip(dev,valid) if not v],fold)
            out_of_fold[valid] = probabilities(name,model,features[valid])
        np.save(out/f'oof_{name}.npy',out_of_fold)
        results[name] = out_of_fold
        print(name,score(out_of_fold,dev)['participant_mean'],flush=True)
    return results,dev


def rank_models(preds,dev,split,out):
    if not preds:
        raise ValueError('No out-of-fold predictions')
    out.mkdir(parents=True, exist_ok=True)
    for name,p in preds.items():
        if (p.shape != (len(dev),len(Config().classes)) or not np.isfinite(p).all() or
                np.min(p) < 0 or not np.allclose(p.sum(1),1,atol=1e-4)):
            raise ValueError(f'Invalid probability matrix for {name}')
    scores = {name:score(p,dev) for name,p in preds.items()}
    def rank(key):
        m=scores[key]
        return m['participant_mean'],m['macro_f1']
    # Equal-weight ensembles avoid fitting a separate stacker on the small
    # set of development participants. Only the best variant per family enters.
    best = []
    for family in FAMILIES:
        variants = [n for n in preds if family_of(n)==family]
        if variants:
            best.append(max(sorted(variants),key=rank))
    best.sort(key=rank, reverse=True)
    recipes = {name:[name] for name in scores}
    # Try pairs of complementary families and the top 3 through all families.
    blends = list(combinations(best,2)) + [tuple(best[:i]) for i in range(3,len(best)+1)]
    for members in blends:
        key = '+'.join(members)
        recipes[key] = list(members)
        scores[key] = score(np.mean([preds[m] for m in members],axis=0),dev)
    winner = max(sorted(scores),key=rank)
    names = recipes[winner]
    p = np.mean([preds[n] for n in names],axis=0)
    y = labels(dev)
    threshold = next(float(t) for t in np.linspace(0.,1.,101)
                     if trigger_metrics(p,y,8,t)['false_trigger_rate'] <= .02)
    recipe = dict(members=names, threshold=threshold,
                  selection='Mean participant 12-way accuracy, then pooled macro-F1',
                  split=split)
    (out/'recipe.json').write_text(json.dumps(recipe,indent=2)+'\n')
    (out/'validation.json').write_text(json.dumps(scores,indent=2)+'\n')
    write_predictions(out/'validation_predictions.csv',dev,p)
    return recipe


def fit_bundle(rows,bb,indices,recipe):
    selected = [rows[i] for i in indices]
    if not selected or any(r.probe!='on' for r in selected):
        raise ValueError('Training requires probe-on clips')
    x = bb[indices]
    y = labels(selected)
    members = []
    for name in recipe['members']:
        features = transform(name,x)
        members.append((name,train_estimator(name,features,y,selected)))
    return MotionBundle(members,recipe['threshold'])


def write_predictions(path,rows,p):
    classes = Config().classes
    with path.open('w',newline='') as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(['clip','participant','session','actual','predicted',*classes])
        for r,v in zip(rows,p):
            w.writerow([r.clip,r.participant,r.session,r.label,classes[int(v.argmax())],
                        *(f'{s:.8f}' for s in v)])


def evaluate(bundle,rows,bb,indices,out,name):
    selected = [rows[i] for i in indices]
    p = bundle.predict_windows(bb[indices])
    y = labels(selected)
    pred = p.argmax(1)
    metrics = summarize(p,y,bundle.classes,bundle.n_commands,bundle.gate.threshold)
    metrics.update(score(p,selected))
    metrics['correct'] = int((y==pred).sum())
    cmd = y < bundle.n_commands
    metrics['words_correct_12way'] = int((pred[cmd]==y[cmd]).sum())
    metrics['words_total'] = int(cmd.sum())
    metrics['words_forced_choice_accuracy'] = float((p[cmd,:8].argmax(1)==y[cmd]).mean())
    metrics['top3_accuracy'] = float(np.mean(np.any(np.argsort(p,axis=1)[:,-3:]==y[:,None],axis=1)))
    metrics['class_order'] = bundle.classes
    write_predictions(out/f'{name}_predictions.csv',selected,p)
    (out/f'{name}.json').write_text(json.dumps(metrics,indent=2)+'\n')
    return metrics


def load_data(manifest, cache):
    rows = read_manifest(manifest)
    if not rows:
        raise ValueError('Empty manifest')
    # The upstream cache keys include file path, size, modification time and
    # preprocessing settings. The stacked view preserves manifest order.
    blocks = load_basebands(rows, Config(),cache)
    return rows,np.stack([blocks[r.clip] for r in rows])


def finish_study(rows,bb,split,recipe,out,models):
    out.mkdir(parents=True,exist_ok=True)
    models.mkdir(parents=True,exist_ok=True)
    users = set(split['test_users'])
    dev = development_indices(rows,split)
    held_model = fit_bundle(rows,bb,dev,recipe)
    held_model.save(models/'evaluation.joblib')
    test = [i for i,r in enumerate(rows) if r.probe=='on' and r.participant in users]
    off = [i for i,r in enumerate(rows) if r.probe=='off' and r.participant in users]
    evaluate(held_model,rows,bb,test,out,'unseen')
    # Sensitivity check fixed before opening any held-out outcome: remove the
    # cue neighborhood in complex baseband, identically for all twelve classes.
    masked = np.array(bb[test], copy=True)
    left, right = 300, 500  # 0.60..1.00 s around the 0.75 s audible GO.
    mix = np.linspace(0,1,right-left+2,dtype=np.float32)[1:-1]
    masked[:,:,left:right] = (1-mix)*masked[:,:,left-1:left] + mix*masked[:,:,right:right+1]
    evaluate(held_model,[rows[i] for i in test],masked,list(range(len(test))),out,'cue_masked_unseen')
    evaluate(held_model,rows,bb,off,out,'probe_off_unseen')
    evaluate(held_model,rows,bb,[i for i,r in enumerate(rows) if r.probe=='off'],out,'probe_off_all')
    from .replay import replay_negatives
    replay = replay_negatives(held_model, [rows[i] for i in test])
    (out/'replay.json').write_text(json.dumps(replay,indent=2)+'\n')
    # Separate enrollment scenario: participant's first session is available,
    # every second session is a test example, and no second session is fitted.
    first = [i for i,r in enumerate(rows) if r.probe=='on' and r.session=='S1']
    registered = {rows[i].participant for i in first}
    second = [i for i,r in enumerate(rows) if r.probe=='on' and r.session=='S2' and r.participant in registered]
    if second:
        enrolled_model=fit_bundle(rows,bb,first,recipe)
        evaluate(enrolled_model,rows,bb,second,out,'enrolled')
    all_on=[i for i,r in enumerate(rows) if r.probe=='on']
    demo_model=fit_bundle(rows,bb,all_on,recipe)
    demo_model.save(models/'echospeak.joblib')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['compare','fit','run'])
    parser.add_argument('--manifest',default='data/manifest.csv')
    parser.add_argument('--split',default='experiment/splits.json')
    parser.add_argument('--out',type=Path,default=Path('runs/participant-study'))
    parser.add_argument('--models',type=Path,default=Path('runs/participant-study/models'))
    parser.add_argument('--recipe',type=Path,default=Path('experiment/recipe.json'))
    parser.add_argument('--cache',type=Path,default=Path('cache'))
    parser.add_argument('--candidates',nargs='+',default=[n for v in FAMILIES.values() for n in v])
    args=parser.parse_args(argv)
    torch.set_num_threads(2)
    rows,bb=load_data(args.manifest,args.cache)
    split=read_split(args.split,rows)
    args.out.mkdir(parents=True,exist_ok=True)
    if args.stage in ('compare','run'):
        preds,dev=compare(rows,bb,split,args.candidates,args.out)
        recipe=rank_models(preds,dev,split,args.out)
    else:
        recipe=json.loads(args.recipe.read_text())
        if recipe['split'] != split:
            raise ValueError('Recipe and evaluation split must match')
    if args.stage in ('fit','run'):
        (args.out/'recipe.json').write_text(json.dumps(recipe,indent=2)+'\n')
        finish_study(rows,bb,split,recipe,args.out,args.models)


if __name__ == '__main__':
    main()
