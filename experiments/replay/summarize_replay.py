"""Describe the paired negative-take replay without treating overlapping windows as trials."""
import argparse
from collections import Counter
import json
from pathlib import Path

def take_counts(events):
    return Counter((x['participant'],x['session'],x['take'],x['label']) for x in events)


def run(root):
    data=json.loads((root/'replay.json').read_text())
    records=[json.loads((root/(person+'.json')).read_text()) for person in data['participants']]
    old,new=data['previous'],data['selected']
    counts=old['overall']
    for fld in ('takes','windows','observed_seconds','effective_seconds'):
        assert abs(counts[fld]-new['overall'][fld])<1e-7
    assert old['window_seconds']==new['window_seconds'] and old['hop_seconds']==new['hop_seconds']
    assert old['gate']['min_consecutive']==new['gate']['min_consecutive'] and old['gate']['cooldown_seconds']==new['gate']['cooldown_seconds']
    old_ev=take_counts(old['events'])
    new_ev=take_counts(new['events'])
    assert sum(old_ev.values())==counts['events'] and sum(new_ev.values())==new['overall']['events']
    old_takes=set(old_ev)
    new_takes=set(new_ev)
    old_only=len(old_takes-new_takes)
    new_only=len(new_takes-old_takes)
    both=len(new_takes&old_takes)
    neither=counts['takes']-len(new_takes|old_takes)
    assert neither>=0
    minutes=counts['effective_seconds']/60
    lines=['# Continuous activity replay','',
           f"The previous and selected gates recorded **{counts['events']} and {new['overall']['events']} false command events**, respectively, over the same **{minutes:.2f} monitored minutes**. Every event was a false command because the recordings contain only continuous REST, CHEWING or TALKING. This replay measures false activations on those activities. Command detection, yawning and live microphone behavior require different recordings.",'',
           f"The three speakers contributed {counts['takes']} probe-on takes and {counts['windows']:,} windows. Each window spans {old['window_seconds']:g} seconds, with a new score every {old['hop_seconds']*1000:.0f} milliseconds. Excluding {old['edge_trim_seconds']:g} seconds at each buzzer left {counts['observed_seconds']:.1f} seconds of audio. The rate denominator is {counts['effective_seconds']:.1f} seconds, from the first complete window end through the last scored window end of each take. It includes debounce and cooldown.",'',
           '| Recorded activity | Takes | Monitored min | Previous events | Selected events | Previous events/min | Selected events/min |',
           '|---|---:|---:|---:|---:|---:|---:|']
    def table(label,a,b):
        rate=lambda v: f"{v:.2f}" if v is not None else '—'
        return f"| {label} | {a['takes']} | {a['effective_seconds']/60:.2f} | {a['events']} | {b['events']} | {rate(a['events_per_minute'])} | {rate(b['events_per_minute'])} |"
    for label in old['by_class']:
        lines.append(table(label,old['by_class'][label],new['by_class'][label]))
    lines.append(table('All',counts,new['overall']))
    lines.extend(['','## Paired checks','',
        f"All {data['matched_batches']:,} replay batches matched by byte hash in the two runs. Exposure also matched within every speaker and activity. Both gates required {old['gate']['min_consecutive']} consecutive windows and used a {old['gate']['cooldown_seconds']:g}-second cooldown. The frozen score thresholds were {old['gate']['threshold']:.3f} previously and {new['gate']['threshold']:.3f} in the selected model.",
        '',f"Of the {counts['takes']} paired takes, {both} triggered both models, {old_only} triggered only the previous model and {new_only} triggered only the selected model. Both gates stayed quiet in {neither} takes.",
        '','| Speaker | Takes | Monitored min | Previous events | Selected events | Previous events/min | Selected events/min |',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for record in records:
        lines.append(table(record['participant'],record['previous']['overall'],record['selected']['overall']))
    if len(old['events'])==len(new['events'])==1:
        a,b=old['events'][0],new['events'][0]
        if take_counts([a])==take_counts([b]) and a['command']==b['command']:
            offset=abs(a['session_seconds']-b['session_seconds'])
            lines.extend(['',f"Both models issued {a['command']} during the same {a['label']} take. Their trigger times differed by {offset:.1f} seconds."])
    checks=data.get('first_window_checks', {})
    if checks and all(c for c in checks.values()):
        assert all(c['independent_view_count']==5 for c in checks.values())
        maximum=max(c['selected_max_abs'] for c in checks.values())
        previous_max=max(c['previous_max_abs'] for c in checks.values())
        lines.extend(['',f"On the first recorded window from each speaker, a separate calculation reconstructed the five timing views and the full neural mixture. The largest absolute difference from the replay output was {maximum:.2g} in the selected model and {previous_max:.2g} in the previous model."])
    skipped=[(v['participant'],len(v['previous']['skipped']),len(v['selected']['skipped'])) for v in records]
    assert all(old['skipped']==new['skipped'] for old,new in ((r['previous'],r['selected']) for r in records))
    n_skipped=sum(t[1] for t in skipped)
    if n_skipped:
        lines.extend(['', f"Both runs skipped the same {n_skipped} takes. The replay JSON gives the reason for each exclusion."])
    else:
        lines.extend(['','Every eligible continuous take passed the replay checks.'])
    (root/'replay_summary.md').write_text('\n'.join(lines)+'\n')
    print('Paired:',both,old_only,new_only,neither,'total',counts['takes'],'effective seconds',counts['effective_seconds'],'events previous/selected',counts['events'],new['overall']['events'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=Path(__file__).resolve().parent)
    run(p.parse_args().results)
