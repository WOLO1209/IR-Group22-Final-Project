"""Summarize one supervisor trace in recorded order, with optional driver segment marks."""
import json
import sys

from warehouse_sim.thermal_shadow_coordinator import MODES, replay_trace


def summarize(rows, marks=()):
    """Check policy replay and publication coverage; integrate advice until exact expiry."""
    events = [r for r in rows if r['t'] == 'event']
    pubs = [r['seq'] for r in rows if r['t'] == 'pub']
    if not events or not any(r['kind'] == 'finalized' for r in events):
        raise ValueError('no finalized observations in trace')
    if [r['seq'] for r in events] != list(range(1, len(events) + 1)):
        raise ValueError('incomplete event sequence')
    if pubs != [r['seq'] for r in events if r['published']]:
        raise ValueError('missing or unexpected publication')
    if len({r['session'] for r in events}) != 1:
        raise ValueError('scored trial must use one fresh session')
    mismatches = replay_trace(rows)
    if mismatches:
        raise ValueError(mismatches[0])
    authoritative = [r for r in events if r['kind'] != 'provisional']
    intervals = [(a[0], a[1], b[1]) for a, b in zip(marks, marks[1:])]
    intervals.append(('whole_trace', authoritative[0]['ros'], authoritative[-1]['ros']))
    result = {}
    for label, start, end in intervals:
        metrics = {m.value: {'onsets': 0, 'request_ns': 0} for m in MODES}
        for i, r in enumerate(authoritative):
            t = r['ros']
            until = authoritative[min(i + 1, len(authoritative) - 1)]['ros']
            for d in r['decisions']:
                if d['recommendation'] != 'request_reassessment':
                    continue
                metric = metrics[d['mode']]
                metric['onsets'] += int(start <= t < end and d['onset'])
                metric['request_ns'] += max(0, min(end, until, d['expires']) - max(start, t))
        result[label] = metrics
    return result


if __name__ == '__main__':
    with open(sys.argv[1]) as stream:
        rows = [json.loads(line) for line in stream]
    marks = []
    if len(sys.argv) > 2:
        with open(sys.argv[2]) as stream:
            marks = json.load(stream)['marks']
    print(json.dumps(summarize(rows, marks), indent=2))
