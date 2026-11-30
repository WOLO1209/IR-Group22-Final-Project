# Print the paired per-threshold table from a score.py report.
# Usage: summarise.py score.json
from collections import defaultdict
import json
import sys


def summarise(report):
    for t in report['thresholds']:
        det = defaultdict(lambda: [0, 0])
        warned = defaultdict(lambda: [0, 0])
        latency = defaultdict(list)
        area = defaultdict(list)
        neg = {'frames': 0, 'warning_frames': 0, 'warning_encounters': 0, 'nuisance': 0}
        nuisance_in_source_views = wrong_names = 0
        for e in report['encounters'].values():
            r = e['by_threshold'][str(t)]
            wrong_names += r['wrong_discovery_names']
            if e['kind'].startswith('negative'):
                neg['frames'] += r['frames']
                neg['warning_frames'] += r['warning_frames']
                neg['warning_encounters'] += r['warning_frames'] > 0
                neg['nuisance'] += r['nuisance_regions']
                continue
            nuisance_in_source_views += r['nuisance_regions']
            for s in r['sources']:
                key = (e['kind'], s['celsius'])
                det[key][1] += 1
                det[key][0] += s['detected']
                if s['latency_s'] is not None:
                    latency[key].append(s['latency_s'])
                if s['area_px_median']:
                    area[key].append(s['area_px_median'])
            key = (e['kind'], r['sources'][0]['celsius'])
            warned[key][1] += 1
            warned[key][0] += r['warning_frames'] > 0
        print(f'--- threshold {t}: negatives {neg}; nuisance regions in source views '
              f'{nuisance_in_source_views}; wrong discovery names {wrong_names}')
        for key in sorted(det):
            lat = latency[key]
            span = f'{min(lat):.1f}-{max(lat):.1f} s' if lat else '-'
            print(f'   {key[0]:<11} {key[1]} C  sources detected {det[key][0]}/{det[key][1]}  '
                  f'encounters warned {warned[key][0]}/{warned[key][1]}  latency {span}  '
                  f'area {area[key]}')


if __name__ == '__main__':
    summarise(json.load(open(sys.argv[1])))
