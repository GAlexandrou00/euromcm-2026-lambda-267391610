"""We check saved simulation costs, server schedules and final outcomes.

You can run this from the repository root:
python scripts/audit.py RESULTS_DIRECTORY

We read the saved results without repeating the simulation."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=2e-9, abs_tol=1e-10), (a, b)


def audit_collection(directory):
    root = Path(directory)
    manifest = json.loads((root / 'manifest.json').read_text())
    config = json.loads((root / 'resolved-config.json').read_text())
    if (root/'source-snapshot.json').exists():
        snapshot=json.loads((root/'source-snapshot.json').read_text())
        for name, digest in manifest['source_files_sha256'].items():
            assert hashlib.sha256(snapshot[name].encode()).hexdigest()==digest, name
    for name, info in manifest['files'].items():
        path = root / name
        assert path.stat().st_size == info['bytes'], name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info['sha256'], name
    metrics = {(r['scenario'], r['policy'], int(r['seed'])): r
               for r in csv.DictReader((root / 'metrics.csv').open())}
    findings = []
    for run in manifest['runs']:
        folder = root / run['directory']
        inputs = root / run['input_directory']
        public = {r['request_id']: r for r in rows(inputs / 'requests.jsonl')}
        truth = {r['request_id']: {o['action_id']: o for o in r['outcomes']}
                 for r in rows(inputs / 'hidden-truth.jsonl')}
        environment = json.loads((inputs / 'environment.json').read_text())
        carbon = environment['actual_carbon']
        attempts = list(rows(folder / 'attempts.jsonl'))
        controls = list(rows(folder / 'controls.jsonl'))
        reservations = {r['reservation_id']:r for r in rows(folder / 'reservations.jsonl')}
        outcomes = {r['request_id']: r for r in rows(folder / 'outcomes.jsonl')}
        checks = list(rows(folder / 'checks.jsonl'))
        progress = {r['request_id']: r for r in rows(folder / 'final-progress.jsonl')}
        assert set(public) == set(truth) == set(outcomes) == set(progress)
        by_request, by_server = defaultdict(list), defaultdict(list)
        operations = defaultdict(list)
        for r in attempts:
            by_request[r['request_id']].append(r)
            by_server[(r['site_id'], r['server_id'])].append(r)
            q = public[r['request_id']]
            reservation=reservations[r['reservation_id']]
            site=next(s for s in config['sites'] if s['site_id']==r['site_id']) if isinstance(config['sites'],list) else config['sites'][r['site_id']]
            outward=site['communication_round_trip_seconds']/2
            assert r['inference_start_s'] >= reservation['created_at_s'] + outward
            # We take resource names from the declared model/effort profile.
            duration = r['inference_end_s'] - r['inference_start_s']
            close(r['energy_kwh'], r['active_power_watts'] * duration / 3600000)
        for server, group in by_server.items():
            group.sort(key=lambda r: r['inference_start_s'])
            assert all(a['inference_end_s'] <= b['inference_start_s'] for a, b in zip(group, group[1:])), server
        for r in controls:
            operations[r['request_id']].append(r)
            close(r['energy_kwh'], r['active_power_watts'] * (r['end_s']-r['start_s']) / 3600000)
        for r in attempts + controls:
            start = r.get('inference_start_s', r.get('start_s'))
            end = r.get('inference_end_s', r.get('end_s'))
            expected = math.fsum(r['active_power_watts'] * max(0, min(end,c['end_s'])-max(start,c['start_s']))
                                * c['intensity_gco2_per_kwh']/3600000 for c in carbon if c['site_id']==r['site_id'])
            close(r['emissions_gco2'], expected)
        attempt_map = {r['attempt_id']: r for r in attempts}
        for c in checks:
            a = attempt_map[c['attempt_id']]
            assert c['score'] == truth[a['request_id']][a['action_id']]['checking_score']
            matching = [op for op in operations[a['request_id']] if op['kind']=='checking' and op['attempt_id']==a['attempt_id']]
            assert len(matching)==1
            close(matching[0]['start_s'],a['response_ready_s'])
            close(matching[0]['end_s'],c['completed_at_s'])
        evaluations = list(csv.DictReader((folder / 'request-evaluations.csv').open()))
        acceptable = returned = ontime = 0
        latencies = []
        for e in evaluations:
            request_id = int(e['request_id']); q=public[request_id]; o=outcomes[request_id]
            aa = sorted(by_request[request_id], key=lambda a:a['attempt_number'])
            oo = operations[request_id]
            assert len(aa)<=2 and len({a['action_id'] for a in aa})==len(aa)
            all_work = math.fsum(a['work_units'] for a in aa+oo)
            assert all_work <= config['routing']['max_work_per_request'] + 1e-10
            close(all_work,progress[request_id]['spent_work_units'])
            assert progress[request_id]['earmarked_work_units']==0
            close(all_work,e['work_units'])
            for key in ('energy_kwh','emissions_gco2'):
                close(e[key],math.fsum(a[key] for a in aa+oo))
            if o['final_attempt_id'] is not None:
                a=attempt_map[o['final_attempt_id']]
                assert aa[-1]['attempt_id']==a['attempt_id']
                y=truth[request_id][a['action_id']]['acceptable']
                assert (e['final_acceptable']=='True') == y
                returned+=1; acceptable+=bool(y)
                ontime+=bool(y and o['returned_at_s']<=q['deadline_s'])
                latencies.append(o['returned_at_s']-q['arrival_time_s'])
        metric=metrics[(run['scenario'],run['policy'],run['seed'])]
        for key,value in [('arrival_count',len(public)),('returned_count',returned),('acceptable_count',acceptable),
                          ('acceptable_on_time_count',ontime),('inference_attempt_count',len(attempts)),
                          ('checking_operation_count',len(checks))]:
            close(metric[key],value)
        for key in ('work_units','energy_kwh','emissions_gco2'):
            close(metric[key],math.fsum(a[key] for a in attempts+controls))
        if latencies:
            close(metric['mean_latency_s'],math.fsum(latencies)/len(latencies))
            ordered=sorted(latencies); index=.95*(len(ordered)-1); lower=math.floor(index); upper=math.ceil(index)
            close(metric['tail_latency_s'],ordered[lower]+(index-lower)*(ordered[upper]-ordered[lower]))
        findings.append({'scenario':run['scenario'],'policy':run['policy'],'seed':run['seed'],
                         'arrivals':len(public),'attempts':len(attempts),'returned':returned,'acceptable_on_time':ontime})
    # We expect identical execution and service outcomes when all sites
    # have the same carbon intensity at every time.
    for seed in {run['seed'] for run in manifest['runs'] if run['scenario']=='flat_equal_carbon'}:
        a=metrics.get(('flat_equal_carbon','adaptive_immediate',seed))
        b=metrics.get(('flat_equal_carbon','adaptive_flexible',seed))
        if a is not None and b is not None:
            for key in a:
                if key!='policy': assert a[key]==b[key], ('equal-carbon control',key,a[key],b[key])
    return findings


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    findings=audit_collection(args.directory)
    print(json.dumps({'status':'PASS','verified_runs':len(findings),'runs':findings},indent=2))
