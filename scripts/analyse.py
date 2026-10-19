"""We summarise saved simulation results for the report.

We calculate differences as proposed minus baseline and use positive savings
for reduced emissions. We report daily ranges, not confidence intervals."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from audit import rows


METRICS = ('arrival_count', 'coverage', 'acceptable_on_time_completion_rate',
           'conditional_response_quality', 'mean_latency_s', 'tail_latency_s',
           'escalation_rate', 'work_units', 'energy_kwh', 'emissions_gco2',
           'emissions_per_arrival_gco2', 'emissions_per_acceptable_on_time_gco2')


def write_csv(path, records):
    if not records:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(records)


def numeric_rows(path):
    result = []
    for row in csv.DictReader(path.open()):
        for key in METRICS:
            if key in row:
                row[key] = float(row[key]) if row[key] else None
        row['seed'] = int(row['seed'])
        result.append(row)
    return result


def rebound_break_even(baseline, proposed):
    """We calculate the demand growth that erases savings if emissions per request stay fixed."""
    if not all(math.isfinite(v) and v >= 0 for v in (baseline,proposed)):
        raise ValueError('Rebound costs must be finite and nonnegative')
    if proposed == 0:
        return ('zero_both' if baseline == 0 else 'zero_proposed_no_finite_threshold'), None
    if proposed >= baseline:
        return 'no_positive_saving', None
    return 'positive_saving', baseline/proposed-1


def build_tables(collections, output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    overall=[]; tasks=[]; runs=[]; sources={}
    for collection in map(Path, collections):
        manifest=json.loads((collection/'manifest.json').read_text())
        sources[collection.as_posix()]=hashlib.sha256((collection/'manifest.json').read_bytes()).hexdigest()
        overall.extend(numeric_rows(collection/'metrics.csv'))
        tasks.extend(numeric_rows(collection/'metrics_by_task.csv'))
        runs.extend((collection,run) for run in manifest['runs'])
    keys=[(r['scenario'],r['policy'],r['seed']) for r in overall]
    if len(set(keys))!=len(keys):
        raise ValueError('A policy/scenario/seed occurs twice; select unique saved runs')
    write_csv(output/'daily_metrics.csv',overall)
    write_csv(output/'task_daily_metrics.csv',tasks)

    def aggregate(records, group_keys):
        grouped=defaultdict(list)
        for r in records: grouped[tuple(r[k] for k in group_keys)].append(r)
        result=[]
        for key, group in sorted(grouped.items()):
            for metric in METRICS:
                values=[r[metric] for r in group if r[metric] is not None]
                result.append({**dict(zip(group_keys,key)), 'metric':metric, 'days':len(group),
                    'mean':math.fsum(values)/len(values) if values else None,
                    'minimum':min(values) if values else None,'maximum':max(values) if values else None})
        return result

    write_csv(output/'policy_summary.csv',aggregate(overall,('scenario','policy')))
    write_csv(output/'task_summary.csv',aggregate(tasks,('scenario','policy','task_type')))
    indexed={(r['scenario'],r['policy'],r['seed']):r for r in overall}
    paired=[]
    comparisons=(('fixed_A','adaptive_immediate'),('fixed_B','adaptive_immediate'),
                 ('fixed_mixture','adaptive_immediate'),('adaptive_immediate','adaptive_site_earliest'),
                 ('adaptive_immediate','adaptive_flexible'),('adaptive_site_earliest','adaptive_flexible'),
                 ('fixed_B','adaptive_flexible'))
    for scenario,seed in sorted({(r['scenario'],r['seed']) for r in overall}):
        for baseline,proposed in comparisons:
            a=indexed.get((scenario,baseline,seed)); b=indexed.get((scenario,proposed,seed))
            if a is None or b is None: continue
            assert a['arrival_count']==b['arrival_count']
            row={'scenario':scenario,'seed':seed,'baseline':baseline,'proposed':proposed}
            for metric in METRICS:
                row[metric+'_difference']=b[metric]-a[metric] if a[metric] is not None and b[metric] is not None else None
            row['emission_saving_fraction']=1-b['emissions_gco2']/a['emissions_gco2'] if a['emissions_gco2'] else None
            paired.append(row)
    write_csv(output/'paired_daily.csv',paired)
    grouped=defaultdict(list)
    for r in paired: grouped[(r['scenario'],r['baseline'],r['proposed'])].append(r)
    paired_summary=[]
    for (scenario,baseline,proposed),group in sorted(grouped.items()):
        for metric in [m+'_difference' for m in METRICS]+['emission_saving_fraction']:
            values=[r[metric] for r in group if r[metric] is not None]
            paired_summary.append({'scenario':scenario,'baseline':baseline,'proposed':proposed,'metric':metric,
                'days':len(group),'mean':math.fsum(values)/len(values) if values else None,
                'minimum':min(values) if values else None,'maximum':max(values) if values else None})
    write_csv(output/'paired_summary.csv',paired_summary)
    allocations=[]; waiting=[]
    for collection,run in runs:
        folder=collection/run['directory']
        config=json.loads((collection/'resolved-config.json').read_text())
        public={r['request_id']:r for r in rows(collection/run['input_directory']/'requests.jsonl')}
        reservations={r['reservation_id']:r for r in rows(folder/'reservations.jsonl')}
        groups=defaultdict(list); waits=defaultdict(float)
        for a in rows(folder/'attempts.jsonl'):
            groups[(a['action_id'],a['site_id'])].append(a)
            reservation=reservations[a['reservation_id']]
            outward=config['sites'][a['site_id']]['communication_round_trip_seconds']/2
            waits[a['request_id']]+=max(0,a['inference_start_s']-reservation['created_at_s']-outward)
        meta={k:run[k] for k in ('scenario','policy','seed')}
        for (action,site),group in sorted(groups.items()):
            allocations.append({**meta,'action':action,'site':site,'attempt_count':len(group),
                'work_units':math.fsum(a['work_units'] for a in group),
                'energy_kwh':math.fsum(a['energy_kwh'] for a in group),
                'emissions_gco2':math.fsum(a['emissions_gco2'] for a in group)})
        for urgent in (True,False):
            population=[r for r in public.values() if r['urgent']==urgent]
            values=[waits[r['request_id']] for r in population]
            waiting.append({**meta,'deadline_class':'urgent' if urgent else 'deferrable','arrival_count':len(values),
                'mean_wait_per_arrival_s':math.fsum(values)/len(values) if values else None,
                'max_wait_s':max(values) if values else None,'requests_waiting_over_1s':sum(v>1 for v in values)})
    write_csv(output/'allocation.csv',allocations)
    write_csv(output/'waiting.csv',waiting)
    rebound=[]
    task_index={(r['scenario'],r['policy'],r['seed'],r['task_type']):r for r in tasks}
    for p in paired:
        a=indexed[(p['scenario'],p['baseline'],p['seed'])]; b=indexed[(p['scenario'],p['proposed'],p['seed'])]
        status,value=rebound_break_even(a['emissions_per_arrival_gco2'],b['emissions_per_arrival_gco2'])
        service=b['coverage']>=a['coverage'] and b['acceptable_on_time_completion_rate']>=a['acceptable_on_time_completion_rate']
        task_nonworse=all(task_index[(p['scenario'],p['proposed'],p['seed'],task)]['acceptable_on_time_completion_rate'] >=
                         task_index[(p['scenario'],p['baseline'],p['seed'],task)]['acceptable_on_time_completion_rate']
                         for task in ('routine','reasoning','open_ended'))
        rebound.append({k:p[k] for k in ('scenario','seed','baseline','proposed')} | {
            'baseline_gco2_per_arrival':a['emissions_per_arrival_gco2'],
            'proposed_gco2_per_arrival':b['emissions_per_arrival_gco2'],
            'status':status,'fixed_average_extra_demand_fraction':value,
            'deadline_service_nonworse':service,'all_task_success_rates_nonworse':task_nonworse,
            'mean_latency_nonworse':b['mean_latency_s']<=a['mean_latency_s'],
            'service_qualified_extra_demand_fraction':value if service and task_nonworse else None,
            'additional_control_energy_allowance_at_100g_j_per_arrival':
                (a['emissions_per_arrival_gco2']-b['emissions_per_arrival_gco2'])*3600000/100 if status=='positive_saving' else 0.0,
            'mean_latency_difference_s':b['mean_latency_s']-a['mean_latency_s']})
    write_csv(output/'rebound.csv',rebound)
    checker_errors=[]
    for collection,run in runs:
        public={r['request_id']:r for r in rows(collection/run['input_directory']/'requests.jsonl')}
        truth={r['request_id']:{o['action_id']:o['acceptable'] for o in r['outcomes']}
               for r in rows(collection/run['input_directory']/'hidden-truth.jsonl')}
        checks=list(rows(collection/run['directory']/'checks.jsonl'))
        if not checks: continue
        for task in ('all','routine','reasoning','open_ended'):
            group=[r for r in checks if task=='all' or public[r['request_id']]['task_type']==task]
            tp=fp=tn=fn=0; squared=[]
            for r in group:
                y=truth[r['request_id']][r['action_id']]
                tp+=bool(y and r['passed']);fp+=bool(not y and r['passed'])
                tn+=bool(not y and not r['passed']);fn+=bool(y and not r['passed'])
                squared.append((r['estimated_acceptance']-y)**2)
            checker_errors.append({k:run[k] for k in ('scenario','policy','seed')} | {
                'task_type':task,'checked_responses':len(group),'true_acceptance_count':tp,'false_acceptance_count':fp,
                'true_rejection_count':tn,'false_rejection_count':fn,
                'false_acceptance_rate':fp/(fp+tn) if fp+tn else None,
                'false_rejection_rate':fn/(fn+tp) if fn+tp else None,
                'unacceptable_among_passed_rate':fp/(fp+tp) if fp+tp else None,
                'brier_score':math.fsum(squared)/len(squared) if squared else None})
    write_csv(output/'routed_checker_errors.csv',checker_errors)
    # We compare different populations in this demand-growth example,
    # separately from strategy comparisons using the same requests.
    growth=[]
    for seed in sorted({r['seed'] for r in overall}):
        base=indexed.get(('baseline','adaptive_immediate',seed))
        more=indexed.get(('burst','adaptive_flexible',seed))
        if base is None or more is None: continue
        growth.append({'seed':seed,'baseline_scenario':'baseline','baseline_policy':'adaptive_immediate',
            'proposed_scenario':'burst','proposed_policy':'adaptive_flexible',
            'baseline_arrivals':base['arrival_count'],'proposed_arrivals':more['arrival_count'],
            'extra_arrival_fraction':more['arrival_count']/base['arrival_count']-1,
            'total_emission_change_fraction':more['emissions_gco2']/base['emissions_gco2']-1,
            'per_arrival_emission_saving_fraction':1-more['emissions_per_arrival_gco2']/base['emissions_per_arrival_gco2'],
            'acceptable_on_time_rate_difference':more['acceptable_on_time_completion_rate']-base['acceptable_on_time_completion_rate'],
            'interpretation':'constructed demand illustration; different populations; not measured demand response'})
    write_csv(output/'demand_growth.csv',growth)
    (output/'claims-and-limitations.md').write_text('''# What we find and how we interpret it

- **Model and effort.** We compare complete strategies in `policy_summary.csv` and `paired_summary.csv`. We find gains over Fixed Bravo, with higher resource use than Fixed Alfa or Mixture. We do not isolate the separate contributions of selection, checking and effort.
- **Location and waiting.** We use `allocation.csv` and `waiting.csv` to compare cleaner-site choices with later processing. We include their effects on subsequent model choices and second attempts.
- **When waiting helps.** We obtain identical Immediate and Flexible results with equal carbon intensity. We use the all-urgent control to remove long deferrals while retaining location choices.
- **Changed conditions.** We report harder tasks, poor information, forecast error and burst demand in `daily_metrics.csv` and `routed_checker_errors.csv`. We use one seed for each stress case, so we treat these as illustrations rather than broad robustness estimates.
- **Task categories.** We report service, coverage and response time by category in `task_summary.csv`. We construct task categories, not demographic groups, and assume different model capabilities across them.
- **Demand growth.** We calculate fixed-average break-even thresholds in `rebound.csv`. We also flag changes in overall service, category service and response time. We compare different populations in `demand_growth.csv` to show how lower per-request emissions can coexist with higher total emissions; we do not estimate a real demand response.
- **Additional overhead.** We convert emissions savings to an additional-energy allowance at Site X's assumed intensity of 100 gCO2/kWh. We do not measure production routing energy or use Python runtime as response time or electricity consumption.

We favour a conditional pilot beginning with cleaner-site routing. We would allow long waits only where the service accepts them. We do not claim measured savings for a commercial model or public agency.

Before deployment, we would need representative task labels, affordable before-answer features, measured model-error correlations and effort gains, reliable predictors and checking scores, hardware time and electricity measurements, capacity and deadline information, communication delays, carbon forecasts and demand monitoring. We would also need to define whether grid factors represent average or marginal emissions.

We count active electricity only, excluding idle servers, cooling, communication, hardware manufacture and offline preparation/training. We assume conditionally independent outcomes, an inexpensive informative checker, known durations and an expected benefit from additional effort. We have not validated those assumptions empirically.
''')
    (output/'analysis-manifest.json').write_text(json.dumps({'schema_version':1,'source_manifests_sha256':sources,
        'analysis_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'conventions':{'differences':'proposed minus baseline','aggregation':'unweighted arithmetic mean of paired days; min-max is not a confidence interval',
                       'waiting':'sum of capacity/deliberate waits over all executed attempts per arriving request'},
        'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir()
                 if p.suffix=='.csv' or p.name=='claims-and-limitations.md'}},indent=2)+'\n')
    return overall,tasks


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('collections',nargs='+',type=Path)
    parser.add_argument('--output-dir',type=Path,default=Path('results/tables'))
    args=parser.parse_args()
    overall,tasks=build_tables(args.collections,args.output_dir)
    print(f'Saved tables for {len(overall)} policy runs and {len(tasks)} task rows in {args.output_dir}.')
