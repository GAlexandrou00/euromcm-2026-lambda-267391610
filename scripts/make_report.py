"""We create the report figures and tables from saved results.

We run this after scripts/analyse.py. We build the PDF from saved outputs
without repeating the simulation."""
import csv
import hashlib
import json
import math
import os
import argparse
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent.parent/'tmp/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


ROOT=Path(__file__).resolve().parent.parent
TABLES=ROOT/'results/tables'; FIGURES=ROOT/'results/figures'
MODEL_NAMES={'A':'Alfa','B':'Bravo'}
SITE_NAMES={'A':'X','B':'Y','C':'Z'}


def action_label(action, separator=' '):
    model, effort=action.split('_',1)
    return MODEL_NAMES[model]+separator+effort


LABELS={'fixed_A':'Fixed Alfa','fixed_B':'Fixed Bravo','fixed_mixture':'Mixture',
        'adaptive_immediate':'Immediate','adaptive_site_earliest':'Site-aware','adaptive_flexible':'Flexible'}
COLORS=['#0072B2','#E69F00','#8B78AC','#009E73','#CC79A7','#D55E00']
SCENARIOS={'baseline':'Baseline','flat_equal_carbon':'Equal carbon','all_urgent':'All urgent',
           'harder_requests':'Harder tasks','poor_information':'Poor information',
           'carbon_error':'Carbon error','burst':'Demand burst'}


def read(name):
    with (TABLES/name).open() as stream:return list(csv.DictReader(stream))


def workflow_figure():
    """We draw the routing steps."""
    fig,ax=plt.subplots(figsize=(6.2,1.3))
    ax.set(xlim=(0,6.2),ylim=(0,1.3));ax.axis('off')
    boxes=[(.04,.76,'receive request and\ncalculate model/effort\npredictions'),
           (2.20,.76,'Choose model,\neffort, location and\nprocessing timing'),
           (4.36,.76,'Execute action'),
           (4.36,.04,'Check response'),
           (2.20,.04,'Accept, flag, or\none more attempt'),
           (.04,.04,'Evaluate\nthe outcomes')]
    for x,y,label in boxes:
        ax.add_patch(FancyBboxPatch((x,y),1.8,.5,boxstyle='round,pad=0.02',
                                   fc='#F1F6F9',ec='#75909F',lw=.9))
        ax.text(x+.9,y+.25,label,ha='center',va='center',fontsize=10.5,linespacing=1.03)
    for start,end in [((1.90,1.01),(2.14,1.01)),((4.06,1.01),(4.30,1.01)),
                      ((5.26,.72),(5.26,.58)),((4.30,.29),(4.06,.29)),
                      ((2.14,.29),(1.90,.29))]:
        ax.annotate('',xy=end,xytext=start,
                    arrowprops={'arrowstyle':'->','color':'#304F62','lw':1.2,'mutation_scale':10})
    ax.annotate('',xy=(3.10,.72),xytext=(3.10,.58),
                arrowprops={'arrowstyle':'->','color':'#B36532','lw':1.2,'mutation_scale':10})
    fig.subplots_adjust(left=.005,right=.995,top=.99,bottom=.01)
    fig.savefig(FIGURES/'workflow.png',dpi=220,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def quality_resource_figure(value):
    """We show the same paired daily ranges with labelled mean service rates."""
    fig,ax=plt.subplots(figsize=(6.2,3.7),layout='constrained')
    offsets=((0,13),(0,13),(0,-24),(0,13),(32,-30),(-34,18))
    markers=('o','s','^','D','P','X')
    for p,color,marker,offset in zip(LABELS,COLORS,markers,offsets):
        x=value(p,'emissions_per_arrival_gco2')*1000
        y=value(p,'acceptable_on_time_completion_rate')*100
        ax.errorbar(x,y,
            xerr=[[x-value(p,'emissions_per_arrival_gco2',field='minimum')*1000],
                  [value(p,'emissions_per_arrival_gco2',field='maximum')*1000-x]],
            yerr=[[y-value(p,'acceptable_on_time_completion_rate',field='minimum')*100],
                  [value(p,'acceptable_on_time_completion_rate',field='maximum')*100-y]],
            fmt=marker,color=color,capsize=3.5,elinewidth=1.5,markersize=8,
            markeredgecolor='white',markeredgewidth=.7,label=LABELS[p],zorder=3)
        leader={'arrowstyle':'-','color':color,'lw':.9} if p in (
            'adaptive_site_earliest','adaptive_flexible') else None
        ax.annotate(f'{y:.2f}%',xy=(x,y),xytext=offset,textcoords='offset points',
                    ha='center',va='center',fontsize=12.5,color='#263442',
                    bbox={'facecolor':'white','edgecolor':'none','alpha':.94,'pad':1.8},
                    arrowprops=leader,zorder=4)
    ax.set(xlabel='Active-electricity emissions (mgCO2 / arrival)',
           ylabel='Acceptable on time (%)',xlim=(3.7,20.2),ylim=(78,101.3))
    ax.set_yticks([80,85,90,95,100])
    ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.02),frameon=False,
              fontsize=12,columnspacing=1.0,handletextpad=.4)
    ax.grid(alpha=.20);ax.set_axisbelow(True)
    fig.savefig(FIGURES/'quality-resources.png',dpi=220,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def placement_figure(config,value):
    """We show site carbon intensities and the routing trade-offs."""
    with plt.rc_context({'font.size':12.5,'axes.labelsize':12.5,
                         'xtick.labelsize':12,'ytick.labelsize':12}):
        fig,axes=plt.subplots(1,2,figsize=(6.2,3.1),layout='constrained',
                             gridspec_kw={'wspace':.12})
        hours=np.arange(8,16.01,.25)
        for site,color in zip(('A','B','C'),('#0072B2','#009E73','#E69F00')):
            profile=config['sites'][site]['carbon_profile']
            if profile['kind']=='constant':ys=np.full(len(hours),profile['value'])
            else:ys=profile['offset']+profile['amplitude']*np.cos(
                2*np.pi*(hours*3600-profile.get('time_shift_seconds',0))/profile['period_seconds'])
            axes[0].step(hours,ys,where='post',label=SITE_NAMES[site],color=color,lw=1.9)
        axes[0].set(title='Site carbon intensity',xlabel='Simulated hour',
                    ylabel='gCO2 / kWh',xlim=(8,16),ylim=(0,410))
        axes[0].set_xticks([8,10,12,14,16]);axes[0].set_yticks([0,100,200,300,400])
        axes[0].legend(ncol=3,loc='upper center',frameon=False,fontsize=12,
                       columnspacing=.8,handlelength=1.2,handletextpad=.35)
        policies=('adaptive_immediate','adaptive_site_earliest','adaptive_flexible')
        offsets=((6,7),(6,9),(-5,28))
        for p,color,marker,offset in zip(policies,COLORS[3:],('D','P','X'),offsets):
            x=value(p,'mean_latency_s');y=value(p,'emissions_per_arrival_gco2')*1000
            axes[1].scatter(x,y,color=color,s=66,marker=marker,
                            edgecolor='white',linewidth=.7,zorder=3)
            axes[1].annotate(f'{LABELS[p]}\n{y:.3f}',xy=(x,y),xytext=offset,
                             textcoords='offset points',fontsize=9.5,
                             ha='right' if p=='adaptive_flexible' else 'left',va='bottom',
                             color='#263442',linespacing=1.12,
                             bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':1.5},
                             arrowprops={'arrowstyle':'-','color':color,'lw':.8})
        axes[1].set(title='Waiting and emissions',xscale='log',
                    xlabel='Mean response time (s)\nlogarithmic scale',
                    ylabel='mgCO2 / arrival',xlim=(3,3500),ylim=(9.3,16.5))
        axes[1].set_xticks([10,100,1000],['10','100','1000'])
        axes[1].minorticks_off();axes[1].set_yticks([10,12,14,16])
        for ax in axes:
            ax.set_title(ax.get_title(),fontsize=12.5,fontweight='bold',loc='center',pad=10)
            ax.grid(alpha=.20);ax.set_axisbelow(True)
        fig.savefig(FIGURES/'placement-tradeoff.png',dpi=220,bbox_inches='tight',facecolor='white')
        plt.close(fig)


def calibration_figure(actions):
    """We plot validation predictions using saved calibration results."""
    paths=[]; calibration=[]
    for kind in ('pre-answer','checker'):
        source=ROOT/'results/runs/final'/kind/'validation-calibration.csv'
        compact=TABLES/f'{kind}-calibration.csv'
        if source.exists():
            compact.write_bytes(source.read_bytes())
        paths.append(compact)
        with compact.open() as stream:
            calibration.append(list(csv.DictReader(stream)))
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':12,
                         'axes.spines.top':False,'axes.spines.right':False}):
        fig,axes=plt.subplots(1,2,figsize=(6.8,4.2),layout='constrained')
        for ax in axes:
            ax.plot([0,1],[0,1],ls='--',color='#737D85',lw=1.5,zorder=1)
            ax.set(xlim=(0,1),ylim=(0,1),ylabel='Observed acceptance rate (%)',
                   xlabel='Mean predicted acceptance\nprobability (%)')
            ticks=np.linspace(0,1,6)
            ax.set_xticks(ticks,[f'{v:.0%}'.replace('%','') for v in ticks])
            ax.set_yticks(ticks,[f'{v:.0%}'.replace('%','') for v in ticks])
            ax.grid(alpha=.18)
            ax.set_axisbelow(True)
            ax.text(.04,.84,'Above diagonal:\nquality underestimated',
                    transform=ax.transAxes,fontsize=10.5,color='#505A63',
                    bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':2})
            ax.text(.96,.06,'Below diagonal:\nquality overestimated',ha='right',
                    transform=ax.transAxes,fontsize=10.5,color='#505A63',
                    bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':2})
        action_colors={'A_standard':'#56A5D8','A_additional':'#005B96',
                       'B_standard':'#E69F00','B_additional':'#C44E00'}
        for action in actions:
            color=action_colors[action]
            additional=action.endswith('_additional')
            bins=[r for r in calibration[0] if r['action_id']==action and int(r['count'])>0]
            axes[0].plot([float(r['mean_prediction']) for r in bins],
                         [float(r['observed_acceptance_rate']) for r in bins],
                         marker='s' if additional else 'o',markersize=7,lw=2,color=color,
                         markerfacecolor=color if additional else 'white',markeredgewidth=1.5,
                         label=action_label(action)+' effort')
        axes[0].set_title('A  Before answering:\nmodel/effort predictors',loc='left',pad=12,
                          fontsize=13,fontweight='bold')
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,ncol=2,loc='outside lower center',
                   frameon=False,fontsize=11,columnspacing=1.5,handlelength=2)
        axes[0].annotate('Predicted =\nobserved',xy=(.25,.25),xytext=(.05,.40),
                         fontsize=11,color='#505A63',
                         arrowprops={'arrowstyle':'-','color':'#737D85'})
        bins=[r for r in calibration[1] if r['action_id']=='all' and int(r['count'])>0]
        axes[1].plot([float(r['mean_prediction']) for r in bins],
                     [float(r['observed_acceptance_rate']) for r in bins],
                     marker='o',markersize=6.5,lw=2,color='#7151A0',
                     markeredgecolor='white',markeredgewidth=.7)
        axes[1].set_title('B  After answering:\nresponse checker',loc='left',pad=12,
                          fontsize=13,fontweight='bold')
        axes[1].annotate('Predicted =\nobserved',xy=(.35,.35),xytext=(.05,.53),
                         fontsize=11,color='#505A63',
                         arrowprops={'arrowstyle':'-','color':'#737D85'})
        FIGURES.mkdir(parents=True,exist_ok=True)
        fig.savefig(FIGURES/'historical-calibration.png',dpi=220,bbox_inches='tight',facecolor='white')
        plt.close(fig)
    return paths


def task_service_figure(task):
    """We compare task-level service with distinct policy colours and markers."""
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':12.5,
                         'axes.spines.top':False,'axes.spines.right':False}):
        fig,ax=plt.subplots(figsize=(6.8,4.1),layout='constrained')
        positions=np.arange(3)
        styles=(('fixed_A','#0072B2','o','Fixed Alfa'),
                ('fixed_B','#E69F00','s','Fixed Bravo'),
                ('adaptive_immediate','#009E73','D','Adaptive immediate'))
        for index,(policy,color,marker,label) in enumerate(styles):
            rows=[next(r for r in task if r['scenario']=='baseline' and r['policy']==policy
                       and r['task_type']==kind and r['metric']=='acceptable_on_time_completion_rate')
                  for kind in ('routine','reasoning','open_ended')]
            means=np.array([float(r['mean'])*100 for r in rows])
            low=np.array([float(r['minimum'])*100 for r in rows])
            high=np.array([float(r['maximum'])*100 for r in rows])
            x=positions+(index-1)*.23
            ax.errorbar(x,means,yerr=[means-low,high-means],fmt=marker,markersize=8,
                        capsize=4,elinewidth=1.8,capthick=1.6,color=color,
                        markeredgecolor='white',markeredgewidth=.8,label=label,zorder=3)
            for xpos,mean,upper in zip(x,means,high):
                ax.text(xpos,upper+1.0,f'{mean:.1f}',ha='center',va='bottom',
                        fontsize=10.5,color='#263442')
        ax.set(xticks=positions,xticklabels=['Routine','Reasoning','Open-ended'],
               ylabel='Acceptable on-time responses (%)',ylim=(60,100),xlim=(-.55,2.55))
        ax.set_yticks(np.arange(60,101,5))
        ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.02),
                  frameon=False,fontsize=11,columnspacing=1.1,handletextpad=.5)
        ax.grid(axis='y',alpha=.22)
        ax.set_axisbelow(True)
        for divider in (.5,1.5):
            ax.axvline(divider,color='#E5E9ED',lw=.9,zorder=0)
        FIGURES.mkdir(parents=True,exist_ok=True)
        fig.savefig(FIGURES/'task-service.png',dpi=220,bbox_inches='tight',facecolor='white')
        plt.close(fig)


def md_table(name, headers, rows, caption):
    lines=['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']
    lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
    (TABLES/name).write_text('\n'.join(lines)+'\n\n: '+caption+'\n')


def worked_request():
    """We select the first request with two attempts, without filtering by outcome."""
    analysis=json.loads((TABLES/'analysis-manifest.json').read_text())
    candidates=[ROOT/name for name in analysis['source_manifests_sha256']
                if (ROOT/name/'baseline/adaptive_immediate/20261016/request-evaluations.csv').exists()]
    if len(candidates)!=1:
        raise ValueError('Worked example needs one analysed baseline/immediate/20261016 collection')
    collection=candidates[0];run=collection/'baseline/adaptive_immediate/20261016'
    evaluation_path=run/'request-evaluations.csv'
    with evaluation_path.open() as stream:
        examples=[r for r in csv.DictReader(stream) if int(r['attempt_count'])==2]
    final=min(examples,key=lambda r:int(r['request_id']));rid=int(final['request_id'])
    def matching(path):
        with path.open() as stream:
            for line in stream:
                row=json.loads(line)
                if row.get('request_id',row.get('decision',{}).get('request_id'))==rid:
                    yield row
    request_path=collection/'inputs/baseline/20261016/requests.jsonl'
    request=next(matching(request_path))
    attempts=sorted(matching(run/'attempts.jsonl'),key=lambda r:r['attempt_number'])
    checks=sorted(matching(run/'checks.jsonl'),key=lambda r:r['completed_at_s'])
    controls=list(matching(run/'controls.jsonl'))
    initial=next(r['decision'] for r in matching(run/'decisions.jsonl') if r['phase']=='initial')
    predictions={r['action_id']:r['predicted_success'] for r in initial['nominations']}
    if len(attempts)!=2 or len(checks)!=2 or checks[0]['passed']:
        raise ValueError('Worked example does not match the bounded-recovery protocol')
    for field in ('work_units','energy_kwh','emissions_gco2'):
        if not math.isclose(sum(r[field] for r in attempts+controls),float(final[field]),abs_tol=1e-10):
            raise ValueError(f'Worked-example {field} fails saved-cost reconciliation')
    if not math.isclose(checks[-1]['completed_at_s']-request['arrival_time_s'],
                        float(final['response_latency_s']),abs_tol=1e-9):
        raise ValueError('Worked-example latency differs from the saved request evaluation')
    pretty=lambda action:action_label(action,'-')
    rows=[['Request information',f"{request['task_type'].replace('_',' ')}; workload size {request['size']:.3f}; "
           f"difficulty estimate {request['observed_difficulty']:.3f}; "
           f"time limit {request['deadline_s']-request['arrival_time_s']:.0f} s"],
          ['Predicted success chances','; '.join(f'{pretty(a)} {predictions[a]:.3f}' for a in predictions)]]
    for n,(attempt,check) in enumerate(zip(attempts,checks),1):
        rows.append([f'Attempt {n}',f"{pretty(attempt['action_id'])} at Site {SITE_NAMES[attempt['site_id']]}; "
                     f"estimated chance after checking {check['estimated_acceptance']:.4f}; "
                     +('check passes' if check['passed'] else 'check fails')])
    rows.append(['Recorded final result',f"{final['status']}; simulated acceptability {final['final_acceptable'].lower()}; "
                 f"response time {float(final['response_latency_s']):.3f} s; work {float(final['work_units']):.3f}; "
                 f"active electricity {float(final['energy_kwh'])*1000:.3f} Wh; "
                 f"emissions {float(final['emissions_gco2'])*1000:.3f} mgCO2"])
    md_table('worked-request.qmd',['Stage','Saved evidence'],rows,
             'Recorded two-attempt request under Immediate, selected without filtering for success. Costs include all searches, generated responses and checks. {#tbl-worked}')
    sources=[request_path,evaluation_path]+[run/name for name in
              ('attempts.jsonl','checks.jsonl','controls.jsonl','decisions.jsonl')]
    return {'scenario':'baseline','policy':'adaptive_immediate','seed':20261016,'request_id':rid,
            'selection':'lowest request_id with exactly two executed attempts; no outcome filter',
            'source_files_sha256':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sources}}


def main():
    FIGURES.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':13,'axes.labelsize':13,'xtick.labelsize':12.5,'ytick.labelsize':12.5,
                         'legend.fontsize':12.5,'axes.spines.top':False,'axes.spines.right':False,
                         'savefig.dpi':190,'font.family':'DejaVu Sans'})
    summary=read('policy_summary.csv');paired=read('paired_summary.csv');daily=read('daily_metrics.csv')
    lookup={(r['scenario'],r['policy'],r['metric']):r for r in summary}
    def value(policy,metric,scenario='baseline',field='mean'):
        return float(lookup[scenario,policy,metric][field])
    def pair(base,prop,metric,field='mean',scenario='baseline'):
        return float(next(r[field] for r in paired if r['scenario']==scenario and r['baseline']==base
                          and r['proposed']==prop and r['metric']==metric))
    def save(fig,name):
        fig.savefig(FIGURES/name,bbox_inches='tight',facecolor='white');plt.close(fig)

    workflow_figure()
    quality_resource_figure(value)
    config=json.loads((ROOT/'config.json').read_text())
    placement_figure(config,value)

    task=read('task_summary.csv')
    task_order=('routine','reasoning','open_ended')
    task_service_figure(task)

    md_table('main-comparison.qmd',['Policy','Acceptable on time (%)','Work/request','Mean time (s)','mgCO2/request'],
        [[label,f"{value(p,'acceptable_on_time_completion_rate')*100:.2f}",
          f"{value(p,'work_units')/value(p,'arrival_count'):.3f}",f"{value(p,'mean_latency_s'):.2f}",
          f"{value(p,'emissions_per_arrival_gco2')*1000:.3f}"] for p,label in LABELS.items()],
        'Five-day baseline results. Work/request pools total work over total arrivals; other columns average daily metrics. Response times use returned responses. {#tbl-main}')
    allocation=read('allocation.csv')
    def additional_share(p,seed):
        rows=[r for r in allocation if r['scenario']=='baseline' and r['policy']==p and r['seed']==seed]
        return sum(int(r['attempt_count']) for r in rows if r['action'].endswith('_additional'))/sum(int(r['attempt_count']) for r in rows)
    md_table('effort-recovery.qmd',['Policy','Additional effort (%)','Second attempt (%)','95th percentile (s)'],
        [[LABELS[p],f"{np.mean([additional_share(p,r['seed']) for r in daily if r['scenario']=='baseline' and r['policy']==p])*100:.2f}",
          f"{value(p,'escalation_rate')*100:.2f}",f"{value(p,'tail_latency_s'):.2f}"]
         for p in ('fixed_B','adaptive_immediate','adaptive_site_earliest','adaptive_flexible')],
        'Five-day baseline means. Effort percentages use generated responses; retry percentages use requests. The final column averages daily 95th percentiles. {#tbl-effort}')
    def task_value(p,t,m):
        return float(next(r['mean'] for r in task if r['scenario']=='baseline' and r['policy']==p and r['task_type']==t and r['metric']==m))
    md_table('task-diagnostics.qmd',['Task','On time + acceptable (%)','Mean time (s)','Second attempt (%)'],
        [[t.replace('_',' ').capitalize(),f"{task_value('adaptive_immediate',t,'acceptable_on_time_completion_rate')*100:.2f}",
          f"{task_value('adaptive_immediate',t,'mean_latency_s'):.2f}",f"{task_value('adaptive_immediate',t,'escalation_rate')*100:.2f}"]
         for t in task_order],
        "Immediate's five-day task means, with 100% coverage throughout. Retry percentages use requests; response times use returned responses. {#tbl-task-diagnostics}")
    pairs=[('fixed_B','adaptive_immediate'),('adaptive_immediate','adaptive_site_earliest'),
           ('adaptive_site_earliest','adaptive_flexible')]
    md_table('paired-comparison.qmd',['Change','Mean saving (%)','Day range (%)','Quality change (pp)'],
        [[LABELS[a]+' to '+LABELS[b],f"{pair(a,b,'emission_saving_fraction')*100:.2f}",
          f"{pair(a,b,'emission_saving_fraction','minimum')*100:.2f} to {pair(a,b,'emission_saving_fraction','maximum')*100:.2f}",
          f"{pair(a,b,'acceptable_on_time_completion_rate_difference')*100:+.3f}"] for a,b in pairs],
        'Paired five-day emission savings and service changes. Saving = 100(1 - proposed/baseline); ranges span daily minima and maxima. {#tbl-paired}')
    waiting=read('waiting.csv')
    def site_share(p,seed,site):
        group=[r for r in allocation if r['scenario']=='baseline' and r['policy']==p and r['seed']==seed]
        return sum(int(r['attempt_count']) for r in group if r['site']==site)/sum(int(r['attempt_count']) for r in group)
    md_table('placement-allocation.qmd',['Policy','Site X (%)','Site Y (%)','Site Z (%)','Deferrable wait (s)'],
        [[LABELS[p]]+[f"{np.mean([site_share(p,r['seed'],site) for r in daily if r['scenario']=='baseline' and r['policy']==p])*100:.2f}" for site in ('A','B','C')]
         +[f"{np.mean([float(r['mean_wait_per_arrival_s']) for r in waiting if r['scenario']=='baseline' and r['policy']==p and r['deadline_class']=='deferrable']):.2f}"]
         for p in ('adaptive_immediate','adaptive_site_earliest','adaptive_flexible')],
        'Five-day means. Site shares count generation attempts; waiting sums across attempts per two-hour-deadline request, excluding communication and processing. {#tbl-allocation}')
    md_table('stress-results.qmd',['Case','Policy','Acceptable on time (%)','Coverage (%)','mgCO2 / arrival'],
        [[SCENARIOS[r['scenario']],LABELS[r['policy']],f"{float(r['acceptable_on_time_completion_rate'])*100:.2f}",
          f"{float(r['coverage'])*100:.2f}",f"{float(r['emissions_per_arrival_gco2'])*1000:.3f}"]
         for r in daily if r['scenario']!='baseline'],
        'One-day control and stress comparisons. Policies share requests and potential outcomes within each case; the burst adds requests. {#tbl-stress}')
    pre=list(csv.DictReader((ROOT/'results/runs/final/pre-answer/validation-metrics.csv').open()))
    calibration_paths=calibration_figure(config['ordering']['actions'])
    md_table('predictor-diagnostics.qmd',['Action','Held-out outcomes','Brier loss'],
        [[action_label(r['action_id']),r['count'],f"{float(r['brier_score']):.5f}"] for r in pre],
        'Before-answer prediction errors on 1,000 validation outcomes per model/effort choice. {#tbl-predictor}')
    errors=read('routed_checker_errors.csv')
    md_table('checker-shift.qmd',['Case','Checked','False acceptance (%)','False rejection (%)','Bad among passed (%)'],
        [[SCENARIOS[r['scenario']],r['checked_responses'],f"{float(r['false_acceptance_rate'])*100:.2f}",
          f"{float(r['false_rejection_rate'])*100:.2f}",f"{float(r['unacceptable_among_passed_rate'])*100:.2f}"]
         for r in errors if r['policy']=='adaptive_immediate' and r['seed']=='20261016'
         and r['task_type']=='all' and r['scenario'] in ('baseline','poor_information')],
        "Immediate's checking errors. False acceptance divides by unacceptable checked responses; false rejection by acceptable checked responses. Bad among passed divides by passed responses. {#tbl-checker-shift}")
    rebound=read('rebound.csv')
    rr=[]
    for a,b in [('fixed_B','adaptive_immediate'),('fixed_B','adaptive_flexible'),('adaptive_site_earliest','adaptive_flexible')]:
        group=[float(r['fixed_average_extra_demand_fraction'])*100 for r in rebound if r['scenario']=='baseline' and r['baseline']==a and r['proposed']==b]
        rr.append([LABELS[a]+' to '+LABELS[b],f'{np.mean(group):.2f}',f'{min(group):.2f} to {max(group):.2f}'])
    md_table('rebound-results.qmd',['Change','Mean extra demand (%)','Day range (%)'],rr,
        'Break-even demand growth with fixed emissions per arrival. Means and ranges use five daily thresholds. {#tbl-rebound}')
    growth=read('demand_growth.csv')[0]
    macros={'ImmediateQuality':value('adaptive_immediate','acceptable_on_time_completion_rate')*100,
        'BQuality':value('fixed_B','acceptable_on_time_completion_rate')*100,
        'ImmediateSaving':pair('fixed_B','adaptive_immediate','emission_saving_fraction')*100,
        'WaitSaving':pair('adaptive_site_earliest','adaptive_flexible','emission_saving_fraction')*100,
        'FlexibleMinutes':value('adaptive_flexible','mean_latency_s')/60,
        'SiteSeconds':value('adaptive_site_earliest','mean_latency_s'),
        'GrowthArrivals':float(growth['extra_arrival_fraction'])*100,
        'GrowthTotal':float(growth['total_emission_change_fraction'])*100,
        'GrowthPerRequest':float(growth['per_arrival_emission_saving_fraction'])*100}
    macros.update({'ImmediateSeconds':value('adaptive_immediate','mean_latency_s'),
        'BSeconds':value('fixed_B','mean_latency_s'),
        'ImmediatePninetyfive':value('adaptive_immediate','tail_latency_s'),
        'BPninetyfive':value('fixed_B','tail_latency_s'),
        'SiteSaving':pair('adaptive_immediate','adaptive_site_earliest','emission_saving_fraction')*100})
    macros['FixedAOpenQuality']=float(next(r['mean'] for r in task if r['scenario']=='baseline' and r['policy']=='fixed_A'
         and r['task_type']=='open_ended' and r['metric']=='acceptable_on_time_completion_rate'))*100
    service_days=sum(r['deadline_service_nonworse']=='True' and r['all_task_success_rates_nonworse']=='True'
                     for r in rebound if r['scenario']=='baseline' and r['baseline']=='adaptive_site_earliest'
                     and r['proposed']=='adaptive_flexible')
    (TABLES/'report-values.tex').write_text('% We generate these values with scripts/make_report.py.\n'+
        '\n'.join('\\newcommand{\\'+key+'}{'+f'{v:.2f}'+'}' for key,v in macros.items())+'\n')
    with (TABLES/'report-values.tex').open('a') as stream:stream.write('\\newcommand{\\SiteServiceDays}{'+str(service_days)+'}\n')
    example_provenance=worked_request()
    files=list(FIGURES.glob('*.png'))+list(TABLES.glob('*.qmd'))+[TABLES/'report-values.tex']
    provenance={'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'analysis_manifest_sha256':hashlib.sha256((TABLES/'analysis-manifest.json').read_bytes()).hexdigest(),
        'configuration_sha256':hashlib.sha256((ROOT/'config.json').read_bytes()).hexdigest(),
        'historical_diagnostics_sha256':hashlib.sha256((ROOT/'results/runs/final/pre-answer/validation-metrics.csv').read_bytes()).hexdigest(),
        'calibration_inputs_sha256':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in calibration_paths},
        'worked_request':example_provenance,
        'files':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (TABLES/'presentation-manifest.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(f'Created {len(files)} report figures, table fragments and value files.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration-only',action='store_true',
                        help='refresh the calibration figure from compact saved diagnostics')
    parser.add_argument('--task-service-only',action='store_true',
                        help='refresh the task service figure from the saved summary')
    args=parser.parse_args()
    if args.calibration_only and args.task_service_only:
        parser.error('choose only one figure refresh option')
    if args.calibration_only:
        paths=calibration_figure(json.loads((ROOT/'config.json').read_text())['ordering']['actions'])
        manifest_path=TABLES/'presentation-manifest.json'
        manifest=json.loads(manifest_path.read_text())
        figure='results/figures/historical-calibration.png'
        manifest['files'][figure]=hashlib.sha256((ROOT/figure).read_bytes()).hexdigest()
        manifest['calibration_figure_refresh']={
            'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'inputs_sha256':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in paths}}
        manifest['calibration_inputs_sha256']=manifest['calibration_figure_refresh']['inputs_sha256']
        metrics=ROOT/'results/runs/final/pre-answer/validation-metrics.csv'
        if metrics.exists():
            manifest['historical_diagnostics_sha256']=hashlib.sha256(metrics.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
        print('Updated historical-calibration.png and its presentation provenance.')
    elif args.task_service_only:
        task_service_figure(read('task_summary.csv'))
        manifest_path=TABLES/'presentation-manifest.json'
        manifest=json.loads(manifest_path.read_text())
        figure='results/figures/task-service.png'
        manifest['files'][figure]=hashlib.sha256((ROOT/figure).read_bytes()).hexdigest()
        manifest['task_service_figure_refresh']={
            'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'inputs_sha256':{'results/tables/task_summary.csv':
                hashlib.sha256((TABLES/'task_summary.csv').read_bytes()).hexdigest()}}
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
        print('Updated task-service.png and its presentation provenance.')
    else:
        main()
