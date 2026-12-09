"""Audit full solutions independently, score them with a held-out human model, and compare paired methods."""
import argparse,csv,gzip,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from trajectory import BOARD, MOVE_NAMES, evaluate,ids
from human_judge import canonical,load,score

def display_moves(steps):
    names=(*MOVE_NAMES,*(f+s for f in 'xyz' for s in ('','2',"'")))
    return [names.index(t) for step in steps for t in step['notation'].split()]


def read_rows(path):
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as handle:
        yield from map(json.loads,handle)


def summarize(rows):
    ok=[r for r in rows if r['solved']]
    staged=[r for r in ok if r.get('instructions') is not None]
    times=np.array([r['seconds'] for r in rows if r['seconds'] is not None])
    res=dict(attempts=len(rows),solved=len(ok),staged=len(staged))
    for name in ['htm','judge','milestone_progress','distinct_early_stages','bd_fixed','bd_best_fixed_grip','reorientation_proxy','rotations','display_bd','instructions']:
        obs=[r[name] for r in ok if r.get(name) is not None]
        if obs:res[name]=float(np.mean(obs))
    res['max_steps']=max((r['instructions'] for r in staged),default=None)
    if len(times):res.update(p50_seconds=float(np.median(times)),p95_seconds=float(np.quantile(times,.95)),max_seconds=float(times.max()),under2=int((times<2).sum()),under15=int((times<15).sum()))
    return res


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('project',type=Path);a=p.parse_args();root=a.project
    out=root/'assessment'/'results';guide=load(out/'style_judge.pt');torch.set_num_threads(2)
    filedir=root/'solver'/'results'
    specs={'wca': ['wca_classical','wca_guided','wca_rerank','wca_history_guided','wca_history_rerank','wca_history_short','wca_ablations','wca_markov','wca_boosted','wca_boosted_tuned','wca_long_graph'],
           'paired_human': ['human_guided','human_history','human_markov','human_boosted','human_boosted_tuned','human_long_graph'],
           'development':['dev_sweep','dev_history_sweep','dev_stage_sweep','dev_boosted_sweep']}
    records=[]
    human_bench={r['id']:r for r in read_rows(root/'assessment'/'human_benchmark.jsonl')}
    for cohort,files in specs.items():
        source=[]
        for name in files:
            file=filedir/(name+'.jsonl')
            if file.exists():
                for r in read_rows(file):
                    if name=='wca_ablations':
                        r['method']={'guided':'guided_no_augmentation','flat':'guided_no_cubie'}[r['method']]
                    if name.startswith('dev_history') or name.startswith('dev_stage'):
                        r['method']=name+'_'+r['method']
                    if name=='human_history' and r['method']=='rerank_cfop':
                        r['method']='rerank_cfop_history'
                    source.append(r)
        if cohort=='wca':
            starts={r['id']:r for r in read_rows(root/'data'/'wca_benchmark.jsonl')}
            for d in read_rows(root/'assessment'/'deepcube'/'primary.jsonl'):
                source.append(dict(id=d['id'],method='DeepCubeA primary',moves=d['moves'],scramble_moves=starts[d['id']]['scramble_moves'],
                                   timing_s=d['seconds'],verified=d['moves'] is not None,staged=False))
        if cohort=='paired_human':
            by_id={r['id']:r for r in read_rows(root/'data'/'human_trajectories.jsonl.gz') if r['id'] in human_bench}
            for key,bench in human_bench.items():
                original=by_id[key]
                a=original['actions']
                source.append(dict(id=key,method='recorded human',moves=bench['human'],scramble_moves=bench['scramble_moves'],
                                   rotations=original['explicit_rotations'],display_bd=sum(m//3 in (3,5) for m in a if m<18),
                                   timing_s=None,staged=False))
        seen=set()
        for r in source:
            ident=r['id']; method=r['method']
            if (ident,method) in seen:continue
            seen.add((ident,method))
            moves=r.get('moves')
            entry=dict(cohort=cohort,id=ident,method=method,seconds=r.get('timing_s'),instructions=None,solved=False,rotations=r.get('rotations'),display_bd=r.get('display_bd'))
            if moves is not None and r.get('verified',True):
                scramble=r['scramble_moves']
                entry.update(evaluate(scramble,moves)); assert entry['solved']
                entry['judge']=score(guide,scramble,moves)
                if r.get('staged'):
                    printed=display_moves(r['instructions'])
                    physical=canonical(printed)
                    # Merge any adjacent equal-face turns across stage boundaries in the authoritative path too.
                    if physical!=canonical(moves):
                        raise ValueError(('Printed hold or moves disagree with returned path',ident,method))
                    entry['instructions']=len(r['instructions'])
                    entry['display_bd']=sum(m//3 in (3,5) for m in printed if m<18)
                    assert entry['instructions']<=10
            records.append(entry)
    keys=['cohort','id','method','solved','seconds','htm','judge','instructions','rotations','display_bd','bd_fixed','bd_best_fixed_grip','reorientation_proxy','distinct_early_stages','milestone_progress','cross_face','milestone_turns']
    with (out/'per_solve.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(records)
    split=defaultdict(lambda:defaultdict(list))
    for r in records:split[r['cohort']][r['method']].append(r)
    report={c:{m:summarize(v) for m,v in methods.items()} for c,methods in split.items()}
    (out/'system_metrics.json').write_text(json.dumps(report,indent=2))
    paired={}
    for cohort,methods in split.items():
        for left in methods:
            if not left.startswith(('guided','history')):continue
            for right in methods:
                if left==right:continue
                a={r['id']:r for r in methods[left] if r['solved']};b={r['id']:r for r in methods[right] if r['solved']}
                keys=sorted(a.keys()&b.keys())
                if len(keys)<2:continue
                # Each WCA start comes from one different competition; matched-reconstruction starts come from different athletes.
                counts=np.random.default_rng(2193).multinomial(len(keys),np.full(len(keys),1/len(keys)),size=4000)
                d={}
                for metric in ['judge','htm','reorientation_proxy','milestone_progress','bd_best_fixed_grip']:
                    delta=np.array([a[k][metric]-b[k][metric] for k in keys])
                    low,high=np.quantile(counts@delta/len(keys),[.025,.975]);d[metric]=[float(delta.mean()),float(low),float(high)]
                d['n']=len(keys);paired[cohort+'|'+left+'|'+right]=d
    (out/'paired_intervals.json').write_text(json.dumps(paired,indent=2))
    print({c:{m:(x['solved'],round(x.get('judge',0),3),round(x.get('htm',0),1)) for m,x in ms.items()} for c,ms in report.items()},flush=True)
if __name__=='__main__':main()
