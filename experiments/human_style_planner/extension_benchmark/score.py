"""Independently replay frozen full plans, then compare on exactly the same starts."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'assessment'))
sys.path.insert(0, str(ROOT/'solver'))
from analyze import display_moves, summarize
from human_judge import canonical, load, score
from trajectory import evaluate
from verify_outputs import inspect

METRICS = ('judge','htm','judge_emitted','htm_reduced','bd_best_fixed_grip','reorientation_proxy','milestone_progress','instructions')


def score_method(path, ordered, judge):
    manifest = {row['id']:row for row in ordered}
    out = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        ident = row['id']
        if row['method'] != path.stem or ident in out or row['scramble_moves'] != manifest[ident]['scramble_moves']:
            raise ValueError(f'Unexpected method, duplicate, or wrong scramble: {path}, {ident}')
        valid = inspect(row)
        if not valid or not row['staged']:
            raise ValueError(f'Unverified or incomplete plan: {path}, {ident}')
        moves = row['moves']
        result = evaluate(row['scramble_moves'], moves)
        printed = display_moves(row['instructions'])
        reduced = canonical(moves)
        if not result['solved'] or canonical(printed) != reduced or len(row['instructions'])>10:
            raise ValueError(f'Failed independent physical audit: {path}, {ident}')
        result.update(id=ident, method=path.stem, seconds=row['timing_s'],
                      judge=score(judge, row['scramble_moves'], reduced),
                      judge_emitted=score(judge, row['scramble_moves'], moves), htm_reduced=len(reduced),
                      instructions=len(row['instructions']),
                      rotations=row['rotations'], display_bd=sum(t<18 and t//3 in (3,5) for t in printed))
        out[ident] = result
    if out.keys()!=manifest.keys():
        raise ValueError(f'Incomplete official cases in {path}')
    return [out[row['id']] for row in ordered]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods',nargs='+',help='Default: score all published methods under results/.')
    parser.add_argument('--original',action='store_true',help='Re-evaluate the original 240 on both metric representations')
    args = parser.parse_args()
    outdir = HERE/'original' if args.original else HERE
    torch.set_num_threads(1)
    case_file = ROOT/'data/wca_benchmark.jsonl' if args.original else HERE/'manifest.jsonl'
    expected = (json.loads((HERE/'original/protocol.json').read_text())['original_manifest_sha256']
                if args.original else json.loads((HERE/'manifest_metadata.json').read_text())['sha256'])
    if hashlib.sha256(case_file.read_bytes()).hexdigest() != expected:
        raise ValueError('The benchmark input differs from its frozen manifest')
    cases = [json.loads(s) for s in case_file.read_text().splitlines()]
    paths = [outdir/'results'/(m+'.jsonl') for m in args.methods] if args.methods else sorted((outdir/'results').glob('*.jsonl'))
    if args.original:
        supplement = ROOT/'search_extension/original'
        if args.methods:
            paths = [path if path.is_file() else supplement/path.name for path in paths]
        else:
            paths.extend(path for path in sorted(supplement.glob('*.jsonl')) if path.stem.startswith(('mean_', 'rollout_', 'lookahead_', 'dual_')) or path.stem == 'fixed_prior')
    if not paths: raise ValueError('No complete result files available')
    judge = load(ROOT/'assessment/results/style_judge.pt')
    comparisons = {}
    summary = {}
    raw = {}
    cached = {}
    previous_csv = outdir/'per_solve.csv'
    previous_meta = outdir/'verified_files.json'
    signatures = {}
    shared_hash = hashlib.sha256(Path(__file__).read_bytes() + case_file.read_bytes() +
                   (ROOT/'assessment/results/style_judge.pt').read_bytes())
    for source in ('assessment/analyze.py','assessment/human_judge.py','assessment/trajectory.py',
                   'assessment/cube_graph.py','solver/verify_outputs.py','solver/cube.py','solver/planner.py'):
        shared_hash.update((ROOT/source).read_bytes())
    context = shared_hash.hexdigest()
    if previous_csv.is_file() and previous_meta.is_file():
        meta = json.loads(previous_meta.read_text())
        if meta['context'] == context and meta['table'] == hashlib.sha256(previous_csv.read_bytes()).hexdigest():
            with previous_csv.open() as f:
                for r in csv.DictReader(f):
                    for k in ('seconds','judge','judge_emitted','milestone_progress'):
                        r[k] = float(r[k])
                    for k in ('htm','htm_reduced','rotations','instructions','display_bd','bd_fixed',
                              'bd_best_fixed_grip','distinct_early_stages','reorientation_proxy'):
                        r[k] = int(r[k])
                    r['solved'] = r['solved']=='True'
                    r['milestone_turns'] = json.loads(r['milestone_turns'])
                    cached.setdefault(r['method'],[]).append(r)
            signatures = meta['inputs']
    fingerprints = {}
    for path in paths:
        sig = hashlib.sha256(path.read_bytes()).hexdigest()
        fingerprints[path.stem] = sig
        if signatures.get(path.stem) == sig and path.stem in cached:
            rows = cached[path.stem]
        else:
            rows = score_method(path,cases,judge)
        raw[path.stem] = rows
        summary[path.stem] = summarize(rows)
        for metric in ('judge_emitted', 'htm_reduced'):
            summary[path.stem][metric] = float(np.mean([r[metric] for r in rows]))
    counts = np.random.default_rng(80371).multinomial(len(cases),np.full(len(cases),1/len(cases)),size=10000).astype(np.float64)
    for left,right in itertools.combinations(sorted(raw),2):
        deltas = np.array([[a[m]-b[m] for m in METRICS] for a,b in zip(raw[left],raw[right])])
        intervals = np.quantile(counts@deltas/len(cases),(.025,.975),axis=0)
        detail = {m:[float(deltas[:,i].mean()),*intervals[:,i].tolist()] for i,m in enumerate(METRICS)}
        detail['higher_style'] = int(np.sum(deltas[:,0]>0))
        detail['identical_style'] = int(np.sum(deltas[:,0]==0))
        detail['n'] = len(cases)
        comparisons[left+' minus '+right] = detail
    (outdir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (outdir/'paired.json').write_text(json.dumps(comparisons,indent=2)+'\n')
    with (outdir/'per_solve.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=['id','method','solved','seconds','instructions','htm','judge','judge_emitted','htm_reduced',
                         'milestone_progress','distinct_early_stages','rotations','display_bd','bd_fixed','bd_best_fixed_grip',
                         'reorientation_proxy','cross_face','milestone_turns'])
        writer.writeheader()
        for data in raw.values():
            writer.writerows(data)
    previous_meta.write_text(json.dumps(dict(context=context,inputs=fingerprints,
        table=hashlib.sha256(previous_csv.read_bytes()).hexdigest()),indent=2)+'\n')
    with (outdir/'paired.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['left_minus_right','metric','difference','ci95_low','ci95_high','n'])
        for key, vals in comparisons.items():
            for m in METRICS:
                writer.writerow([key,m,*vals[m],len(cases)])
    print('Validated',sum(len(v) for v in raw.values()),'complete plans from',len(raw),'methods.')


if __name__ == '__main__':
    main()
