"""Learn a portable initial-frame style prior from only the human-policy training fold.

The main policy scores the moves a cuber sees in a chosen grip. This independent
Markov sequence prior undoes physical viewing rotations so identical trajectories
receive the same style contribution for every displayed grip.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from mean_search import ROOT, HERE, open_guide
from benchmark import load_rows, result
from cube import GOAL, HOLDS, display
from planner import Oracle, search

sys.path.insert(0, str(ROOT / "assessment"))
from human_judge import canonical, load, score


class FixedFramePrior:
    """Four previous turns with recursive count-weighted suffix backoff."""
    def __init__(self, counts):
        self.counts = counts
        self.cost = lru_cache(maxsize=8192)(self._cost)

    def _cost(self, suffix):
        # Five pseudocounts from the preceding (shorter) order distinguish
        # rare expert algorithms from genuinely well-sampled contexts.
        backoff = np.exp(-self.cost(suffix[1:])) if suffix else np.full(18, 1/18)
        values = self.counts.get(suffix)
        if values is None:
            return -np.log(backoff)
        return -np.log((values + 5*backoff)/(np.sum(values) + 5))

    def path(self, moves):
        history = (18,18,18,18)
        total = 0.
        for i in range(len(moves)):
            total += self.cost(history)[moves[i]]
            history = (*history[1:], moves[i])
        return total

    @classmethod
    def load(cls):
        with np.load(HERE / "fixed_frame_counts.npz") as data:
            return cls({tuple(int(x) for x in key if x >= 0): val for key,val in zip(data['keys'], data['counts'])})


def fit():
    data = ROOT / "data/human_trajectories.jsonl.gz"
    counts = defaultdict(Counter)
    n = turns = 0
    with gzip.open(data, 'rt') as f:
        for row in map(json.loads,f):
            if row['split_id'] != 0:
                continue
            history = (18,18,18,18)
            actions = canonical(row['actions'])
            for a in actions:
                counts[()][a] += 1
                for k in range(1,5):
                    counts[history[-k:]][a] += 1
                history = (*history[1:],a)
            n += 1
            turns += len(actions)
    assert n == 4505
    ordered = sorted(counts)
    keys = np.array([k+(-1,)*(4-len(k)) for k in ordered],dtype=np.int8)
    values = np.array([[counts[k][a] for a in range(18)] for k in ordered],dtype=np.int32)
    np.savez_compressed(HERE/"fixed_frame_counts.npz",keys=keys,counts=values)
    (HERE/"fixed_frame_training.json").write_text(json.dumps(
        dict(solves=n, canonical_turns=turns, contexts=len(ordered), source=data.name,
             sha256=hashlib.sha256(data.read_bytes()).hexdigest(), backoff_count=5,
             previous_actions=4, held_policy_weight=.5),indent=2)+"\n")


def make_frame_rank(prior, policy_weight=.5):
    """Return (branch cost, clear per-scramble cache) for any candidate generator.

    With policy_weight=0 the search can pass policy=None for the pure n-gram.
    """
    if not 0 <= policy_weight <= 1:
        raise ValueError("policy_weight must be in [0,1]")
    cached = lru_cache(maxsize=2048)(prior.path)

    def rank(branch):
        length = len(branch.moves)
        actions = length + int(length > 0 and bool(HOLDS[branch.cross]))
        sequence_mean = cached(branch.moves)/max(1,length)
        imitation_mean = branch.nll/max(1,actions)
        if policy_weight == 0.:
            return sequence_mean + .005*length
        return ((1-policy_weight)*sequence_mean + policy_weight*imitation_mean
                + .005*(length + .2*branch.remaining))

    return rank, cached.cache_clear


def generate(method, manifest, destination):
    guide = None if method == "fixed_prior" else open_guide(method)
    prior = FixedFramePrior.load()
    rank, clear = make_frame_rank(prior, 0. if guide is None else .5)
    oracle = Oracle()
    destination.parent.mkdir(parents=True,exist_ok=True)
    tmp=destination.with_suffix('.part')
    try:
        if guide is not None:
            guide.add([GOAL])
        oracle.many([])
        with tmp.open('w') as out:
            for row in load_rows(manifest):
                if guide is not None:
                    guide.cache.clear()
                clear()
                scramble=row['scramble_moves']
                base={k:row[k] for k in ('id','competition_id','scramble_moves','solver') if k in row}
                base['scramble']=display(scramble)
                started=time.perf_counter()
                plan=search(scramble,oracle,guide,beam=3,variants=2,stage_weight=0,rank_branch=rank)
                label = 'fixed_prior' if guide is None else 'dual_'+method
                record=result(base,label,plan,started)
                record.update(held_policy_weight=0. if guide is None else .5,compactness=.005)
                out.write(json.dumps(record,separators=(',',':'))+'\n')
        tmp.replace(destination)
    finally:
        oracle.close()
        if hasattr(guide,"close"):
            guide.close()


def select():
    methods=('cubie','tree')
    expected={r['id'] for r in load_rows(ROOT/'assessment/human_development.jsonl')}
    judge=load(ROOT/'assessment/results/style_judge.pt')
    metrics={}
    for method in methods:
        base=[r for r in load_rows(HERE/f'lookahead_development_{method}.jsonl') if not r['cross_lookahead']]
        mix=load_rows(HERE/f'dual_dev_{method}.jsonl')
        for dataset in (base,mix):
            assert len(dataset)==len(expected)==24 and {r['id'] for r in dataset}==expected
            key=dataset[0]['method']
            metrics[key]=dict(style=float(np.mean([score(judge,r['scramble_moves'],r['moves']) for r in dataset])),
                              htm=float(np.mean([r['htm'] for r in dataset])),
                              time=float(np.median([r['timing_s'] for r in dataset])))
    metrics['select_dual']=metrics['dual_cubie']['style']>metrics['mean_cubie']['style']
    (HERE/'dual_selection.json').write_text(json.dumps(metrics,indent=2)+"\n")
    print(metrics)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--fit',action='store_true')
    args.add_argument('--select',action='store_true')
    args.add_argument('--dev',action='store_true')
    args.add_argument('--method',choices=('cubie','rewired','tree','extended','rewired_extended','piece_tree','fixed_prior','ensemble','rewired_ensemble'))
    args.add_argument('--manifest',type=Path)
    args.add_argument('--out',type=Path)
    a=args.parse_args()
    torch.set_num_threads(1)
    if a.fit:
        fit()
    elif a.select:
        select()
    elif a.dev and a.method in ('cubie','tree'):
        generate(a.method,ROOT/'assessment/human_development.jsonl',HERE/f'dual_dev_{a.method}.jsonl')
    elif a.method and a.manifest and a.out:
        if not json.loads((HERE/'dual_selection.json').read_text())['select_dual']:
            raise SystemExit('Two-frame calibration did not improve the development graph.')
        generate(a.method,a.manifest,a.out)
    else:
        args.error('Use --fit, --select, --dev --method, or --method --manifest --out.')
