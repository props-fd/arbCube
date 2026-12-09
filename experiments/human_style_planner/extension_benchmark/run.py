"""Generate complete frozen-beam plans and atomically publish one file per method."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'solver'))
from cube import GOAL
from planner import MarkovScore, Oracle, PolicyScore, search
from tree_control import BoostedScore

CHECKPOINTS = {
    'graph': 'history_graph.pt', 'graph_self': 'history_self.pt',
    'cubie_graph': 'cubie_graph.pt', 'cubie_rewired': 'cubie_rewired.pt',
    'cubie_graph_extended':'cubie_graph_extended.pt', 'cubie_rewired_extended':'cubie_rewired_extended.pt',
    'cubie_graph_ensemble':'cubie_graph_ensemble.pt', 'cubie_rewired_ensemble':'cubie_rewired_ensemble.pt',
}
METHODS = ('rule', 'markov', 'boosted', 'cubie_tree_g0', 'cubie_tree_g2', *CHECKPOINTS)


def cubie_tree():
    sys.path.insert(0, str(ROOT/'model'))
    from boosted_policy import load_boosted_policy
    scorer = PolicyScore()
    scorer.history = True
    scorer.model = load_boosted_policy(family='cubie')
    scorer.predict = lambda states, histories, model: model.predict(states, histories)
    return scorer


def run(method, original=False):
    outdir = HERE/'original' if original else HERE
    manifest = ROOT/'data/wca_benchmark.jsonl' if original else HERE/'manifest.jsonl'
    expected = (json.loads((HERE/'original/protocol.json').read_text())['original_manifest_sha256']
                if original else json.loads((HERE/'manifest_metadata.json').read_text())['sha256'])
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != expected:
        raise ValueError('The benchmark input differs from its frozen manifest')
    records = [json.loads(s) for s in manifest.read_text().splitlines()]
    checkpoint_dir = ROOT/'model/checkpoints'
    if method in CHECKPOINTS:
        scorer = PolicyScore(checkpoint_dir/CHECKPOINTS[method])
    elif method == 'markov':
        scorer = MarkovScore(checkpoint_dir/'history_graph.pt')
    elif method == 'boosted':
        scorer = BoostedScore()
    elif method.startswith('cubie_tree'):
        scorer = cubie_tree()
    else:
        scorer = None
    gamma = 2. if method in CHECKPOINTS or method=='cubie_tree_g2' else 0.
    oracle = Oracle()
    dest = outdir/'results'/(method+'.jsonl')
    part = dest.with_suffix('.part')
    try:
        oracle.many([])
        if scorer:
            scorer.add([GOAL])
        with part.open('w') as out:
            for rec in records:
                if scorer:
                    scorer.cache.clear()
                then = time.perf_counter()
                plan = search(rec['scramble_moves'], oracle, scorer, beta=8., weight=.2, beam=3, variants=2,
                              stage_weight=gamma, rule=method=='rule')
                row = {**{k:rec[k] for k in ('id','competition_id','scramble_moves')},
                       **plan,'method':method,'timing_s':time.perf_counter()-then}
                out.write(json.dumps(row,separators=(',',':'))+'\n')
        part.replace(dest)
    finally:
        oracle.close()
        if isinstance(scorer, BoostedScore):
            scorer.close()
        elif method.startswith('cubie_tree'):
            scorer.model.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('methods', nargs='+', choices=METHODS)
    parser.add_argument('--original',action='store_true',help='Use the original 240 held-out WCA scrambles')
    args = parser.parse_args()
    torch.set_num_threads(1)
    for method in args.methods:
        run(method, args.original)
        print('completed', method, flush=True)
