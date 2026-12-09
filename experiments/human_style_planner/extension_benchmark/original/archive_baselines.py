"""Extract the frozen, previously published WCA runs by their unambiguous method labels."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = {
    'graph': ('wca_history_guided','guided_history'),
    'graph_self': ('wca_history_guided','flat_history'),
    'graph_no_stage': ('wca_history_guided','guided_history_nomacro~0'),
    'graph_long': ('wca_long_graph','guided_graph_long'),
    'graph_long_self': ('wca_long_graph','flat_self_long'),
    'markov': ('wca_markov','markov'),
    'boosted': ('wca_boosted_tuned','boosted_tuned'),
    'boosted_g2': ('wca_boosted','boosted'),
    'rule': ('wca_classical','rule'),
}
if __name__ == '__main__':
    (HERE/'results').mkdir(exist_ok=True)
    for label,(source,old) in SPEC.items():
        rows = [json.loads(s) for s in (ROOT/'solver/results'/(source+'.jsonl')).read_text().splitlines()]
        matching = [{**r,'method':label} for r in rows if r['method']==old]
        assert len(matching)==len({r['id'] for r in matching})==240
        (HERE/'results'/(label+'.jsonl')).write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in matching))
