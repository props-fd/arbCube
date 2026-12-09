"""Print consistently oriented paired differences for the primary scientific comparisons."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SELECTION = (
    ('cubie_graph', 'graph'), ('cubie_graph', 'cubie_rewired'),
    ('cubie_graph', 'cubie_tree_g2'), ('cubie_graph', 'cubie_tree_g0'),
    ('cubie_graph', 'boosted_g2'), ('cubie_graph', 'boosted'), ('cubie_graph', 'markov'),
    ('cubie_graph', 'rule'), ('cubie_graph_ensemble', 'cubie_rewired_ensemble'),
    ('cubie_graph_ensemble','cubie_graph'), ('mean_cubie','mean_rewired'),
    ('lookahead_cubie','mean_cubie'), ('lookahead_cubie','lookahead_tree'),
    ('dual_cubie','cubie_graph'), ('dual_cubie','dual_rewired'), ('dual_cubie','dual_tree'),
    ('dual_cubie','fixed_prior'), ('dual_cubie','dual_piece_tree'),
    ('dual_ensemble','dual_rewired_ensemble'), ('dual_ensemble','dual_piece_tree'),
)


def main():
    paired = json.loads((HERE/'paired.json').read_text())
    with (HERE/'key_comparisons.csv').open('w') as out:
        writer = csv.writer(out)
        writer.writerow(('model','control','metric','difference','lower','upper','paired_scrambles'))
        for model, control in SELECTION:
            ordered = sorted((model, control))
            row = paired.get(' minus '.join(ordered))
            if row is None:
                continue
            for metric in ('judge','judge_emitted','htm','htm_reduced','bd_best_fixed_grip','reorientation_proxy'):
                value, lo, hi = row[metric]
                if ordered[0] != model:
                    value, lo, hi = -value, -hi, -lo
                writer.writerow([model,control,metric,value,lo,hi,row['n']])


if __name__ == '__main__':
    main()
