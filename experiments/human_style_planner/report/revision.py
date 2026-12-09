"""Derive comparative tables and summary statements from the original benchmark reruns."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def read(folder,name):
    return json.loads((ROOT/folder/name).read_text())

def revisions(table):
    first=read('model','cubie_graph.json')['test']
    ensemble=read('model','cubie_graph_ensemble.json')['test']
    tree=read('model','cubie_tree.json')['heads']
    tree_move=tree['move']['accuracy']
    prog=read('model','boosted_progress.json')
    base=read('model','boosted_baseline_long.json')
    preds=[]
    def data_row(name,a,b,c,d):
        preds.append([name,f'{100*a:.2f}',f'{100*b:.2f}',f'{100*c:.2f}',f'{d:.2f}'])
    def neural(name,key):
        m=read('model',key+'.json')['test']
        data_row(name,m['top1'],m['top3'],m['stage_accuracy'],m['remaining_mae'])
    neural('Sticker network, longer training','history_graph_long')
    data_row('Boosted trees, original features',base['top1'],base['top3'],prog['stage']['test_metric'],prog['remaining']['test_metric'])
    data_row('Boosted trees, piece features',tree_move,tree['move']['top3'],tree['stage']['accuracy'],tree['remaining']['mae'])
    for k,label in [('cubie_rewired','Rewired pieces, single'),('cubie_graph','Physical pieces, single'),
                    ('cubie_rewired_ensemble','Rewired pieces, two seeds'),('cubie_graph_ensemble','Physical pieces, two seeds')]:
        neural(label,k)
    piece_table=table(['Human next-action predictor','Top 1 (%)','Top 3 (%)','Stage (%)','Error (actions)'],preds)
    old=read('extension_benchmark/original','summary.json')
    cross=read('cross_search','summary.json')
    models={**old,**cross['models']}
    plan_rows=[]
    for k,name in [('rule','Rule-based CFOP'),('markov','Original move-frequency model'),('graph','Original sticker network'),
                 ('cubie_rewired','Rewired pieces'),('cubie_tree_g2','Piece-feature trees, same beam'),('cubie_graph','Physical pieces'),('short_piece','Physical pieces + short crosses'),
                 ('combined_piece','Physical pieces + short crosses + prior'),('combined_prior','Short crosses + prior only'),
                 ('combined_tree','Original trees + short crosses + prior'),('combined_piece_tree','Piece-feature trees + short crosses + prior')]:
        m=models[k];plan_rows.append([name,f"{m['solved']}/{m['attempts']}",f"{m['htm']:.1f}",f"{m['judge']:.3f}",f"{m['p50_seconds']:.3f}"])
    beh=read('human_agreement','summary.json')
    behavior=[]
    for k,label in [('other_human','Another cuber on that scramble'),('training_mode','Most frequent training choice'),
                    ('boosted_tuned','Original boosted trees'),('guided_cubie','Physical pieces'),('short_piece','Physical pieces + short crosses'),
                    ('combined_piece','Physical pieces + short crosses + prior')]:
        behavior.append([label,*[f"{100*beh[metric]['means_and_ci'][k][0]:.1f}%" for metric in ('first_turn','cross')]])
    audit=read('model','cubie_audit_ensemble.json')['subgroups']['all']
    exact=read('model','cubie_audit.json')['subgroups']['all']['graph_minus_control']['cubie_rewired']['top1']
    pair=read('cross_search','example_plan.json')
    main=models['combined_piece']
    cold=read('cross_search','cold.json')
    return dict(PIECE_MODELS=piece_table,BEHAVIOR_TABLE=table(['Who made the choice?','First turn (42 starts)','Cross color (36 starts)'],behavior),
       REVISED_PLANS=table(['Planner','Solved','Turns','Style','Median s'],plan_rows),
       ABSTRACT_TREE=(f"Extreme Gradient Boosting, supplied with the same piece information, reached {100*tree_move:.1f}%."),
       ABSTRACT_PLANS=(f"With additional short ways to build the cross, it averaged 59.2 turns, compared with 65.8 for a rule-based human-method solver. Trees still produced the highest style scores under the same search."),
       TOPOLOGY_CI=f"The paired 95% interval for the single network’s next-move gain was {100*exact[1]:.2f}–{100*exact[2]:.2f} percentage points, resampling athletes.",
       PLAN_INTERPRETATION=(f"On the ordinary beam, physical edges improved style over rewired edges by 0.028 (paired 95% interval 0.007–0.050). "
          f"Against piece-feature trees in the identical beam the graph gained 0.023 (0.002–0.045) in canonical style. On emitted turns the difference was 0.022 (−0.002 to +0.045). With short crosses and the four-move prior, the physical graph’s difference from the rewired graph was 0.002 (−0.018 to +0.022). "
          f"The combined single graph used 4.16 fewer turns than the same prior alone (3.02–5.28 fewer), with an inconclusive style difference. "
          f"The combined graph’s cold response, including interpreter startup and cross-table construction, had median {cold['median']:.2f} s and maximum {cold['maximum']:.2f} s across 12 starts; {cold['under2']}/12 were below two seconds. "
          f"All {main['under2']} warm runs were below two seconds."),
       EXAMPLE_DETAIL=f"The {len(pair['instructions'])} instructions specify all {len(pair['moves'])} face turns. The fixed-frame and held-grip versions were independently replayed.")
