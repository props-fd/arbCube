"""Build the tables, readable article, blog HTML and academic PDF from the measured outputs."""
import json
from pathlib import Path
from revision import revisions
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def read(base,name):
    return json.loads((base/name).read_text())

def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+ ' | '.join(['---']+['---:']*(len(head)-1))+' |',
                     *['| '+' | '.join(row)+' |' for row in rows]])

def main():
    ms=ROOT/'model'; audit=ROOT/'assessment'/'results'
    model_rows=[]
    for k,n in [('rgcn','Relational graph convolution'),('gine','Edge-feature graph isomorphism'),('gatv2','Graph attention v2'),
                ('mlp','Flat multilayer perceptron'),('transformer','Sticker Transformer'),
                ('history_self','Move history, self-messages'),('history_graph','Move history, physical graph')]:
        t=read(ms,k+'.json')['test']
        model_rows.append([n,f"{100*t['top1']:.1f}",f"{100*t['top3']:.1f}",f"{100*t['stage_accuracy']:.1f}",f"{t['remaining_mae']:.2f}"])
    mt=table(['Predictor','Top 1 (%)','Top 3 (%)','Stage (%)','Error (actions)'],model_rows)
    s=read(audit,'system_metrics.json')['wca']
    cc=read(audit,'cold_cli.json')
    intervals=read(audit,'paired_intervals.json')
    rs=[]
    for k,n in [('guided_history','Graph-guided stage search'),('boosted_tuned','Tuned boosted-tree stage search'),('flat_history','Edge-free stage search'),('markov','Three-move frequency beam'),
                ('length','Length-only stage beam'),('rerank_cfop_history','Whole CFOP plans, reranked'),('rule','Rule-based CFOP'),
                ('kociemba','Kociemba two-phase'),('DeepCubeA primary','DeepCubeA, bounded')]:
        x=s[k]
        rs.append([n,f"{x['solved']}/{x['attempts']}",f"{x['htm']:.1f}",f"{x['judge']:.3f}",f"{x['p50_seconds']:.3f}"])
    st=table(['Solver','Solved','HTM','Style ↑','Median s'],rs)
    g=s['guided_history'];short=s['rerank_short_history']
    plan=read(ROOT/'cross_search','example_plan.json')
    example=table(['Step','Instruction','Exact moves after the indicated hold'],
                  [[str(i),st['name'],'`'+st['notation']+'`'] for i,st in enumerate(plan['instructions'],1)])
    txt=(HERE/'article.template.md').read_text()
    high=[]
    for model_name, label in [('history_graph_long','Longer-trained physical graph'),('history_self_long','Longer-trained self-messages')]:
        r=read(ms,model_name+'.json')['test']
        high.append([label, f"{100*r['top1']:.2f}",f"{100*r['top3']:.2f}",f"{100*r['stage_accuracy']:.2f}",f"{r['remaining_mae']:.2f}"])
    tree=read(ms,'boosted_baseline_long.json')
    prog=read(ms,'boosted_progress.json')
    high.append(['Gradient-boosted decision trees',f"{100*tree['top1']:.2f}",f"{100*tree['top3']:.2f}",f"{100*prog['stage']['test_metric']:.2f}",f"{prog['remaining']['test_metric']:.2f}"])
    ext=table(['Predictor','Top 1 (%)','Top 3 (%)','Stage (%)','Error (actions)'],high)
    repl={'EXTENDED_MODELS':ext,'MODEL_TABLE':mt,'SYSTEM_TABLE':st,'EXAMPLE':example,
          'SHORT':f"{short['htm']:.1f} turns on average, with a style score of {short['judge']:.3f}",
          'WARM':f"a median {g['p50_seconds']:.3f} seconds, a 95th percentile of {g['p95_seconds']:.3f} seconds and a maximum of {g['max_seconds']:.3f} seconds",
          'COLD':f"a median {cc['median']:.2f} seconds and a maximum of {cc['maximum']:.2f} seconds",
          'ROTATIONS':f"{g['rotations']:.2f}"}
    repl.update(revisions(table))
    for k,v in repl.items():txt=txt.replace('@@'+k+'@@',v)
    if '@@' in txt:raise ValueError('Unresolved report placeholders')
    txt=txt.replace('Search and history account for much of the advantage over the classical rule.',
                    'The three-move frequency model in the identical beam comes closer. The graph improves style by 0.034 units (0.006–0.061), while the frequency model averages 0.38 fewer turns and 0.89 fewer back/down turns in its best fixed grip.')
    txt=txt.replace('−','-')
    txt=txt.replace('All entries use the same **108,566 test decisions**','All primary entries use the same **108,566 test decisions**')
    extra_path=ms/'boosted_baseline.json'
    if extra_path.exists():
        boosted=read(ms,extra_path.name)
        txt=txt.replace('A flat model is competitive on individual turns.',
                f"A classical three-move history model reaches 42.86% next-turn accuracy. Gradient-boosted trees using the same history plus engineered cube features reach {boosted['top1']*100:.2f}%, above the primary graph model on this single task. A flat model is competitive on individual turns.")
    ext_path=ms/'extended_notes.md'
    if ext_path.exists():txt=txt.replace('**Structural ablations.**',ext_path.read_text().strip()+'\n\n**Structural ablations.**')
    (HERE/'report.md').write_text(txt)
    args=['pandoc','report.md','--resource-path=.', '--standalone']
    subprocess.run(args+['-t','html5','--mathml','--embed-resources','--metadata','pagetitle=Learning to plan a human-style Rubik’s Cube solve','-o','report.html'],cwd=HERE,check=True)
    subprocess.run(args+['--pdf-engine=pdflatex','-o','report.pdf'],cwd=HERE,check=True)
    subprocess.run(['pandoc','summary.md','--resource-path=.','--standalone',
                    '--pdf-engine=pdflatex','-o','summary.pdf'],cwd=HERE,check=True)

if __name__=='__main__':main()
