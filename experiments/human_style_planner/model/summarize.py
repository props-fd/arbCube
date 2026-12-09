"""Export architecture tables and a fixed-case F2L explanation plot."""
import csv,json
from pathlib import Path
import numpy as np
from policy import FACES,RELATIONS
ROOT=Path(__file__).resolve().parent
models=['rgcn','gine','gatv2','mlp','transformer','rgcn_no_cubie','rgcn_no_aug','rgcn_no_pre',
        'rgcn_full_human_small_pre','rgcn_full_pre','history_graph','history_self','history_10pct','history_50pct','history_graph_long','history_self_long']
def table():
    fields=['model','presentation_count','unique_training_rows','parameters','group','n','top1','top3','stage_accuracy','remaining_mae','move_nll']
    with (ROOT/'model_comparison.tsv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t');w.writeheader()
        for model in models:
            r=json.loads((ROOT/(model+'.json')).read_text())
            data=r['test']
            info={'model':model,'presentation_count':r.get('human_presentations',sum(e.get('train_presentations',0) for e in r['epochs'])),
                'unique_training_rows':r.get('unique_training_rows_seen',r.get('distinct_training_states_sampled')),
                'parameters':r.get('n_parameters',r.get('params'))}
            groups={k:v for k,v in data['subgroups'].items()}
            groups['all']={k:v for k,v in data.items() if k!='subgroups'}
            for g,s in groups.items():w.writerow(info|{'group':g}|s)
def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    e=json.loads((ROOT/'history_explanations.json').read_text())
    case=e['cases'][0]
    palettes=['white','#d54142','#53aa67','#ecc847','#ed9952','#5986bd']
    offsets=[(3,6),(6,3),(3,3),(3,0),(0,3),(9,3)]
    with np.load(ROOT.parent/'data'/'human_states.npz') as f:state=f['state'][case['row']]
    fig,ax=plt.subplots(figsize=(8,5.4),layout='constrained')
    coords=[]
    for i in range(54):
        face,slot=divmod(i,9);r,c=divmod(slot,3);u,v=offsets[face];x,y=u+c,v+2-r;coords.append((x+.5,y+.5))
        gold=i in case['target_slots']
        ax.add_patch(Rectangle((x+.025,y+.025),.95,.95,edgecolor='#462352' if gold else '#404954',lw=3.5 if gold else .6,facecolor=palettes[int(state[i])]))
    shown=set()
    for a,b,wt in case['top_directed_edges']:
        edge=tuple(sorted((a,b)))
        if edge in shown:continue
        shown.add(edge);(x,y),(u,v)=coords[a],coords[b]
        ax.plot([x,u],[y,v],ls='--' if RELATIONS[1,a,b] else '-',color='#122533',lw=2,alpha=.75,marker='.',ms=3)
        if len(shown)==8:break
    ax.set_aspect('equal');ax.set_xlim(-.2,12.2);ax.set_ylim(-.2,9.5);ax.axis('off')
    ax.set_title('A held-out first-two-layers decision',fontsize=15,loc='left')
    ax.legend(handles=[Patch(facecolor='white',edgecolor='#462352',linewidth=3,label='Stickers of the next pair'),
        Line2D([],[],color='#122533',lw=2,label='High-mask face edge'),
        Line2D([],[],color='#122533',ls='--',lw=2,label='High-mask same-piece edge')],loc='upper right',fontsize=8,frameon=False)
    fig.savefig(ROOT/'f2l_explanation.png',dpi=160);plt.close(fig)
if __name__=='__main__':table();plot()
