"""Render the figures from the shipped raw metrics and cube geometry."""
from pathlib import Path
import sys,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'model'))
from policy import SLOTS, RELATIONS
M=ROOT/'model'
OUT=ROOT/'report'/'figures';OUT.mkdir(exist_ok=True)
TEAL='#006c70';ORANGE='#b45316';GRAY='#536575';LIGHT='#d9e6e5';BLUE='#30558d'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#253a45','text.color':'#132c37','axes.titleweight':'bold','pdf.fonttype':42})
def read(p):return json.loads(p.read_text())
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.08)
    fig.savefig(OUT/(name+'.png'),dpi=158,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
def graph_figure():
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8.8,2.65),gridspec_kw={'width_ratios':[1.3,1]})
    origin=[(3,6),(6,3),(3,3),(3,0),(0,3),(9,3)]
    colors=['#e6e9eb','#d47b64','#74a895','#e9cf84','#dfa67b','#87a8c9']
    xy=[]
    for i in range(54):
        f,r=divmod(i,9);row,col=divmod(r,3);x,y=origin[f];xy.append((x+.76*col,y+.76*(2-row)))
    xy=np.array(xy);face=RELATIONS[0]
    for i,j in zip(*np.where(np.triu(face))):ax.plot(*xy[[i,j]].T,c='#9baab0',lw=1,zorder=1)
    ax.scatter(xy[:,0],xy[:,1],s=55,c=np.repeat(colors,9),edgecolors='#486270',linewidths=.4,zorder=2)
    ids=[i for i,(pos,n) in enumerate(SLOTS) if pos==(1,1,1)]
    for i,j in zip(ids,ids[1:]+ids[:1]):ax.plot(*xy[[i,j]].T,c=TEAL,lw=2.1,zorder=3)
    ax.scatter(xy[ids,0],xy[ids,1],s=73,facecolors='none',edgecolors=TEAL,linewidths=1.4,zorder=4)
    ax.set_title('One corner, three linked stickers',loc='left');ax.set_aspect('equal');ax.axis('off')
    bx.set_title('What the graph contributes',loc='left');bx.axis('off')
    stages=[('1','Neighbors on a face','Adjacent colors and local blocks'),
            ('2','Stickers on one piece','Which colors form a corner or edge'),
            ('3','Search over legal stages','Try turns that preserve a cross or pair')]
    for i,(n,label,desc) in enumerate(stages):
        y=.85-i*.32
        bx.text(.04,y,n,va='center',ha='center',weight='bold',color='white',transform=bx.transAxes,bbox=dict(boxstyle='circle,pad=.32',fc=TEAL,ec='none'))
        bx.text(.14,y,label,transform=bx.transAxes,weight='bold',va='center')
        bx.text(.14,y-.13,desc,transform=bx.transAxes,color=GRAY,fontsize=8,va='center')
    save(fig,'cube_graph')
def stage_figure():
    a=read(M/'history_graph.json')['test']['subgroups'];b=read(M/'history_self.json')['test']['subgroups']
    names=['Cross','all F2L','last layer'];lab=['Cross','First two layers','Last layer']
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8.7,2.4),layout='constrained')
    for k,title,axis in [('stage_accuracy','Correct stage (%)',ax),('remaining_mae','Remaining-move error (turns)',bx)]:
        y=np.arange(3);f=100 if k=='stage_accuracy' else 1
        for j,(d,color,label) in enumerate([(b,GRAY,'Edges removed'),(a,TEAL,'Cube graph')]):
            axis.barh(y+(j-.5)*.34,[d[n][k]*f for n in names],.30,color=color,label=label)
        axis.set_yticks(y,lab);axis.invert_yaxis();axis.set_xlabel(title);axis.grid(axis='x',alpha=.15);axis.set_axisbelow(True)
    ax.legend(fontsize=8,loc='lower left',bbox_to_anchor=(-.03,1),ncol=2,frameon=False);save(fig,'stages')
def learning():
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8.7,2.35),layout='constrained')
    d=[read(M/n) for n in ['history_10pct.json','history_50pct.json','history_graph.json']]
    x=[r['distinct_training_solves'] for r in d];y=[r['test']['top1']*100 for r in d]
    ax.plot(x,y,'o-',color=TEAL,lw=2,ms=7)
    for v,w in zip(x,y):ax.annotate(f'{w:.1f}%',(v,w),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
    ax.set(xlabel='Distinct human training solves',ylabel='Top-one accuracy (%)',ylim=(47.2,49.8),title='More different human solves');ax.grid(alpha=.2)
    mods=['rgcn_full_human_small_pre','rgcn_full_pre'];vals=[read(M/(n+'.json'))['test']['top1']*100 for n in mods]
    bx.barh([1,0],vals,color=[GRAY,TEAL],height=.5)
    bx.set(yticks=[1,0],yticklabels=['32,768 turns','435,001 turns'],xlabel='Top-one accuracy (%)',xlim=(0,30),title='More synthetic pretraining')
    for y,v in zip([1,0],vals):bx.text(v+.25,y,f'{v:.1f}%',va='center',fontsize=8)
    save(fig,'data_scale')
def planner_comparison():
    intervals = read(ROOT / 'assessment' / 'results' / 'paired_intervals.json')
    controls = [('rule', 'Rule-based CFOP'), ('rerank_cfop_history', 'Whole-plan reranking'),
                ('markov', 'Move-history frequency'), ('flat_history', 'Same network, edges removed'),
                ('boosted_tuned', 'Tuned boosted trees')]
    fig, ax = plt.subplots(figsize=(7.9, 2.25), layout='constrained')
    for row, (key, label) in enumerate(controls):
        mean, low, high = intervals['wca|guided_history|' + key]['judge']
        color = TEAL if low > 0 else GRAY
        ax.errorbar(mean, row, xerr=[[mean-low], [high-mean]], fmt='o', color=color,
                    markersize=5, capsize=3, linewidth=1.8)
    ax.set_yticks(range(len(controls)), [name for _, name in controls])
    ax.invert_yaxis()
    ax.axvline(0, color='#425561', linewidth=1, linestyle='--')
    ax.set_xlabel('Graph planner minus comparison, log probability per turn')
    ax.set_xlim(-.07, .27)
    ax.grid(axis='x', alpha=.15)
    save(fig, 'planner_comparison')

def revised_figures():
    coverage=read(ROOT/'human_agreement'/'cross_candidates.json')['summary']
    expanded=read(ROOT/'human_agreement'/'expanded_candidates.json')['summary']
    behavior=read(ROOT/'human_agreement'/'summary.json')
    cats = ['Offered first turn','Offered turn and cross','Selected first turn']
    old=[coverage['opening_available']['mean'],coverage['opening_and_cross_available']['mean'],behavior['first_turn']['means_and_ci']['guided_cubie'][0]]
    new=[expanded['opening_available']['mean'],expanded['opening_and_cross_available']['mean'],behavior['first_turn']['means_and_ci']['short_piece'][0]]
    fig,ax=plt.subplots(figsize=(7.1,2.0),layout='constrained')
    y=np.arange(len(cats))
    for i,(vals,c,name) in enumerate([(old,GRAY,'Original openings'),(new,TEAL,'Short crosses added')]):
        bars=ax.barh(y+(i-.5)*.33,100*np.array(vals),.29,color=c,label=name)
        ax.bar_label(bars,fmt='%.0f%%',fontsize=8,padding=3)
    ax.set_yticks(y,cats);ax.invert_yaxis();ax.set(xlim=(0,107),xlabel='Agreement with a recorded choice (%)')
    ax.legend(loc='lower left',bbox_to_anchor=(0,1),ncol=2,frameon=False,fontsize=8)
    ax.grid(axis='x',alpha=.13);ax.set_axisbelow(True);save(fig,'opening_choices')
    scopes=read(M/'cubie_audit_ensemble.json')['subgroups']
    key=next(k for k in scopes if 'orbit' in k or ('rot' in k and 'novel' in k))
    stage=[scopes[k] for k in ('all',key)]
    fig,ax=plt.subplots(figsize=(7.1,2.25),layout='constrained')
    models=[('history_graph_long','Sticker graph'),('cubie_graph','Single piece graph'),('cubie_graph_ensemble','Two piece graphs')]
    for i,(k,name) in enumerate(models):
        vals=[]
        for d in stage:
            keys=d['metrics']
            if k not in keys:
                raise ValueError(f'Missing {k} in model audit')
            vals.append(100*keys[k]['top1'])
        bars=ax.barh(np.arange(2)+(i-1)*.23,vals,.21,color=[GRAY,'#54a29b',TEAL][i],label=name)
        ax.bar_label(bars,fmt='%.1f',fontsize=7,padding=2)
    ax.set_yticks([0,1],['All 108,566 decisions','Rotation-novel boards']);ax.invert_yaxis()
    ax.set_xlabel('Correct next move (%)');ax.set_xlim(0,84)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1),ncol=3,fontsize=8,frameon=False)
    ax.grid(axis='x',alpha=.13);ax.set_axisbelow(True);save(fig,'representation')

if __name__=='__main__':
    graph_figure()
    stage_figure()
    learning()
    planner_comparison()
    revised_figures()
