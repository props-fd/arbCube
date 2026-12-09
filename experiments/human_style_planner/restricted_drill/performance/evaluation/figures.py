"""Plot absolute accuracy and paired improvements from the stored per-board predictions."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main(a):
    metrics=json.loads(a.metrics.read_text()); rank=metrics['accuracy']; paired=metrics['paired_pp']
    left=['macro_classical','macro_boost','macro_shared','macro_rewired','macro_graph']
    # CPU predictions use the named macro feature family for classical controls.
    left=[k if k in rank['test'] else k.replace('macro_','typed_') for k in left]
    labels=['Pattern-distance rule','Boosted trees','Shared perceptron','Rewired graph','Move-tree graph']
    fig,axes=plt.subplots(1,2,figsize=(9.0,3.45),layout='constrained',gridspec_kw={'width_ratios':[1,1]})
    def bars(ax,names,labels,xlim,panel,title):
        col=['#a2adb7','#a2adb7','#a2adb7','#c49071','#126f83']
        yy=np.arange(len(names));values=np.array([100*rank[panel][k] for k in names])
        ax.hlines(yy,xlim[0],values,color=col,linewidth=1.7)
        ax.scatter(values,yy,s=45,c=col,zorder=3)
        for x,y in zip(values,yy):ax.text(x+.17,y,f'{x:.1f}',va='center',fontsize=8)
        ax.set_yticks(yy,labels);ax.invert_yaxis();ax.set_xlim(xlim);ax.set_xlabel('Shortest first moves (%)');ax.set_title(title,loc='left',fontsize=11,fontweight='bold')
        ax.grid(axis='x',alpha=.14);ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0,labelsize=8.5)
    bars(axes[0],left,labels,(60,83),'test','A   Four-turn lookahead, depths 7–11')
    candidates=['wide_rule','wide_boost','wide_shared','wide_rewired','wide_graph'];values=[100*rank['confirmation'][k] for k in candidates]
    bars(axes[1],candidates,labels,(int(min(values))-1,int(max(values))+3),'confirmation','B   Six-piece tables, depths 12–14')
    fig.savefig(a.out,dpi=220,bbox_inches='tight');plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--metrics',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
