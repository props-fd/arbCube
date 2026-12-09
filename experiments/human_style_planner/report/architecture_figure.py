"""Draw validation-selected model comparisons and the effect of partial distance tables."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def main():
    bank=ROOT/'pattern_witness/results'
    coverage=json.loads((bank/'coverage.json').read_text())
    result=json.loads((bank/'summary.json').read_text())
    matched=json.loads((ROOT/'pattern_witness/full_data_classical/results/comparison.json').read_text())
    result['paired']['full_data_classical']=matched['panels']['extra']['all']['graph_minus']['selected']
    controls=[('flat','Flat perceptron'),('full_data_classical','Classical, same training set'),
              ('move_mlp','Move-shared perceptron'),('factorized','Continuation-shared perceptron')]
    fig,(a,b)=plt.subplots(1,2,figsize=(9.1,3.1),gridspec_kw={'width_ratios':[1.1,1]})
    keys=['1','3','6']
    for method,title,color,marker in [('linear_classic','Calibrated classical','#a65127','s'),('move_mlp','Move-shared perceptron','#647487','^'),('graph','Physical graph','#006864','o')]:
        y=[100*coverage[k]['accuracy'][method] for k in keys]
        a.plot([1,3,6],y,marker=marker,color=color,lw=1.5,ms=5,label=title,alpha=.95)
    a.set_xticks([1,3,6])
    a.set_xlabel('Five-piece tables available')
    a.set_ylabel('Optimal first turns (%)')
    a.set_ylim(46,102)
    a.legend(loc='lower right',fontsize=7.4,frameon=False,labelspacing=.4)
    a.set_title('Coverage at 288 training updates',fontsize=10,weight='bold',loc='left')
    for i,(k,label) in enumerate(controls[::-1]):
        stat=result['paired'][k]
        m=100*stat['delta'];low,high=np.array(stat['ci'])*100
        b.errorbar(m,i,xerr=[[m-low],[high-m]],fmt='o',capsize=3,ms=4.7,color='#006864')
    b.set_yticks(np.arange(len(controls)),[label for _,label in controls[::-1]])
    b.axvline(0,ls=':',color='#516572',lw=1)
    b.set_xlim(-.1,2.8);b.set_ylim(-.5,3.5);b.set_xlabel('Graph advantage (percentage points)')
    b.set_title('Six tables, full training budget',fontsize=10,weight='bold',loc='left')
    for ax in (a,b):
        ax.tick_params(axis='both',labelsize=8,length=0,pad=4)
        ax.grid(axis='y' if ax is a else 'x',alpha=.24)
        ax.spines[['top','right']].set_visible(False)
    fig.subplots_adjust(left=.075,bottom=.22,right=.99,top=.85,wspace=.78)
    fig.savefig(HERE/'figures/architecture_search.png',dpi=220,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':
    main()
