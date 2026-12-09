"""Plot one verified complete confirmation solve using previously recorded move strings."""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
import sys

def main(a):
    sys.path.insert(0,str(a.solver));from cube import GOAL,apply
    sample=json.loads(a.record.read_text())
    # This 12-command confirmation example has an archived optimal-reference match.
    names=['U','U2',"U'",'R','R2',"R'"]
    word=lambda s:[names.index(x) for x in s.split()]
    start=apply(GOAL,word(sample['scramble']));path=word(sample['solution'])
    assert np.array_equal(apply(start,path),GOAL)
    fig,axes=plt.subplots(1,3,figsize=(8,2.1),layout='constrained')
    shades=['#e6e6df','#b63935','#138257','#dcbd38','#c86a2a','#416ca5']
    for ax,n,label in zip(axes,[0,len(path)//2,len(path)],['Scramble','Halfway','Solved']):
        state=apply(start,path[:n]);ids=np.asarray(state,dtype=int)
        def draw(face,origin,v,w):
            for row in range(3):
                for col in range(3):
                    pt=np.array(origin)+v*col+w*row
                    shade=shades[ids[face*9+row*3+col]]
                    ax.add_patch(Polygon([pt,pt+v,pt+v+w,pt+w],closed=True,facecolor=shade,edgecolor='#334047',linewidth=.7))
        draw(0,(2.46,3.5),np.array([1.,-.35]),np.array([-.82,-.50]))
        draw(2,(0,2),np.array([1.,-.35]),np.array([0.,-.95]))
        draw(1,(3,.95),np.array([.82,.50]),np.array([0.,-.95]))
        ax.set_xlim(-.15,5.65);ax.set_ylim(-2.1,3.75);ax.set_aspect('equal');ax.axis('off');ax.set_title(f'{label}  ·  {n} moves',fontsize=10)
    fig.savefig(a.out,dpi=200,bbox_inches='tight')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['record','out','solver']:p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
