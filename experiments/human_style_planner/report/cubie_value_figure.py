"""Compare the physical piece graph to baselines given the same compact observations."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent


def main():
    data=json.loads((HERE.parent/"cubie_relations/results/values.json").read_text())["panels"]
    methods=[("small_rule","Classical pattern rule"),("v_mlp","Flat value network"),
             ("trees","Boosted value trees"),("v_factor","Pooled group embeddings"),
             ("v_rewired","Rewired interactions"),("v_graph","Physical piece graph")]
    fig,axes=plt.subplots(1,2,figsize=(8,2.85),sharey=True)
    for axis,key,name in zip(axes,["extra","fresh"],["6,492 competition scrambles","12,000 new uniform positions"]):
        scores=data[key]["accuracy"]
        for i,(m,label) in enumerate(methods):
            v=scores[m]*100
            color="#006763" if m=="v_graph" else "#758292"
            axis.hlines(i,49,v,color=color,linewidth=2,alpha=.75)
            axis.plot(v,i,"o",color=color,ms=4.5)
            axis.text(v+.3,i,f"{v:.2f}%",va="center",fontsize=7)
        axis.set_title(name,fontsize=9,weight="bold",loc="left")
        axis.set_xlim(49,63.5);axis.set_ylim(-.6,len(methods)-.4)
        axis.set_yticks(range(len(methods)),[n for _,n in methods],fontsize=7)
        axis.set_xlabel("Shortest opening move (%)",fontsize=8)
        axis.tick_params(length=0,labelsize=7)
        axis.spines[["top","right","left"]].set_visible(False)
        axis.grid(axis="x",alpha=.2)
    fig.subplots_adjust(left=.19,right=.98,bottom=.21,top=.88,wspace=.1)
    fig.savefig(HERE/"figures/cubie_value.png",dpi=220,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
