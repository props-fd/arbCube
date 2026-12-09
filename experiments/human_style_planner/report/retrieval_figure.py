"""Compare trained state representations and complete human-opening coverage."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    subsets=json.loads((ROOT/"graph_memory/results/metrics.json").read_text())["subsets"]
    panel=json.loads((ROOT/"joint_opening/results/summary.json").read_text())["additional"]["models"]
    first=[subsets["novel_direct"]["metrics"][a]["top1"]*100 for a in
           ("classical_alone","graph_alone","previous_best","graph")]
    labels=["Raw piece features, retrieval only","Learned graph, retrieval only",
            "Previous best model","Graph with retrieval"]
    models=["distance","trees","rewired","graph"]
    palette=["#767e83","#42697b","#a2a9ad","#17735c"]
    y=np.arange(4)
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.05),gridspec_kw={"width_ratios":[1.15,1]})
    ax=axes[0]
    ax.scatter(first,y,c=palette,s=42,zorder=3)
    for v,i in zip(first,y):
        ax.text(v+.45,i,f"{v:.1f}",va="center",fontsize=8)
    ax.set_yticks(y,labels,fontsize=8.5)
    ax.set_xlim(58,80);ax.set_ylim(3.5,-.5)
    ax.set_xlabel("Next face turn correct (%)",fontsize=9)
    ax.set_title("66,671 direct turns on unfamiliar boards",loc="left",fontsize=10,weight="bold")
    ax=axes[1]
    for i,(model,col) in enumerate(zip(models,palette)):
        values=100*np.array([panel[model][m][0] for m in ("joint_top1","joint_top3")])
        ax.plot(values,[i,i],color=col,lw=2,alpha=.8)
        ax.scatter(values[0],i,s=30,facecolors="white",edgecolors=col,zorder=3)
        ax.scatter(values[1],i,s=33,c=col,zorder=3)
        ax.text(values[1]+.7,i,f"{values[1]:.1f}",va="center",fontsize=8)
    ax.set_yticks(y,["Exact cross distances","Boosted trees","Rewired graph","Physical graph"],fontsize=8.5)
    ax.set_xlim(18,62);ax.set_ylim(3.7,-.5)
    ax.set_xlabel("Opening matched (%)",fontsize=9)
    ax.set_title("240 scrambles with a recorded human solve",loc="left",fontsize=10,weight="bold")
    fig.subplots_adjust(left=.24,right=.975,bottom=.19,top=.83,wspace=.8)
    for ax in axes:
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="x",alpha=.18)
        ax.tick_params(axis="y",length=0)
    fig.savefig(ROOT/"report/figures/retrieval_joint.png",dpi=210,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()

