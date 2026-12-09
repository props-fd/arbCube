"""Plot how varying legal commands changes the value of learned tree messages."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    data = json.loads((HERE.parent/"restricted_drill/results/metrics.json").read_text())["accuracy"]
    fig,(a,b) = plt.subplots(1,2,figsize=(8.6,2.85))
    x = np.arange(4)
    for kind,label,color,mark in [
        ("graph","Legal move-tree graph","#006a66","o"),
        ("shared","Shared perceptron","#596e90","s"),
        ("boost","Boosted trees","#9a6234","^"),
        ("classical","Classical two-turn rule","#707475","d")]:
        y=[100*data[f"grammar{i}"]["correct"][kind]/data[f"grammar{i}"]["n"] for i in x]
        a.plot(x,y,color=color,marker=mark,ms=4,lw=1.2,label=label)
    a.set_xticks(x,["Neither","U2 only","R2 only","Both"])
    a.set_xlabel("Half turns allowed in one command")
    a.set_ylabel("Shortest first command (%)")
    a.set_title("Accuracy under each rule",loc="left",fontsize=9.5,weight="bold")
    a.legend(fontsize=6.5,ncol=2,loc="best",frameon=False)
    all_data=data["all"]["graph_minus"]
    controls=[("shared","Shared perceptron"),("flat","Flat perceptron"),("boost","Boosted trees"),
              ("linear","Linear ranker"),("rewired","Rewired graph"),("classical","Two-turn rule")]
    for i,(name,_) in enumerate(controls):
        m,lo,hi=np.asarray(all_data[name])*100
        b.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt="o",color="#006a66",ms=4,capsize=2)
    b.set_yticks(range(len(controls)),[v for _,v in controls])
    b.set_xlabel("Graph gain (percentage points)")
    b.set_title("Paired gain across all four rules",loc="left",fontsize=9.5,weight="bold")
    b.axvline(0,color="#6d767c",ls=":",lw=1)
    for ax in (a,b):
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=7,length=0,pad=5)
        ax.grid(axis="y" if ax is a else "x",alpha=.15)
    fig.subplots_adjust(wspace=.56,left=.08,bottom=.23,top=.88,right=.98)
    fig.savefig(HERE/"figures/route_effect.png",dpi=220,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
