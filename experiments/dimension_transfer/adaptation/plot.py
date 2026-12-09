"""Render solve rate and inversion accuracy across component-transfer conditions."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def main():
    with (OUT / "summary.csv").open() as f:
        rows = {(r["regime"], int(r["target_states"])): r for r in csv.DictReader(f)}
    regimes = ["scratch", "head_only", "encoder_only", "finetune", "frozen_random", "frozen_source"]
    labels = ["Random", "Source head", "Source encoder", "Both source", "Random encoder, frozen", "Source encoder, frozen"]
    fig, axes = plt.subplots(1,2,figsize=(9.4,4.8),sharey=True)
    for ax, (metric, title) in zip(axes, [("top1","Inverse-move top-1"),("solve_rate","Complete solves")]):
        for offset, budget, color, marker in [(-.19,0,"#787878","o"),(0.,512,"#b85926","s"),(.19,2048,"#246f90","D")]:
            values=[float(rows[m,budget][metric]) for m in regimes]
            lo=[float(rows[m,budget][metric+"_min_seed"]) for m in regimes]
            hi=[float(rows[m,budget][metric+"_max_seed"]) for m in regimes]
            ax.errorbar(values,np.arange(len(regimes))+offset,xerr=np.maximum(0,[np.subtract(values,lo),np.subtract(hi,values)]),
                        fmt=marker,ms=4.5,color=color,lw=1.1,capsize=2,label=f"{budget:,} target states")
        ax.grid(axis="x",color="#dedede",lw=.7)
        ax.axhline(3.5,lw=.7,color="#bababa")
        ax.spines[["top","right"]].set_visible(False)
        ax.set(xlim=(-.025,1.01),xticks=[0,.25,.5,.75,1],yticks=range(6),yticklabels=labels,title=title,
               xlabel="Fraction of held-out starts")
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    fig.tight_layout(rect=[0,.08,1,1])
    fig.savefig(OUT / "transfer_components.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
