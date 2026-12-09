"""Draw the directly observed imitation and complete-plan opening comparisons."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    policy = json.loads((ROOT/"temporal_policy/results/metrics.json").read_text())["held_out"]
    opening = json.loads((ROOT/"opening_experiment/summary.json").read_text())
    labels = ["Cross", "First two layers", "Last layer"]
    fig,axes = plt.subplots(1,2,figsize=(9.3,3.05),gridspec_kw={"width_ratios":[1,1.2]})
    y = np.arange(3)
    for arm,color,marker,label,shift in (("tree_context","#bd6029","s","Piece-feature trees",.085),
                                         ("physical","#20597b","o","Piece graph",-.085)):
        vals = [100*policy[k]["metrics"][arm]["top1"] for k in ("cross","pairs","last_layer")]
        axes[0].scatter(vals,y+shift,c=color,marker=marker,s=36,label=label,zorder=3)
    axes[0].set_yticks(y,labels)
    axes[0].set_ylim(2.85,-.5)
    axes[0].set_xlim(42,88)
    axes[0].legend(loc="lower left",frameon=False,fontsize=8,ncol=1)
    axes[0].set_title("Next recorded action",loc="left",fontsize=11,fontweight="bold")
    axes[0].set_xlabel("Correct predictions (%)")
    baseline = opening["complete_plan_first_turn"]
    items = [("Prior planner",opening["prior_planner_first_turn"],"#6e767b"),
             ("Cross distances",baseline["exact_distance"],"#bd6029"),
             ("Graph + cross distances",baseline["physical_graph"],"#20597b"),
             ("Another person",opening["recorded_human_pair_agreement"],"#6e767b")]
    for i,(_,stats,color) in enumerate(items):
        mean,lo,hi = 100*np.asarray(stats)
        axes[1].errorbar(mean,i,xerr=[[mean-lo],[hi-mean]],fmt="o",color=color,capsize=3,lw=1.5)
    axes[1].set_yticks(range(4),[v[0] for v in items],fontsize=8.7)
    axes[1].set_ylim(3.5,-.5)
    axes[1].set_xlim(0,60)
    axes[1].set_title("First face turn in a complete plan",loc="left",fontsize=11,fontweight="bold")
    axes[1].set_xlabel("Agreement with recorded openings (%)")
    for ax in axes:
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="x",alpha=.18)
        ax.tick_params(axis="y",length=0)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(ROOT/"report/figures/temporal_openings.png",dpi=200,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()

