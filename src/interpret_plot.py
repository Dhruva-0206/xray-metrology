"""Plot automatic errors under the same review budget."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.interpret_bank import OUT


def main():
    with (OUT/"controls.csv").open() as f:
        lookup = {(r["arm"],r["method"]):r for r in csv.DictReader(f)}
    fig,axes = plt.subplots(1,3,figsize=(11,4.7),sharey=True)
    fig.subplots_adjust(left=.21,right=.98,bottom=.21,top=.75,wspace=.13)
    methods = ["mixture","single_cnn","tree_basic","tree_uncertain","learned_review"]
    labels = ["Logistic mixture","Boosted, one CNN*","Boosted, five CNNs","With uncertainty","Learned review"]
    y = np.arange(5)
    for ax,arm,title in zip(axes,["nominal","outer_plus","blur_swap"],
                            ["Matched model","Exterior +10%","Blur mismatch"]):
        for offset,key,color in [(-.18,"misses","#ad492d"),(.18,"alarms","#136673")]:
            vals = [int(lookup[arm,m][key]) for m in methods]
            bars = ax.barh(y+offset,vals,.30,color=color,label=key)
            ax.bar_label(bars,padding=3,fontsize=9)
        ax.set_title(title,fontsize=11,weight="bold")
        ax.set_yticks(y,labels)
        ax.set_xlim(0,105)
        ax.set_ylim(4.55,-.55)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    fig.suptitle("Automatic errors per 640 simulated inspections",fontsize=15,weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.92),ncol=2,frameon=False)
    fig.text(.05,.06,"64 reviews per batch. Same 160 development scenes in each condition. * Additional post hoc control.")
    fig.savefig(OUT/"review.png",dpi=120)
    plt.close(fig)


if __name__=="__main__":
    main()
