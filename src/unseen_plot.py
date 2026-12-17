"""Illustrate the locked interruption families and their observed false alarms."""
import csv
import os

from src.unseen_bank import BASE, GROUPS, NAMES, SHAPES, scene, variants

os.environ.setdefault("MPLCONFIGDIR",str(BASE/".cache/mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def main():
    with (BASE/"docs/results/unseen-summary.csv").open(newline="") as f:
        table = {r["method"]:r for r in csv.DictReader(f) if r["group"]=="pooled"}
    i = 24
    g = scene("nominal",i)
    images = variants(g,GROUPS["nominal"]+i)[0]
    navy = "#10263D"
    cm = LinearSegmentedColormap.from_list("scan",[navy,"#24657C","#7BD6CC","#FAF8E9"])
    fig = plt.figure(figsize=(12,5))
    fig.text(.03,.915,"False alarms on disconnected joints",color=navy,weight="bold",fontsize=17)
    fig.text(.03,.855,"Top row shows local compensation. Rates include both local and flank redistribution.",
             color="#475E74",fontsize=11)
    for j,(shape,label) in enumerate(zip(SHAPES,("Center control","Offset","Oblique","Wavy","Double"))):
        x = .03+j*.192
        ax = fig.add_axes([x,.405,.168,.39])
        cx,cy = map(round,g["origin_xy"])
        ax.imshow(images[NAMES.index(shape+"_local"),cy-8:cy+8,cx-8:cx+8],
                  cmap=cm,interpolation="nearest",vmin=0,vmax=1)
        ax.set_axis_off()
        fig.text(x+.084,.34,label,ha="center",fontsize=12,color=navy,weight="bold")
        for k,(name,color) in enumerate((("frozen","#566E87"),("combined","#00776F"))):
            rate = float(table[name][shape])
            y = .245-.078*k
            fig.add_artist(plt.Rectangle((x,y),rate*.125,.046,transform=fig.transFigure,color=color))
            fig.text(x+.166,y+.013,f"{rate:.1%}",ha="right",fontsize=10,color=color,weight="bold")
    fig.text(.03,.055,"Recalibrated V3",color="#566E87",weight="bold")
    fig.text(.224,.055,"Combined detector",color="#00776F",weight="bold")
    fig.text(.46,.055,"Locked thresholds   /   1,200 observations per shape",color=navy)
    fig.savefig(BASE/"docs/figures/unseen.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    main()
