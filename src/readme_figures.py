"""Regenerate the README artwork from aggregate tables and one synthetic example."""
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"docs"/"results"
FIG = ROOT/"docs"/"figures"
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache"/"mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

NAVY,TEAL,RUST,SLATE = "#10263D","#00776F","#B94522","#475E74"
MINT = "#6DE3CA"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":NAVY,
                     "axes.labelcolor":SLATE,"xtick.color":SLATE,"ytick.color":SLATE,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.edgecolor":"#BBCBD7",
                     "xtick.major.size":0,"ytick.major.size":0})


def rows(file):
    with (DATA/file).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(fig,name):
    fig.savefig(FIG/name,dpi=144,facecolor=fig.get_facecolor())
    plt.close(fig)


def examples():
    from src.material_bank import geometry, controls, simulate, SCALE
    g = geometry("nominal",33,80033)
    objects = controls(g)[0]
    scans,counts,*_ = simulate(("nominal",33))
    sino = -np.log(np.maximum(counts[1],1)/2000)/SCALE
    cm = LinearSegmentedColormap.from_list("scan",[NAVY,"#24657C","#7BD6CC","#FAF8E9"])
    fig = plt.figure(figsize=(12,3.25),facecolor=NAVY)
    for i,(title,subtitle,im) in enumerate([
        ("Joint pair","3 px bridge",objects[1,20:108,20:108]),
        ("X-ray projections","15 angles  /  128 bins",sino[20:108].T),
        ("Reconstruction","Filtered backprojection",scans[1,20:108,20:108]),
        ("Local inspection","Reconstruction detail",scans[1,49:79,49:79])]):
        x = .028+i*.245
        ax = fig.add_axes([x,.20,.208,.61])
        ax.imshow(im,cmap=cm,aspect="auto" if i==1 else "equal",interpolation="nearest",
                  **({} if i==1 else {"vmin":-.1,"vmax":1.1}))
        ax.set_axis_off()
        fig.text(x+.104,.907,f"0{i+1}   {title}",ha="center",va="center",color=MINT,
                 fontsize=11,weight="bold")
        fig.text(x+.104,.09,subtitle,ha="center",color="white",fontsize=10.5)
        if i!=3:
            fig.text(x+.227,.5,"→",ha="center",color=MINT,fontsize=20)
    save(fig,"inspection.png")

    rates = {r["variant"]:r for r in rows("material-rates.csv") if r["group"]=="pooled"}
    fig = plt.figure(figsize=(12,4.25))
    fig.text(.032,.916,"How often did the detector call a bridge?",fontsize=17,weight="bold")
    fig.text(.033,.843,"960 cases per shape   /   representative synthetic inputs above pooled call rates",
             color=SLATE)
    for i,(key,label) in enumerate(zip(("open","bridge","cut","flank","shaved"),
                                      ("Open","Intact bridge","Central cut","Flank deposit","Shaved bridge"))):
        x = .03+i*.193
        ax = fig.add_axes([x,.41,.168,.35])
        ax.imshow(objects[i,48:80,42:86],cmap=cm,aspect="auto",interpolation="nearest")
        ax.set_axis_off()
        pos = i in (1,4)
        color = TEAL if pos else RUST
        center = x+.084
        fig.text(center,.343,label,ha="center",weight="bold",fontsize=12)
        fig.text(center,.277,"CONNECTED" if pos else "DISCONNECTED",ha="center",color=color,fontsize=9)
        r = rates[key]
        mean,lo,hi = [100*float(r[k]) for k in ("mean","lo","hi")]
        fig.text(center,.144,f"{mean:.1f}%",ha="center",color=color,fontsize=20,weight="bold")
        fig.text(center,.068,f"95% CI  {lo:.1f}–{hi:.1f}%",ha="center",color=SLATE,fontsize=9.5)
    save(fig,"controls.png")


def results():
    fig,axes = plt.subplots(1,2,figsize=(12,4.65))
    fig.subplots_adjust(left=.068,right=.97,top=.79,bottom=.21,wspace=.42)
    a,b = axes
    table = rows("v3-intervals.csv")
    for group,color,marker in (("nominal",TEAL,"o"),("shift",RUST,"s")):
        items = [r for r in table if r["group"]==group and r["policy"]=="initial_15"
                 and r["metric"].endswith("px")]
        widths = [float(r["metric"].split("_")[1][:-2]) for r in items]
        y,lo,hi = [np.array([float(r[k]) for r in items]) for k in ("mean","lo","hi")]
        a.fill_between(widths,lo,hi,color=color,alpha=.11)
        a.plot(widths,y,marker=marker,lw=2.4,color=color,label=group.title())
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.set(xlabel="Simulated bridge width (px)",xticks=widths,ylim=(0,1.05))
    a.legend(loc="lower right",frameon=False)
    a.grid(axis="y",alpha=.23)
    a.set_title("Sensitivity at 15 views",loc="left",weight="bold",fontsize=14,pad=18)
    b.set_title("Cost per case relative to adaptive 95%",loc="left",weight="bold",fontsize=13,pad=18)
    b.axvline(0,color="#8497A6",ls="--")
    for i,(domain,color) in enumerate(zip(("pooled","shift","nominal"),(NAVY,RUST,TEAL))):
        row = next(r for r in rows("v3-paired.csv") if r["control"]=="adaptive_stop95"
                   and r["group"]==domain and r["metric"]=="cost")
        m,l,h = [float(row[k]) for k in ("mean","lo","hi")]
        b.hlines(i,l,h,color=color,lw=3)
        b.scatter(m,i,s=70,color=color)
        b.text(m,i+.18,f"{m:+.3f}",color=color,ha="center",weight="bold")
    b.set(yticks=[0,1,2],yticklabels=["Pooled","Shift","Nominal"],ylim=(-.45,2.55),
          xlabel="←  Favors 15 views             Favors adaptive  →")
    fig.text(.068,.038,"Intervals show 95% scene-bootstrap uncertainty. Cost is measured in false-alarm units.",
             color=SLATE,fontsize=10)
    save(fig,"holdout.png")


if __name__=="__main__":
    FIG.mkdir(exist_ok=True,parents=True)
    examples()
    results()
