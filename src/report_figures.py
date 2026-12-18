"""Draw the three report figures from the committed aggregate tables."""
import csv
import os
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"docs"/"results"
FIG = ROOT/"docs"/"figures"
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache"/"mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY,TEAL,RUST,SLATE,GRID = "#10263D","#00776F","#B94522","#475E74","#DCE4EA"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":NAVY,
                     "axes.labelcolor":SLATE,"xtick.color":SLATE,"ytick.color":NAVY,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.edgecolor":"#BBCBD7",
                     "xtick.major.size":0,"ytick.major.size":0})

CONDITIONS = [("standard","Standard"),("shift","Shifted geometry"),("ray","Independent projector"),
              ("fan","Fan beam"),("fan_near","Fan beam, close source*"),
              ("physics","Hardening and scatter"),("physics_strong","Strong hardening and scatter*"),
              ("locate","Centre error 0.5 px"),("combined","Fan, physics and centre error")]


def one(v):
    """Format to one decimal, rounding halves up as the study reports do."""
    return str(Decimal(f"{v:.9f}").quantize(Decimal(".1"),rounding=ROUND_HALF_UP))


def rows(name):
    with (DATA/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(fig,name):
    fig.savefig(FIG/name,dpi=200,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def conditions():
    data = {(r["condition"],r["method"]):r for r in rows("final-summary.csv") if r["rule"]=="own"}
    labels = [t for _,t in CONDITIONS]+["Pooled"]
    new = [100*float(data[c,"patch"]["held"]) for c,_ in CONDITIONS]
    old = [100*float(data[c,"combined"]["held"]) for c,_ in CONDITIONS]
    new.append(sum(new)/len(new)); old.append(sum(old)/len(old))
    fig,ax = plt.subplots(figsize=(7.2,4.4))
    y = list(range(len(labels)))[::-1]
    for yi,a,b in zip(y,old,new):
        ax.plot([b,a],[yi,yi],color=GRID,lw=3,zorder=1,solid_capstyle="round")
    ax.scatter(old,y,s=46,color=RUST,zorder=3,edgecolor="white",linewidth=1.5,label="Locked combined detector")
    ax.scatter(new,y,s=46,color=TEAL,zorder=3,edgecolor="white",linewidth=1.5,label="New patch classifier")
    ax.set_yticks(y,labels)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.axhline(.5,color="#BBCBD7",lw=.8)
    ax.set_xlim(0,80)
    ax.xaxis.set_major_formatter(lambda v,_:f"{v:.0f}%")
    ax.grid(axis="x",color=GRID,lw=.6); ax.set_axisbelow(True)
    ax.set_xlabel("Held-out break shapes called bridges (lower is better)")
    ax.legend(loc="lower center",bbox_to_anchor=(.45,1.0),ncol=2,frameon=False,handletextpad=.3)
    save(fig,"report_conditions.png")


def angles():
    data = rows("angle-summary.csv")
    arms = [("base15","15 uniform views"),("uniform20","20 uniform views"),
            ("targeted20","15 + 5 aimed at the joint"),("repeat20","15 + 5 repeats of one view")]
    pool = lambda arm,key:100*sum(float(r[key]) for r in data if r["arm"]==arm)/2
    held = [pool(a,"held") for a,_ in arms]
    ideal = [pool(a,"held_ideal") for a,_ in arms]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(7.4,2.7),gridspec_kw={"width_ratios":[1.55,1],"wspace":.08},sharey=True)
    y = list(range(len(arms)))[::-1]
    ax.barh(y,held,height=.55,color=[SLATE,TEAL,SLATE,RUST])
    for yi,v in zip(y,held):
        ax.text(v+1,yi,f"{one(v)}%",va="center",fontsize=9)
    ax.set_yticks(y,[t for _,t in arms]); ax.set_xlim(0,58); ax.set_xticks([0,10,20,30,40,50])
    ax.xaxis.set_major_formatter(lambda v,_:f"{v:.0f}%")
    ax.set_title("Held-out breaks called bridges",fontsize=10,loc="left",color=NAVY)
    ax.grid(axis="x",color=GRID,lw=.6); ax.set_axisbelow(True)
    bx.scatter(ideal,y,s=40,facecolor="white",edgecolor=NAVY,linewidth=1.6,zorder=3)
    for yi,v in zip(y,ideal):
        bx.text(v+.25,yi,f"{one(v)}%",va="center",fontsize=9)
    bx.set_xlim(94,100); bx.set_xticks([95,97,99])
    bx.xaxis.set_major_formatter(lambda v,_:f"{v:.0f}%")
    bx.set_title("Ideal observer, pairs ranked correctly",fontsize=10,loc="left",color=NAVY)
    bx.grid(axis="x",color=GRID,lw=.6); bx.set_axisbelow(True)
    save(fig,"report_angles.png")


def cone():
    data = {(r["domain"],r["method"]):r for r in rows("cone-summary.csv")}
    groups = [("mid","Mid-plane"),("off","Off-plane")]
    fig,ax = plt.subplots(figsize=(7.2,2.4))
    y = [1,0]
    for yi,(d,label) in zip(y,groups):
        place = 100*float(data[d,"placement"]["held_2afc"])
        patch = 100*float(data[d,"patch"]["held_2afc"])
        ideal = 100*float(data[d,"patch"]["held_ideal"])
        ax.plot([place,ideal],[yi,yi],color=GRID,lw=3,zorder=1)
        ax.scatter([place],[yi],s=46,color=RUST,zorder=3,edgecolor="white",linewidth=1.5,label="Placement baseline" if yi else None)
        ax.scatter([patch],[yi],s=46,color=TEAL,zorder=3,edgecolor="white",linewidth=1.5,label="3D classifier" if yi else None)
        ax.scatter([ideal],[yi],s=46,facecolor="white",edgecolor=NAVY,linewidth=1.6,zorder=3,label="Ideal observer" if yi else None)
        for v in (place,patch,ideal):
            ax.text(v,yi+.22,one(v),ha="center",fontsize=8.5,color=SLATE)
    ax.set_yticks(y,[t for _,t in groups]); ax.set_ylim(-.5,1.7)
    ax.set_xlim(85,100.5)
    ax.xaxis.set_major_formatter(lambda v,_:f"{v:.0f}%")
    ax.grid(axis="x",color=GRID,lw=.6); ax.set_axisbelow(True)
    ax.set_xlabel("Held-out bridge and break pairs ranked correctly")
    ax.legend(loc="lower center",bbox_to_anchor=(.45,1.0),ncol=3,frameon=False,handletextpad=.3)
    save(fig,"report_cone.png")


if __name__=="__main__":
    conditions(); angles(); cone()
