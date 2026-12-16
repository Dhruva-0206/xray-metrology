"""Plot unreviewed changes against the corresponding pilot 2 reference."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.localization_study import OUT


def main():
    with (OUT/"paired.csv").open() as f:
        data = {(r["variant"],r["mode"]):r for r in csv.DictReader(f) if r["metric"]=="errors"}
    labels = {"axial_minus":"Along axis −1 px","axial_plus":"Along axis +1 px",
              "transverse_minus":"Across axis −1 px","transverse_plus":"Across axis +1 px",
              "gap_minus":"Narrow gap 1 px*","gap_plus":"Widen gap 1 px",
              "outer_minus":"Exterior −10%","outer_plus":"Exterior +10%",
              "clip_outer":"Clip exterior to [0, 1]","blur_swap":"Wrong blur",
              "known_pose":"Known pose","known_pose_gap":"Known pose + gap",
              "known_outer":"Known exterior","known_both":"Known pose, gap, exterior"}
    fig,ax = plt.subplots(figsize=(9,7.5))
    fig.subplots_adjust(left=.32,right=.97,bottom=.17,top=.87)
    ax.axhspan(9.5,13.5,color="#eef2f6")
    ax.axvline(0,ls="--",color="#61727e")
    y = np.arange(len(labels))
    for mode,offset,color,title in [("reuse",-.14,"#176d79","15 views"),("selected",.14,"#9a482a","16 views, reselected")]:
        x,lo,hi = np.array([[float(data[name,mode][key]) for name in labels]
                            for key in ("delta","low","high")])
        ax.errorbar(x,y+offset,xerr=[x-lo,hi-x],fmt="o",color=color,ms=5,label=title)
    ax.set_yticks(y,labels.values())
    ax.set_ylim(13.5,-.5)
    ax.set_xlabel("Change in errors per 320 cases relative to each unperturbed model")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=2,frameon=False)
    fig.suptitle("Sensitivity to geometry and surrounding material",weight="bold")
    fig.text(.04,.055,"Paired 95% scene bootstrap intervals. Shading marks privileged diagnostics.")
    fig.text(.04,.025,"* Gap estimate floored at 0.25 px. Positive changes mean more errors.")
    fig.savefig(OUT/"sensitivity.png",dpi=120)
    plt.close(fig)


if __name__=="__main__":
    main()
