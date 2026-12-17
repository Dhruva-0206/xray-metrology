"""Paired exemplar analysis. Repeats measure sensitivity, not independent boards."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.sam3_negative_score import DEST, SHOTS, CUTS, save, choose


def read(name):
    with (DEST/name).open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("shots","negative","order","tp","fp","fn","via","pad"):
            r[k] = int(r[k])
        for k in ("cut","recall","f1"):
            r[k] = float(r[k])
    return rows


def main():
    tune = read("tune_orders.csv")
    query = read("query_orders.csv")
    assert len(tune)==306 and len(query)==36
    lock = json.loads((DEST/"thresholds.json").read_text())
    assert choose(tune)==lock
    lookup = {(r["setting"],r["order"],r["shots"],r["negative"]):r for r in query}
    assert len(lookup)==36
    for (setting,i,k,m),r in lookup.items():
        assert r["cut"]==(.5 if setting=="fixed" else lock[f"{k}_{m}"])
        assert r["tp"]+r["fn"]==267
        assert abs(2*r["tp"]/(2*r["tp"]+r["fp"]+r["fn"])-r["f1"])<1e-9
    fig,axes = plt.subplots(1,2,figsize=(11,5),sharey=True)
    fig.subplots_adjust(left=.09,right=.98,bottom=.22,top=.78,wspace=.12)
    deltas = []
    for ax,setting,title in zip(axes,("fixed","tuned"),("Fixed confidence 0.50","Support-selected confidence")):
        for j,k in enumerate(SHOTS):
            pair = np.array([[lookup[setting,i,k,m]["f1"] for m in (0,1)] for i in range(3)])
            for i in range(3):
                xr = [j-.16+i*.025,j+.11+i*.025]
                ax.plot(xr,pair[i],color="#A7B8C8",zorder=1)
                for m,color in enumerate(("#166478","#C85A25")):
                    ax.scatter(xr[m],pair[i,m],color=color,s=40,zorder=3,
                               label=("Positive only","With via and pad")[m] if i==0 and j==0 else None)
                a,b = [lookup[setting,i,k,m] for m in (0,1)]
                deltas.append(dict(setting=setting,shots=k,order=i,
                                   **{v:b[v]-a[v] for v in ("f1","tp","fp","via","pad")}))
        ax.set_xticks(range(3),["1 box","3 boxes","5 boxes"])
        ax.set_ylim(-.025,1.025)
        ax.set_xlim(-.45,2.45)
        ax.set_title(title,weight="bold",fontsize=12)
        ax.grid(axis="y",alpha=.25)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Query F1")
    fig.suptitle("PCB9 localization across three exemplar orders",weight="bold",fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.91),
               ncol=2,frameon=False)
    fig.text(.08,.06,"Each line connects the same support order. Repeated measurements on one board.")
    fig.savefig(DEST/"robustness.png",dpi=130)
    plt.close(fig)
    save("deltas.csv",deltas)
    print("Verified tuning lock and all query rows")
    for setting in ("fixed","tuned"):
        for k in SHOTS:
            rows = [r for r in deltas if r["shots"]==k and r["setting"]==setting]
            print(setting,k,"paired F1 changes",np.round([r["f1"] for r in rows],3))


if __name__=="__main__":
    main()
