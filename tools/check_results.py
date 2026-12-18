"""Check the README's aggregate arithmetic. Standard library only."""
import csv
from math import isclose
from pathlib import Path

DATA = Path(__file__).resolve().parents[1]/"docs"/"results"


def rows(name):
    with (DATA/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def check(ok,what):
    if not ok:
        raise ValueError(what)


def main():
    table = rows("v3-summary")
    check(len({(r["group"],r["policy"]) for r in table})==len(table)==66,"V3 inventory")
    for r in table:
        m,a = int(r["miss"]),int(r["alarm"])
        cost = (5*m+a)/1600+.01*(float(r["views"])-15)
        check(isclose(cost,float(r["cost"])) and
              isclose(1-m/800,float(r["sensitivity"])) and
              isclose(1-a/800,float(r["specificity"])),r["policy"])
    for group in ("nominal","shift"):
        methods = {r["policy"]:r for r in table if r["group"]==group}
        for method in ("initial_15","adaptive_stop95"):
            for field in ("flux","neck"):
                subset = [r for r in rows("v3-strata") if r["group"]==group
                          and r["policy"]==method and r["field"]==field]
                for k in ("miss","alarm"):
                    check(sum(int(r[k]) for r in subset)==int(methods[method][k]),field)
        print(group, "15-view sensitivity",format(float(methods["initial_15"]["sensitivity"]),".3%"))
    def pooled(method):
        return sum(float(r["cost"]) for r in table if r["policy"]==method)/2
    delta = pooled("initial_15")-pooled("adaptive_stop95")
    row = next(r for r in rows("v3-paired") if r["group"]=="pooled"
               and r["control"]=="adaptive_stop95" and r["metric"]=="cost")
    check(isclose(delta,float(row["mean"])) and float(row["lo"])<0<float(row["hi"]),"cost")
    print("Pooled cost difference",round(delta,5))
    rates = {r["variant"]:r for r in rows("material-rates") if r["group"]=="pooled"}
    check(len(rates)==5 and all(int(r["cases"])==960 for r in rates.values()),"controls")
    change = (int(rates["cut"]["positive"])-int(rates["open"]["positive"]))/960
    pair = next(r for r in rows("material-contrasts") if
                (r["group"],r["a"],r["b"],r["metric"])==("pooled","cut","open","call_delta"))
    check(isclose(change,float(pair["mean"])),"cut versus open")
    print("Cut minus open false-alarm rate",format(change,".3%"))
    central = {r["method"]:r for r in rows("neck-summary")
               if r["group"]=="pooled" and r["mode"]=="locked"}
    transfer = {r["method"]:r for r in rows("unseen-summary") if r["group"]=="pooled"}
    for name,cuts in (("frozen",380),("combined",293)):
        check(isclose(float(central[name]["cut"])*640,cuts),"central cut")
        check(central[name]["threshold"]==transfer[name]["threshold"],"fixed threshold")
        r = transfer[name]
        mean = sum(float(r[k]) for k in ("offset","oblique","wave","double"))/4
        check(isclose(mean,float(r["unseen"])),"unseen mixture")
    for metric,n,count in (("unseen",4800,-185),("sensitivity",1200,-31)):
        change = float(transfer["combined"][metric])-float(transfer["frozen"][metric])
        pair = next(r for r in rows("unseen-paired") if
                    (r["group"],r["reference"],r["metric"])==("pooled","frozen",metric))
        check(isclose(change*n,count) and isclose(change,float(pair["mean"])),metric)
    print("Locked training and transfer comparisons verified")
    photon = {(r["domain"],r["arm"]):r for r in rows("photon-summary") if r["flux"]=="all"}
    for (group,arm),r in photon.items():
        check(isclose((5*int(r["misses"])+int(r["alarms"]))/int(r["cases"]),float(r["loss"])),"photon "+arm)
    for r in rows("photon-paired"):
        if r["domain"]!="pooled":
            delta = float(photon[r["domain"],"adaptive"]["loss"])-float(photon[r["domain"],r["control"]]["loss"])
            check(isclose(delta,float(r["delta"]),abs_tol=1e-12),"photon contrast")
    repeat = next(r for r in rows("photon-paired") if (r["domain"],r["control"])==("pooled","repeat"))
    check(float(repeat["lo"])<0<float(repeat["hi"]),"photon primary")
    print("Photon adaptive minus repeat",round(float(repeat["delta"]),5))
    summary = {(r["domain"],r["arm"],r["rule"]):r for r in rows("threshold-summary") if r["flux"]=="all"}
    check(len(summary)==16,"threshold inventory")
    for r in summary.values():
        m,a = int(r["misses"]),int(r["alarms"])
        check(int(r["cases"])==1600 and isclose((5*m+a)/1600,float(r["loss"])) and
              isclose(1-m/800,float(r["sensitivity"])) and isclose(1-a/800,float(r["specificity"])),"threshold row")
    pairs = {(r["contrast"],r["domain"]):r for r in rows("threshold-paired")}
    def loss(group,label):
        arm,rule = label.rsplit("_",1)
        return float(summary[group,arm,rule]["loss"])
    for (name,group),r in pairs.items():
        groups = ("nominal","shift") if group=="pooled" else (group,)
        delta = sum(loss(g,r["a"])-loss(g,r["b"]) for g in groups)/len(groups)
        check(isclose(delta,float(r["delta"]),abs_tol=1e-12),name)
    primary = pairs["primary","pooled"]
    check(float(primary["hi"])<0<.05,"threshold primary")
    print("Threshold-only minus adaptive",round(float(primary["delta"]),5),"upper",round(float(primary["hi"]),5))
    connect = {(r["family"],r["domain"],r["method"]):r for r in rows("connect-summary")}
    check(len(connect)==16,"connectivity inventory")
    pairs = {(r["family"],r["metric"],r["reference"],r["domain"]):r for r in rows("connect-paired")}
    for (family,metric,ref,domain),r in pairs.items():
        doms = ("nominal","shift") if domain=="pooled" else (domain,)
        delta = sum(float(connect[family,d,"patch"][metric])-float(connect[family,d,ref][metric]) for d in doms)/len(doms)
        check(isclose(delta,float(r["delta"]),abs_tol=1e-9),"connect "+metric)
    primary = pairs["unseen","unseen","combined","pooled"]
    central = pairs["central","central_cut","combined","pooled"]
    check(float(primary["lo"])<0<float(primary["hi"]) and float(central["hi"])<0,"connect endpoints")
    print("Unseen-slit alarm change",round(float(primary["delta"]),5),"central cut",round(float(central["delta"]),5))
    final = {(r["condition"],r["method"],r["rule"]):r for r in rows("final-summary")}
    check(len(final)==72,"final inventory")
    conds = sorted({c for c,_,_ in final})
    for r in rows("final-paired"):
        cs = conds if r["condition"]=="pooled" else [r["condition"]]
        delta = sum(float(final[c,"patch",r["rule"]][r["metric"]])-float(final[c,r["reference"],r["rule"]][r["metric"]])
                    for c in cs)/len(cs)
        check(isclose(delta,float(r["delta"]),abs_tol=1e-9),"final "+r["metric"])
    fp = {(r["rule"],r["metric"],r["reference"],r["condition"]):r for r in rows("final-paired")}
    primary,sens = fp["own","held","combined","pooled"],fp["own","sensitivity","combined","pooled"]
    check(float(primary["hi"])<0 and float(sens["lo"])>-.05,"final success")
    print("Held-out shape alarm change",round(float(primary["delta"]),5),"sensitivity lower",round(float(sens["lo"]),5))
    angle = {(r["domain"],r["arm"]):r for r in rows("angle-summary")}
    check(len(angle)==8,"angle inventory")
    for r in rows("angle-paired"):
        doms = ("nominal","shift") if r["domain"]=="pooled" else (r["domain"],)
        delta = sum(float(angle[d,r["arm"]][r["metric"]])-float(angle[d,r["reference"]][r["metric"]]) for d in doms)/len(doms)
        check(isclose(delta,float(r["delta"]),abs_tol=1e-9) and float(r["lo"])<=float(r["delta"])<=float(r["hi"]),
              "angle "+r["contrast"]+" "+r["metric"])
    ap = next(r for r in rows("angle-paired") if r["contrast"]=="primary" and r["metric"]=="held" and r["domain"]=="pooled")
    print("Targeted minus repeated held-out alarm change",round(float(ap["delta"]),5),
          [round(float(ap["lo"]),5),round(float(ap["hi"]),5)])
    cone = {(r["domain"],r["method"]):r for r in rows("cone-summary")}
    check(len(cone)==4,"cone inventory")
    for r in rows("cone-intervals"):
        doms = ("mid","off") if r["domain"]=="pooled" else (r["domain"],)
        if r["method"]=="patch_minus_placement":
            value = sum(float(cone[d,"patch"][r["quantity"]])-float(cone[d,"placement"][r["quantity"]]) for d in doms)/len(doms)
        else:
            value = sum(float(cone[d,r["method"]][r["quantity"]]) for d in doms)/len(doms)
        check(isclose(value,float(r["estimate"]),abs_tol=1e-9) and float(r["lo"])<=value<=float(r["hi"]),
              "cone "+r["method"]+" "+r["quantity"]+" "+r["domain"])
    for d in ("mid","off"):
        for m in ("patch","placement"):
            g = float(cone[d,m]["held_ideal"])-float(cone[d,m]["held_2afc"])
            check(isclose(g,float(cone[d,m]["held_gap"]),abs_tol=1e-9),"cone gap "+d+" "+m)
    cp = next(r for r in rows("cone-intervals") if r["domain"]=="pooled" and r["method"]=="patch" and r["quantity"]=="held_gap")
    check(0<float(cp["lo"]) and float(cp["hi"])<.099,"cone endpoints")
    print("3D held-out gap to the ideal",round(float(cp["estimate"]),5),[round(float(cp["lo"]),5),round(float(cp["hi"]),5)])
    filtered = [r for r in rows("pcb-spatial") if r["model"]=="intensity"]
    check([sum(int(r[k]) for r in filtered) for k in ("labels","tp","pred","matched","refs")]
          ==[422,387,595,535,618],"PCB9")
    check(sum(int(r["total"]) for r in rows("fics-depth"))==972,"FICS")
    print("Aggregate checks passed. No models or raw scans were used.")


if __name__=="__main__":
    main()
