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
    filtered = [r for r in rows("pcb-spatial") if r["model"]=="intensity"]
    check([sum(int(r[k]) for r in filtered) for k in ("labels","tp","pred","matched","refs")]
          ==[422,387,595,535,618],"PCB9")
    check(sum(int(r["total"]) for r in rows("fics-depth"))==972,"FICS")
    print("Aggregate checks passed. No models or raw scans were used.")


if __name__=="__main__":
    main()
