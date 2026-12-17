"""Compare two fixed native-scale localization runs on exactly the same tiles."""
import csv
from src.pcb_localize import OUT


def read(name,file):
    with (OUT/name/file).open() as f:
        return list(csv.DictReader(f))


def summarize(rows):
    for r in rows:
        assert int(r["labels"])==int(r["tp"])+int(r["fn"])
        assert int(r["pred"])==int(r["tp"])+int(r["fp"])
    n,p,t,f,m = [sum(int(r[key]) for r in rows) for key in ("labels","pred","tp","fp","fn")]
    return dict(labels=n,predictions=p,tp=t,fp=f,fn=m,precision=t/p if p else None,
                recall=t/n if n else None,f1=2*t/(n+p) if n+p else None,
                matched_iou=sum(float(r["iou_sum"]) for r in rows)/t if t else None)


def main():
    ref = read("classical","tiles.csv")
    assert len(ref)==336 and len({tuple(r.values()) for r in ref})==336
    assert ref==read("sam3","tiles.csv")
    rows = []
    for name in ("classical","sam3"):
        results = read(name,"metrics.csv")
        assert len(results)==12
        labels = [(r["image"],r["region"],r["labels"]) for r in results]
        if name=="classical":
            expected = labels
        assert labels==expected
        for region in ("support","query"):
            metrics = summarize([r for r in results if r["region"]==region])
            print(name,region,metrics)
            rows.append(dict(method=name,region=region,**metrics))
    with (OUT/"sam3/comparison.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
