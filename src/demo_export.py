"""Export locked-model outputs and example scenes for the static demo in demo/.

python -m src.demo_export
Every number shown by the demo comes from the confirmatory test sets and the committed lock.
"""
import csv
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
import numpy as np

from src.final_score import LOCK, digest, load, restore, score_all
from src.material_bank import BASE, network
from src.varied_bank import CONDITIONS, HELD, NAMES, POS, scene, simulate

DEMO = BASE/"demo"
EXPECTED = "5e34d53d801b7f80bd7cf4684b534a61aca5bc517d38788a8c15e8c8061e32b5"
SHOWN = {"standard":"Standard simulator","fan":"Fan beam","physics":"Beam hardening and scatter"}
SCENES = (0,37,74,111)        # fixed indices, chosen before looking at any score
VARIANTS = {"open":0,"bridge":1,"shaved":4,"central":2,"varied_a_local":5,"stepped_local":9,"beaded_local":11}
LABEL = {"open":"Open pair","bridge":"Bridge","shaved":"Thinned bridge","central":"Central cut",
         "varied_a_local":"Random cut","stepped_local":"Staircase crack","beaded_local":"Void chain"}
TITLES = {"standard":"Standard","shift":"Shifted geometry","ray":"Independent projector","fan":"Fan beam",
          "fan_near":"Fan beam, close source","physics":"Hardening and scatter",
          "physics_strong":"Strong hardening and scatter","locate":"Centre error 0.5 px",
          "combined":"Fan, physics and centre error"}
CROP = 32                      # half-width of the displayed field in pixels
ZOOM = 8                       # half-width of the magnified neck view


def pct(v):
    """Percent to one decimal, halves rounded up, as in the written reports."""
    return float(Decimal(str(round(100*float(v),9))).quantize(Decimal("0.1"),ROUND_HALF_UP))


def final_tables():
    """Per-condition rates and paired changes from the committed stress-tested holdout."""
    rows = list(csv.DictReader(open(BASE/"docs/results/final-paired.csv")))
    summary = list(csv.DictReader(open(BASE/"docs/results/final-summary.csv")))
    def find(cond,metric):
        r = next(r for r in rows if r["rule"]=="own" and r["metric"]==metric and r["reference"]=="combined"
                 and r["condition"]==cond)
        return [pct(r[k]) for k in ("delta","lo","hi")]
    def rate(cond,method,metric):
        r = next(r for r in summary if r["rule"]=="own" and r["condition"]==cond and r["method"]==method)
        return pct(r[metric])
    conditions = [dict(id=c,title=TITLES[c],held=find(c,"held"),sensitivity=find(c,"sensitivity"),
                       open=find(c,"open"),patch=rate(c,"patch","held"),combined=rate(c,"combined","held"),
                       v3=rate(c,"v3","held"))
                  for c in CONDITIONS]
    return dict(conditions=conditions,primary=find("pooled","held"),primary_sensitivity=find("pooled","sensitivity"),
                primary_open=find("pooled","open"))


def png(path,a,lo,hi):
    from PIL import Image
    x = np.clip((np.asarray(a,float)-lo)/(hi-lo),0,1)
    Image.fromarray((x*255).round().astype(np.uint8),mode="L").save(path,optimize=True)


def curve(s,target):
    """Rates at the cutoff that keeps `target` of connected cases."""
    q = np.sort(s[...,POS].ravel())
    t = q[-int(np.ceil(target*len(q)))]
    hit = s>=t
    return dict(sensitivity=hit[...,POS].mean(),held=hit[...,HELD].mean(),open=hit[...,0].mean(),
                central=hit[...,2].mean())


ARM_LABEL = {"base15":"15 views (baseline)","uniform20":"20 evenly spaced views",
             "targeted20":"15 views + 5 aimed at the joint","repeat20":"15 views + 5 repeats of one view"}


def angles():
    """Per-arm rates from the committed targeted-projection study."""
    rows = list(csv.DictReader(open(BASE/"docs/results/angle-summary.csv")))
    out = {}
    for dom in ("pooled","nominal","shift"):
        out[dom] = []
        for arm in ARM_LABEL:
            rs = [r for r in rows if r["arm"]==arm and (dom=="pooled" or r["domain"]==dom)]
            mean = lambda k: pct(sum(float(r[k]) for r in rs)/len(rs))
            out[dom].append(dict(arm=arm,label=ARM_LABEL[arm],exposures=15 if arm=="base15" else 20,
                                 held=mean("held"),sensitivity=mean("sensitivity"),ideal=mean("held_ideal")))
    return out


def cone():
    """Held-out within-pair ranking in 2D (final study, standard) and 3D (cone-beam check)."""
    rows = list(csv.DictReader(open(BASE/"docs/results/cone-summary.csv")))
    final = next(r for r in csv.DictReader(open(BASE/"docs/results/final-summary.csv"))
                 if r["condition"]=="standard" and r["method"]=="patch" and r["rule"]=="own")
    out = [dict(id="2d",label="2D slices (stress-tested holdout)",classifier=pct(final["held_2afc"]),
                ideal=pct(final["held_ideal"]),placement=None,called=pct(final["held"]),scenes=150,
                gap=pct(float(final["held_ideal"])-float(final["held_2afc"])))]
    for dom,label in (("mid","3D, joints in the orbit plane"),("off","3D, joints off the orbit plane")):
        get = lambda m,k: pct(next(r for r in rows if r["domain"]==dom and r["method"]==m)[k])
        out.append(dict(id=dom,label=label,classifier=get("patch","held_2afc"),ideal=get("patch","held_ideal"),
                        placement=get("placement","held_2afc"),called=get("patch","held"),scenes=300,
                        gap=get("patch","held_gap")))
    return out


def tables(data):
    """Write results.js and fill the static tables from data."""
    # A script file rather than JSON so the page also works when opened from disk.
    (DEMO/"results.js").write_text("window.DEMO="+json.dumps(data,separators=(",",":"))+";\n")
    def signed(v):
        return "0.0" if abs(v)<.05 else f"{v:+.1f}".replace("-","\u2212")
    page = (DEMO/"index.html").read_text(encoding="utf-8")
    def fill(tag,rows_html):
        nonlocal page
        a,b = page.index(f"<!-- {tag}:start -->"),page.index(f"<!-- {tag}:end -->")
        page = page[:a]+f"<!-- {tag}:start -->\n"+rows_html+"\n"+page[b:]
    fill("results","\n".join(
        f'<tr><th scope="row">{c["title"]}</th><td>{c["patch"]:.1f}</td><td>{c["combined"]:.1f}</td>'
        f'<td>{signed(c["held"][0])} [{signed(c["held"][1])}, {signed(c["held"][2])}]</td>'
        f'<td>{signed(c["sensitivity"][0])}</td><td>{signed(c["open"][0])}</td></tr>' for c in data["conditions"]))
    fill("angles","\n".join(
        f'<tr><th scope="row">{r["label"]}</th><td>{r["exposures"]}</td><td>{r["held"]:.1f}</td>'
        f'<td>{r["sensitivity"]:.1f}</td><td>{r["ideal"]:.1f}</td></tr>' for r in data["angle"]["pooled"]))
    fill("cone","\n".join(
        f'<tr><th scope="row">{r["label"]}</th><td>{r["ideal"]:.1f}</td><td>{r["classifier"]:.1f}</td>'
        f'<td>{"n/a" if r["placement"] is None else format(r["placement"],".1f")}</td>'
        f'<td>{r["gap"]:.1f}</td><td>{r["called"]:.1f}</td></tr>' for r in data["cone"]))
    (DEMO/"index.html").write_text(page,encoding="utf-8")


def refresh():
    """Update the study tables in results.js without regenerating scenes or images."""
    text = (DEMO/"results.js").read_text()
    data = json.loads(text[len("window.DEMO="):].rstrip().rstrip(";"))
    data.update(final_tables(),angle=angles(),cone=cone())
    tables(data)


def main():
    import torch
    torch.set_num_threads(8)
    if digest(LOCK)!=EXPECTED:
        raise ValueError("Unexpected lock")
    models,record = restore()
    (DEMO/"img").mkdir(parents=True,exist_ok=True)
    targets = np.round(np.arange(.5,.981,.01),2)
    curves,scores = {},{}
    for c in CONDITIONS:
        d = load("test_"+c)
        scores[c] = score_all(models,d)
        curves[c] = {m:[{k:round(float(v),4) for k,v in curve(scores[c][m],t).items()} for t in targets]
                     for m in ("patch","combined")}
    pooled = {m:[{k:round(float(np.mean([curves[c][m][i][k] for c in CONDITIONS])),4)
                  for k in curves[CONDITIONS[0]][m][0]} for i in range(len(targets))] for m in ("patch","combined")}
    tabs = final_tables()
    conditions = tabs["conditions"]
    net = network()
    cases = []
    for c in SHOWN:
        cut = record["cutoffs"][c]
        for n in SCENES:
            key,g,images,_ = scene("test_"+c,n)
            fbp,counts,blur,centers,*_ = simulate(("test_"+c,n))
            with torch.inference_mode():
                enh = net(torch.from_numpy(fbp[:,None])).numpy()[:,0]
            # Check the regenerated scene against the stored test bank.
            stored = load("test_"+c)["patches"][n]
            from src.connect_bank import patch
            if not np.allclose(patch(fbp[1],centers),stored[0,1,0],atol=1e-4):
                raise ValueError("Regenerated scene differs from test bank")
            mid = np.rint(np.mean(g["centers_yx"],0)).astype(int)
            y0,x0 = np.clip(mid-CROP,0,128-2*CROP)
            win = (slice(y0,y0+2*CROP),slice(x0,x0+2*CROP))
            yz,xz = np.rint(np.mean(centers,0)).astype(int)-ZOOM
            zoom = (slice(yz,yz+2*ZOOM),slice(xz,xz+2*ZOOM))
            for v,j in VARIANTS.items():
                stem = f"{c}-{n}-{v}"
                png(DEMO/f"img/{stem}-truth.png",images[j][win],0,1)
                png(DEMO/f"img/{stem}-truth-zoom.png",images[j][zoom],0,1)
                entry = dict(condition=c,scene=n,variant=v,label=LABEL[v],
                             connected=bool(POS[j]),gap=round(float(g["gap_px"]),2),width=round(float(g["neck_px"]),2),
                             flux={})
                for f,flux in enumerate((2000,20000)):
                    k = f*len(NAMES)+j
                    png(DEMO/f"img/{stem}-{flux}-fbp.png",fbp[k][win],-.15,1.15)
                    png(DEMO/f"img/{stem}-{flux}-cnn.png",enh[k][win],-.15,1.15)
                    png(DEMO/f"img/{stem}-{flux}-fbp-zoom.png",fbp[k][zoom],-.15,1.15)
                    png(DEMO/f"img/{stem}-{flux}-cnn-zoom.png",enh[k][zoom],-.15,1.15)
                    line = -np.log(np.maximum(counts[k],1)/flux)/.04
                    png(DEMO/f"img/{stem}-{flux}-sino.png",line[20:108].T,0,70)
                    entry["flux"][flux] = {m:dict(score=round(float(scores[c][m][n,f,j]),4),cutoff=round(cut[m],4),
                                                  call=bool(scores[c][m][n,f,j]>=cut[m]))
                                           for m in ("patch","combined")}
                cases.append(entry)
            print(c,n,flush=True)
    angle = angles()
    data = dict(lock=EXPECTED,angle=angle,targets=[float(t) for t in targets],curves=curves,pooled=pooled,
                cases=cases,crop=2*CROP,cone=cone(),**tabs)
    tables(data)
    print(len(cases),"cases")


if __name__=="__main__":
    refresh() if sys.argv[1:]==["--tables"] else main()
