"""Post hoc controls for CNN count and boosted model inputs. No tuning."""
import numpy as np
import sklearn
from src.interpret_score import dataset, train, calibrate, tree, CORE, TIE, ARMS, OUT, review, write
from src.separability import auc


def main():
    x,y = dataset()
    with np.load(OUT/"predictions.npz") as z:
        base = {name:z[name] for name in z.files}
    replay,err = train(x,y[:1280])
    for name,p in dict(**replay,error=err).items():
        np.testing.assert_allclose(base[name],p,atol=1e-12,rtol=0)
    print("Verified model replay",sklearn.__version__)
    controls = dict(two_features=["image","mix"],
                    single_cnn=["image","mix","corrected","gap","flux"])
    for name,keys in controls.items():
        a = x[:,[CORE.index(k) for k in keys]]
        raw = tree().fit(a[:960],y[:960]).predict_proba(a)[:,1]
        base[name] = calibrate(raw,y[:1280])[1280:]
    truth = base["truth"]
    np.testing.assert_array_equal(truth,y[1280:])
    rows,contrasts = [],[]
    for j,arm in enumerate(ARMS):
        sl = slice(j*640,(j+1)*640)
        boot = {}
        for name in ["mixture","two_features","single_cnn","tree_basic","tree_uncertain","learned_review"]:
            p = base[name if name!="learned_review" else "tree_uncertain"][sl]
            e = base["error"][sl] if name=="learned_review" else np.where(p>=.5,1-p,p)
            wrong = (p>=.5)!=truth
            order = sorted(range(640),key=lambda i:(-e[i]*(1 if p[i]>=.5 else 5),TIE[i]))
            d = np.zeros(640,bool)
            d[order[:64]] = True
            m = int((truth & wrong & ~d).sum())
            f = int((~truth & wrong & ~d).sum())
            np.testing.assert_array_equal(review(p,truth,TIE,e),[m,f,5*m+f])
            rows.append(dict(arm=arm,method=name,auc=auc(truth,p),error_auc=auc(wrong,e),
                             misses=m,alarms=f,loss=5*m+f))
            rng = np.random.default_rng(31710)
            chunks = []
            for _ in range(50):
                i = (4*rng.integers(160,size=(100,160,1))+np.arange(4)).reshape(100,640)
                chunks.append(review(p[i],truth[i],TIE[i],e[i]))
            boot[name] = np.concatenate(chunks)
        for name,ref in [("tree_basic","mixture"),("tree_basic","single_cnn"),
                         ("single_cnn","two_features"),("two_features","mixture")]:
            lo,hi = np.percentile(boot[name]-boot[ref],[2.5,97.5],axis=0)
            for k,metric in enumerate(("misses","alarms","loss")):
                contrasts.append(dict(arm=arm,method=name,vs=ref,metric=metric,low=lo[k],high=hi[k]))
    write("controls.csv",rows)
    write("controls_intervals.csv",contrasts)
    np.savez_compressed(OUT/"controls.npz",**{k:base[k] for k in controls})


if __name__=="__main__":
    main()
