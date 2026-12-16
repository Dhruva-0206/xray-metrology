"""Descriptive separability and paired stage errors. V2 validation only."""
import csv
import numpy as np
from scipy.stats import rankdata
from PIL import Image, ImageDraw
from src.connection_scores import OUT as ROBUST, RUNS, ROOT, strength
from src.cost_audit import DEST, SEEDS, ARMS

OUT = DEST.parent/"separation_v2"


def auc(y, score):
    pos = y.sum()
    if not 0 < pos < len(y):
        raise ValueError("Both classes required")
    return (rankdata(score)[y].sum()-pos*(pos+1)/2)/(pos*(len(y)-pos))


def transitions(before, after, truth):
    b, a = before != truth, after != truth
    return dict(persistent=int((b & a).sum()), introduced=int((~b & a).sum()),
                corrected=int((b & ~a).sum()), stable_correct=int((~b & ~a).sum()))


def save(name, rows):
    with (OUT/name).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def contrasts(xs, y, arm):
    # Same resampled scenes and model seeds for all three features.
    rng = np.random.default_rng(26412)
    draws = []
    for _ in range(40):
        i = (16*rng.integers(40, size=(50,40,1))+np.arange(16)).reshape(50,640)
        k = rng.integers(5, size=(50,5))
        b = xs[k[:,:,None], i[:,None,:]][:,:,:, [0,2,3]]
        ranks = rankdata(b, axis=2)
        a = ((ranks*y[i][:,None,:,None]).sum(2)-320*321/2)/(320**2)
        draws.append(a.mean(1))
    values = np.concatenate(draws)
    for j, name in [(1,"image"),(2,"counts")]:
        lo, hi = np.percentile(values[:,j]-values[:,0],[2.5,97.5])
        yield dict(arm=arm, feature=name, low=lo, high=hi)


def main():
    OUT.mkdir(exist_ok=False)
    with np.load(ROBUST/"42.npz") as z:
        fbp = z["validation_fbp"]
    meta = fbp[:, :5].astype(int)
    y = meta[:, 4].astype(bool)
    clean, params = [], []
    for key in meta[::16, 0]:
        with np.load(ROOT/"validation"/f"{key:04}.npz") as z:
            clean.extend([strength(a, z["centers_yx"]) for a in z["clean"]]*8)
            params.append([float(z[f]) for f in ("gap_px", "neck_px", "blur")])
    clean = np.array(clean)
    assert np.all(meta[:,3] == np.arange(len(y))%2)
    gap, neck, blur = np.repeat(params,16,axis=0).T
    groups = {"all": np.ones(len(y),bool)}
    for label, values in (("views",meta[:,1]), ("flux",meta[:,2]), ("blur",blur),
                          ("neck",neck), ("gap_bin",np.digitize(gap,[1.5,4,5.5]))):
        for value in np.unique(values):
            groups[f"{label}_{value}"] = values == value
    stats, stages, intervals = [], [], []
    for arm in ARMS:
        with np.load(DEST/f"{arm}_policies.npz") as z:
            np.testing.assert_array_equal(meta, z["meta"])
            np.testing.assert_array_equal(SEEDS, z["seeds"])
            xs = z["x"]
        assert (meta[:,0].reshape(40,16) == meta[::16,0,None]).all()
        assert (y.reshape(40,16).sum(1) == 8).all()
        intervals.extend(contrasts(xs, y, arm))
        for k, x in enumerate(xs):
            features = dict(connection=x[:,0], image=x[:,2], counts=x[:,3])
            if arm == "all":
                features.update(clean=clean[:,0], fbp=fbp[:,5])
            for group, i in groups.items():
                for name, s in features.items():
                    row = dict(arm=arm, seed=SEEDS[k], group=group, feature=name,
                               n=int(i.sum()), auc=auc(y[i],s[i]))
                    for c, label in [(False,"open"), (True,"bridge")]:
                        q = np.percentile(s[i & (y==c)], [25,50,75])
                        row.update({label+str(j):v for j,v in zip((25,50,75),q)})
                    stats.append(row)
            if arm != "all":
                continue
            # Exclude unresolved center locations explicitly at each transition.
            for name, a, b in [("clean_fbp",clean,fbp[:,5:7]), ("fbp_cnn",fbp[:,5:7],x)]:
                valid = (a[:,1]>=.5) & (b[:,1]>=.5)
                for group, idx in groups.items():
                    for c in (False,True):
                        pool = idx & (y==c)
                        i = pool & valid
                        stages.append(dict(seed=SEEDS[k], group=group, stage=name, bridge=int(c),
                            unresolved=int((pool & ~valid).sum()), total=int(pool.sum()),
                            **transitions(a[i,0]>=.5,b[i,0]>=.5,c)))
        if arm == "all":
            examples(meta, fbp, xs[0], y)
    save("paired.csv", intervals)
    save("features.csv", stats)
    save("transitions.csv", stages)
    for arm in ARMS:
        for name in ("clean","fbp","connection","image","counts"):
            vals = [r["auc"] for r in stats if r["arm"]==arm and r["feature"]==name and r["group"]=="all"]
            if vals:
                print(arm, name, round(np.mean(vals),4))
    for name in ("clean_fbp","fbp_cnn"):
        for c in (0,1):
            rows = [r for r in stages if r["stage"]==name and r["bridge"]==c and r["group"]=="all"]
            print(name, c, {j:float(np.mean([r[j] for r in rows])) for j in
                            ("persistent","introduced","corrected","unresolved")})


def examples(meta, fbp, x, y):
    pred = np.load(RUNS/"42/validation_image.npy", mmap_mode="r").reshape(-1,128,128)
    sheet = Image.new("RGB",(640,4*150))
    d = ImageDraw.Draw(sheet)
    for j, (truth, prior, final) in enumerate([(0,0,1),(0,1,1),(1,0,1),(1,0,0)]):
        i = np.flatnonzero((y==truth) & ((fbp[:,5]>=.5)==prior) & (fbp[:,6]>=.5)
                           & ((x[:,0]>=.5)==final) & (x[:,1]>=.5))
        if not len(i):
            continue
        n = i[0]
        key,v,f,slot,_ = meta[n]
        with np.load(ROOT/"validation"/f"{key:04}.npz") as z:
            for k, a in enumerate([z["clean"][slot], z[f"fbp_{v}_{f}"][slot], pred[n]]):
                im = Image.fromarray(np.clip(a*255,0,255).astype("uint8"))
                sheet.paste(im,(k*140, j*150+18))
                d.text((k*140,j*150),("Clean","FBP","CNN 1")[k])
        d.multiline_text((430,j*150+35), ("Miss" if truth else "False alarm") +
                         (" corrected" if final == truth else " introduced" if truth==prior else " persistent") +
                         f"\nScene {key}, {v} views\nFlux {f}, seed 42")
    sheet.save(OUT/"examples.png")


if __name__ == "__main__":
    main()
