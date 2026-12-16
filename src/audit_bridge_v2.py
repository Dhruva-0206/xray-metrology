"""Integrity checks on all splits. Sampling diagnostics only for development."""
import csv
import hashlib
import json
from collections import Counter
import numpy as np
from src.bridge_v2 import (ROOT, BASE, VIEWS, FLUX, SCALE, SPLITS, THETA,
                           connected, layout, backproject)

OUT = BASE/"outputs/bridge_v2"


def main():
    OUT.mkdir(exist_ok=True)
    with (ROOT/"manifest.csv").open() as f:
        rows=list(csv.DictReader(f))
    jobs=list(layout())
    assert len(rows)==len(jobs)==len(set(key for _,_,key in jobs))
    seen=set()
    checks=Counter()
    diagnostics=[]
    for row,(split,n,key) in zip(rows,jobs):
        assert (row["split"],int(row["index"]),int(row["key"]))==(split,n,key)
        path=ROOT/split/row["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"]
        with np.load(path,allow_pickle=False) as z:
            assert z["key"]==key
            np.testing.assert_array_equal(z["theta"],THETA)
            tags=z["bridge"]
            assert sorted(tags)==[0,1]
            a=z["clean"]
            assert a.shape==(2,128,128) and a.min()>=0 and a.max()<=1
            diff=a[tags.argmax()]-a[tags.argmin()]
            assert diff.min()>=0 and diff.max()>0
            fingerprint=hashlib.sha256(a[tags.argmin()].tobytes()).digest()
            assert fingerprint not in seen
            seen.add(fingerprint)
            if split in ("train","validation"):
                for t,image in zip(tags,a):
                    diagnostics.append([split,key,t,float(z["gap_px"]),float(z["neck_px"]),
                                        *[int(connected(image>=.5,z["centers_yx"],diag))
                                          for diag in (False,True)]])
            for views in VIEWS:
                for flux in FLUX:
                    suffix=f"{views}_{flux}"
                    counts=z["counts_"+suffix]
                    images=z["fbp_"+suffix]
                    assert counts.shape==(2,128,views) and counts.dtype==np.uint32
                    assert images.shape==a.shape and np.isfinite(images).all()
                    if split=="train" and n==0:
                        for raw,image in zip(counts,images):
                            p=(-np.log(np.maximum(raw.astype(float),1)/flux)/SCALE).astype("f")
                            np.testing.assert_allclose(backproject(p,THETA[::120//views]),
                                                       image,rtol=1e-5,atol=1e-6)
                            checks["replayed"]+=1
                    checks["scans"]+=2
    with (OUT/"sampling.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("split key bridge gap_px neck_px connected4 connected8".split())
        w.writerows(diagnostics)
    results=dict(checks,unique_scenes=len(seen),splits=SPLITS,
                 bytes=sum(p.stat().st_size for p in ROOT.rglob("*.npz")))
    for split in ("train","validation"):
        for adj in (4,8):
            r=[d for d in diagnostics if d[0]==split]
            pos=5 if adj==4 else 6
            results[f"{split}_{adj}"]=dict(pairs=len(r)//2,
                disconnected_bridges=sum(int(d[2]==1 and d[pos]==0) for d in r),
                connected_open=sum(int(d[2]==0 and d[pos]==1) for d in r))
    report=json.dumps(results,indent=2)
    (OUT/"audit.json").write_text(report)
    print(report)


if __name__=="__main__":
    main()
