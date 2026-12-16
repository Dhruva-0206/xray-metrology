"""Secondary 10% manual review check, locked cost ratio, development only."""
import numpy as np
from src.shape_mix import OUT
from src.shape_mix_score import save
from src.independent_eval import select


def main():
    tie = np.random.default_rng(31704).permutation(320)
    rows = []
    with np.load(OUT/"calls.npz") as z:
        y = z["truth"]
        for name in z.files:
            if name=="truth":
                continue
            p = z[name]
            call = p>=.5
            d = select(p,call,np.zeros_like(y),tie,32)
            assert d.sum()==32
            m = int((y & ~call & ~d).sum())
            a = int((~y & call & ~d).sum())
            rows.append(dict(method=name,misses=m,alarms=a,loss=5*m+a,
                             correct_releases=int((~y & ~call & ~d).sum())))
    save("review.csv",rows)


if __name__=="__main__":
    main()
