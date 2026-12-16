from src.fit_surfaces import templates
from src.withheld import OUT
import numpy as np

DEST=OUT.parent/"fitted_v1"


def main():
    for arm in ("all","withheld"):
        src=np.load(OUT/f"{arm}_images.npy",mmap_mode="r").reshape(-1,128,128)
        pars=[]
        target=np.lib.format.open_memmap(DEST/f"{arm}_templates.npy","w+",dtype="f",
                                         shape=(len(src),12,128,128))
        for i,a in enumerate(src):
            target[i],p=templates(a)
            pars.append(p)
        target.flush()
        np.save(DEST/f"{arm}_params.npy",pars)
        print(arm,len(pars),"weak",sum(p[-1] for p in pars),flush=True)


if __name__=="__main__":
    main()
