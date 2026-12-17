"""Extend the fixed FICS registration study. All distances are in pixels."""
import io
import zipfile

import numpy as np
from PIL import Image

from src.fics_sample import BASE
from src.fics_register import REGIONS, register, measure
from src.sensitivity_diagnosis import save

OUT = BASE/"outputs/physical_v3"
FICS = BASE/"FICS X-RAY RAW DATA COLLECTION.zip"


def band(i):
    d = abs(i-540)
    return "pilot" if d<=5 else "near" if d<=15 else "far"


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    original = np.load(BASE/"outputs/fics_pilot/frontal.npy",mmap_mode="r")
    ref = original[5]
    rows = []
    with zipfile.ZipFile(FICS) as outer,outer.open("Reconstructed_Tiff_Files.zip") as stream:
        with zipfile.ZipFile(stream) as inner:
            for i in range(500,581):
                path = f"Reconstructed Tiff Files/Frontal View/Frontal View{i:04}.tif"
                with Image.open(io.BytesIO(inner.read(path))) as image:
                    a = np.asarray(image,dtype="float32")
                if a.shape!=ref.shape or not np.isfinite(a).all():
                    raise ValueError(path)
                if band(i)=="pilot":
                    np.testing.assert_array_equal(a,original[i-535])
                for j,(l,r,y) in enumerate(REGIONS):
                    dx,dy,corr = register(ref,a,(l+r)//2,y)
                    valid = corr>=.70 and max(abs(dx),abs(dy))<5
                    raw = measure(a,l,r,y)
                    reg = measure(a,l+dx,r+dx,y+dy) if valid else None
                    rows.append(dict(region=j+1,index=i,band=band(i),dx=dx,dy=dy,ncc=corr,
                                     accepted=int(valid),fixed=raw,registered=reg,
                                     reference=measure(ref,l,r,y)))
    save(OUT/"fics.csv",rows)
    stats = []
    for group in ("pilot","near","far"):
        batch = [r for r in rows if r["band"]==group]
        both = [r for r in batch if all(r[k] is not None for k in ("reference","fixed","registered"))]
        result = dict(band=group,total=len(batch),accepted=sum(r["accepted"] for r in batch),
                      fixed=sum(r["fixed"] is not None for r in batch),
                      registered=sum(r["registered"] is not None for r in batch),paired=len(both))
        for k in ("fixed","registered"):
            drift = [abs(r[k]-r["reference"]) for r in both]
            result[k+"_median"],result[k+"_p90"] = np.percentile(drift,[50,90]) if drift else (None,None)
        stats.append(result)
        print(result)
    save(OUT/"fics_summary.csv",stats)


if __name__=="__main__":
    main()
