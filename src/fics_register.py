"""Local translation registration on existing frontal slices, in pixels."""
import csv
import numpy as np
from PIL import Image, ImageDraw
from src.fics_profiles import OUT, PAIRS, edges, window

REGIONS = PAIRS + [(1007,1062,y) for y in (243,321,397,475,552,629,707,865)]


def register(ref, moving, x, y):
    # Exclude the central measurement strip from reference matching.
    def patch(a, dx, dy):
        b = a[y+dy-28:y+dy+29, x+dx-65:x+dx+66]
        z = np.concatenate((b[:21], b[-21:])).astype(float)
        z -= z.mean()
        return z / max(np.linalg.norm(z), 1e-10)
    anchor = patch(ref, 0, 0)
    score, _, dx, dy = max(((anchor*patch(moving, i, j)).sum(), -i*i-j*j, i, j)
                           for i in range(-5,6) for j in range(-5,6))
    return dx, dy, score


def measure(a, l, r, y):
    pair = edges(a[y-2:y+3,l:r+1].astype(float).mean(0))
    return None if pair is None else pair[1]-pair[0]


def main():
    dest = OUT/"registered"
    dest.mkdir(exist_ok=False)
    stack = np.load(OUT/"frontal.npy", mmap_mode="r")
    assert stack.shape == (11,2020,1370)
    rows = []
    sheet = Image.new("RGB", (3*300,12*78))
    for j,(l,r,y) in enumerate(REGIONS):
        for k,a in enumerate(stack):
            x = (l+r)//2
            dx,dy,ncc = register(stack[5],a,x,y)
            valid = ncc >= .70 and max(abs(dx),abs(dy)) < 5
            raw = measure(a,l,r,y)
            gap = measure(a,l+dx,r+dx,y+dy) if valid else None
            rows.append(dict(region=j+1, slice=k+535, dx=dx, dy=dy, correlation=ncc,
                             accepted=int(valid), fixed=raw, registered=gap))
            if k in (0,5,10):
                tile = window(a[y-16:y+16,x-72:x+72]).resize((288,64)).convert("RGB")
                d = ImageDraw.Draw(tile)
                d.text((2,1),f"R{j+1} / {535+k}",fill="yellow")
                d.line((144+2*(l-x+dx),32+2*dy,144+2*(r-x+dx),32+2*dy),
                       fill="cyan" if gap is not None else "red", width=2)
                sheet.paste(tile,(300*(k//5),78*j))
    sheet.save(dest/"alignment.png")
    with (dest/"profiles.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for subset in (rows[:44],rows[44:],rows):
        diff = [abs(a["registered"]-a["fixed"]) for a in subset
                if a["registered"] is not None and a["fixed"] is not None]
        print(len(subset), "accepted",sum(a["accepted"] for a in subset),
              "measured fixed/registered",*[sum(a[m] is not None for a in subset)
              for m in ("fixed","registered")], "paired",len(diff),
              "median/p95 absolute change",np.percentile(diff,[50,95]))


if __name__ == "__main__":
    main()
