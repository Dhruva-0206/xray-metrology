"""Fixed pixel profiles on one FICS stack. No physical or defect labels."""
import csv
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw
from src.fics_sample import OUT, window

PAIRS = [(794, 809, 1386), (809, 824, 1386), (824, 839, 1386), (1007, 1062, 785)]


def edges(p, fraction=.5):
    # Anchors at the two ends. Require visible contrast on both sides.
    n = len(p)
    floor = np.median(p[n//2-1:n//2+2])
    high = min(p[0], p[-1])
    if high-floor < 3000:
        return None
    level = floor + fraction*(high-floor)
    idx = np.flatnonzero(p < level)
    if not len(idx) or np.any(np.diff(idx) != 1):
        return None
    a, b = idx[0], idx[-1]
    return (a-1+(level-p[a-1])/(p[a]-p[a-1]),
            b+(level-p[b])/(p[b+1]-p[b]))


def main():
    dest = OUT/"profiles"
    dest.mkdir(exist_ok=False)
    stack = np.load(OUT/"frontal.npy", mmap_mode="r")
    rows = []
    sheet = Image.new("RGB", (900, 3*240))
    for k, a in enumerate(stack):
        raw = a.astype(float)
        smooth = gaussian_filter(raw, 1)
        for j, (l, r, y) in enumerate(PAIRS):
            for method, im, f in (("raw", raw, .5), ("smooth", smooth, .5),
                                  ("low", raw, .4), ("high", raw, .6)):
                p = im[y-2:y+3, l:r+1].mean(0)
                pair = edges(p, f)
                rows.append(dict(slice=535+k, region=j+1, method=method,
                                 left=l+pair[0] if pair else None, right=l+pair[1] if pair else None,
                                 gap=pair[1]-pair[0] if pair else None))
        if k in (0, 5, 10):
            for side, (x0, y0) in enumerate([(730, 1350), (965, 770)]):
                im = window(raw[y0:y0+70, x0:x0+140]).resize((420, 210)).convert("RGB")
                tile = Image.new("RGB", (450, 240))
                tile.paste(im, (10, 25))
                d = ImageDraw.Draw(tile)
                d.text((10, 4), f"Frontal {535+k}   |   regions " + ("4" if side else "1, 2, 3"))
                for j, (l, r, y) in enumerate(PAIRS):
                    if not x0 <= l < x0+140:
                        continue
                    pair = edges(raw[y-2:y+3, l:r+1].mean(0))
                    h = 26+3*(y-y0)
                    u = 11+3*(l-x0)
                    if pair:
                        for edge in pair:
                            v = u+3*edge
                            d.line((v,h-9,v,h+9), "#00ffbf", 2)
                    else:
                        d.line((u,h,u+3*(r-l),h), "#ff6363", 2)
                sheet.paste(tile, (450*side, 240*(k//5)))
    sheet.save(dest/"profiles.png")
    with (dest/"measurements.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for j in range(1, 5):
        g = np.array([r["gap"] for r in rows if r["region"] == j], float).reshape(11,4)
        print(j, "valid", np.isfinite(g).sum(0), "raw range", np.nanmin(g[:,0]), np.nanmax(g[:,0]),
              "paired median absolute shifts", np.nanmedian(abs(g[:,1:] - g[:, :1]), axis=0))


if __name__ == "__main__":
    main()
