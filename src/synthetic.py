"""Generate paired parallel-beam scans. Run python -m src.synthetic."""
import csv
from itertools import product
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from src.pilot import radon, backproject, gap

ROOT = Path(__file__).resolve().parents[1] / "data" / "synthetic_v1"
SPLITS = dict(train=448, validation=64, calibration=64, test=64)
SCANS = list(product((30, 60), (0., 0.9), (0.15, 0.8)))
THETA = np.arange(60) * 3.
SEED = 17061


def geometry(i):
    rng = np.random.default_rng([SEED, i])
    # Stratify each block around six pixels. The two halves straddle 6.
    target = 6 + (-1 if i % 2 else 1) * rng.uniform(0.1, 1.5 if i%8 < 6 else 3.5)
    mid = rng.uniform(62.5, 64.5)
    rx, ry = rng.uniform(14, 21, (2, 2))
    cy = rng.uniform(61, 67, 2)
    phase = rng.uniform(0, 2*np.pi, 2)
    amplitude = rng.uniform(0, 1.4, 2) if i%3 else np.zeros(2)

    def profiles(y):
        t = (np.asarray(y)[..., None] - cy) / ry
        extent = rx * np.sqrt(np.maximum(0, 1-t*t))
        shift = amplitude * np.sin(5*t + phase)
        return extent, shift

    # Locate closest facing points in the ROI before translating the joints.
    extent, shift = profiles(np.linspace(54, 74, 20001))
    reach = extent + shift * [1, -1]
    separation = target + reach.sum(1).max()
    cx = mid + np.array([-0.5, 0.5])*separation
    def render(x, y):
        width, offset = profiles(y)
        return (np.abs(x[..., None]-cx-offset) <= width) & (width > 0)

    y, x = np.indices((128, 128))
    masks = render(x, y).transpose(2, 0, 1)
    ref, status = gap(masks.any(0))
    assert status == "ok" and not np.any(masks[0] & masks[1])
    # Subpixel coverage, independent of the pixel-center reference masks.
    offsets = [-.375, -.125, .125, .375]
    clean = sum(render(x+dx, y+dy).any(2).astype(float)
                for dx, dy in product(offsets, repeat=2)) / 16
    for row in (27, 100):
        col = rng.uniform(38, 90)
        radius = rng.uniform(3, 7)
        clean[(x-col)**2 + (y-row)**2 < radius**2] = rng.uniform(.4, .95)
    return dict(clean=clean.astype('f'), masks=masks, cx=cx, cy=cy, rx=rx, ry=ry,
                phase=phase, amplitude=amplitude, continuous_px=target, raster_px=ref)


def generate(i, split, writer):
    g = geometry(i)
    ideal = radon(g["clean"], THETA)
    arrays = dict(**g, theta=THETA, ideal=ideal, settings=np.array(SCANS),
                  seed=SEED, geometry_id=i)
    for j, (views, blur, noise) in enumerate(SCANS):
        theta = THETA[::60//views]
        p = ideal[:, ::60//views]
        if blur:
            p = gaussian_filter1d(p, blur, axis=0)
        rng = np.random.default_rng([SEED, i, j+1])
        p = (p + rng.normal(0, noise, p.shape)).astype('f')
        fbp = backproject(p, theta).astype('f')
        arrays[f"projection_{j}"] = p
        arrays[f"fbp_{j}"] = fbp
        row = [split, i, j, views, blur, noise, g["continuous_px"], g["raster_px"]]
        for image in (fbp, gaussian_filter(fbp, 1)):
            row.extend(gap(image >= .5))
        writer.writerow(row)
    np.savez_compressed(ROOT / split / f"{i:04}.npz", **arrays)


def main():
    ROOT.mkdir(exist_ok=False, parents=True)
    with (ROOT / "manifest.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("split id scan views blur noise continuous_px raster_px fbp_px fbp_status gaussian_px gaussian_status".split())
        i = 0
        for split, count in SPLITS.items():
            (ROOT / split).mkdir()
            for _ in range(count):
                generate(i, split, writer)
                i += 1
            f.flush()
            print(split, count, flush=True)


if __name__ == "__main__":
    main()

