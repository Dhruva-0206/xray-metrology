"""Small 2D parallel-beam pilot. Distances are in pixels."""
from pathlib import Path
import csv
import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.ndimage import rotate


def radon(image, theta):
    return np.stack([rotate(image, angle, reshape=False, order=1).sum(0)
                     for angle in theta], axis=1)


def backproject(proj, theta):
    n = proj.shape[0]
    freq = np.abs(np.fft.rfftfreq(2*n))[:, None]
    filtered = np.fft.irfft(np.fft.rfft(proj, n=2*n, axis=0)*freq, axis=0)[:n]
    y, x = np.indices((n, n)) - (n-1)/2
    result = np.zeros_like(x)
    for col, angle in zip(filtered.T, np.deg2rad(theta)):
        index = x*np.cos(angle) + y*np.sin(angle) + (n-1)/2
        result += np.interp(index, np.arange(n), col, left=0, right=0)
    return result * np.pi / len(theta)

OUT = Path(__file__).resolve().parents[1] / "outputs" / "pilot"


def gap(mask):
    """Minimum horizontal empty pixel width between two central components."""
    regions, _ = label(mask, structure=np.ones((3, 3)))
    left, right = regions[64, [42, 86]]
    if not left or not right:
        return None, "missing"
    if left == right:
        return None, "merged"
    a, b = regions == left, regions == right
    rows = a.any(1) & b.any(1) & (np.abs(np.arange(128)-64) <= 10)
    if not rows.any():
        return None, "no shared rows"
    widths = b[rows].argmax(1) + a[rows, ::-1].argmax(1) - 128
    return int(widths.min()), "ok"


def phantom(width):
    y, x = np.indices((128, 128))
    r = 18
    edge = 63 - width // 2
    return np.stack([(x-c)**2 + (y-64)**2 <= r*r
                     for c in (edge-r, edge+width+1+r)])


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "measurements.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["gap_px", "views", "method", "estimate_px", "status"])
        for width in range(2, 11):
            masks = phantom(width)
            clean = masks.any(0).astype(float)
            assert gap(clean) == (width, "ok")
            for views in (180, 30):
                theta = np.linspace(0, 180, views, endpoint=False)
                proj = radon(clean, theta=theta)
                seed = 1000 + width
                if views == 30:
                    proj = gaussian_filter(proj, (0.8, 0))
                    proj += np.random.default_rng(seed).normal(0, 0.6, proj.shape)
                fbp = backproject(proj, theta)
                smooth = gaussian_filter(fbp, 1)
                np.savez_compressed(OUT / f"gap{width}_views{views}.npz",
                                    masks=masks, clean=clean, theta=theta,
                                    projections=proj, seed=seed, fbp=fbp, smooth=smooth)
                for method, image in [("FBP", fbp), ("Gaussian", smooth)]:
                    writer.writerow([width, views, method, *gap(image >= 0.5)])


if __name__ == "__main__":
    run()

