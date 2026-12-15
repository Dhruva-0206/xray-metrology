"""Test sensitivity to grid alignment on clean images."""
from pilot import gap, backproject, radon, OUT
import numpy as np
from scipy.ndimage import gaussian_filter
import csv

OUT.mkdir(exist_ok=True, parents=True)
y, x = np.indices((128, 128))
theta = np.arange(180)
with (OUT / "alignment.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["radius","dy","reference_px","FBP_px","Gaussian_px"])
    for offset in (0, 0.5):
        changes = []
        for radius in (15, 18, 21):
            for distance in (4, 6, 8):
                dx = np.abs(x-64) - radius - distance/2
                mask = dx**2 + (y-64-offset)**2 <= radius**2
                image = backproject(radon(mask.astype(float), theta), theta)
                ref = gap(mask)[0]
                raw = gap(image >= 0.5)[0]
                smooth = gap(gaussian_filter(image, 1) >= 0.5)[0]
                writer.writerow([radius,offset,ref,raw,smooth])
                changes.append(smooth-raw)
        print(offset, changes)

