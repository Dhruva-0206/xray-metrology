"""Inventory archives in place without extracting them."""
from pathlib import Path
import io
import zipfile
import csv
import tifffile
import numpy as np

root = Path(__file__).resolve().parents[1]
out = root / "outputs"
out.mkdir(exist_ok=True)
for filename in ("2DeteCT_slices_4001-5000_slice04531.zip", "FICS X-RAY RAW DATA COLLECTION.zip"):
    path = root / filename
    if not path.exists():
        print(filename, "not ready")
        continue
    with zipfile.ZipFile(path) as z, (out / (filename + ".csv")).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "bytes", "shape", "dtype", "min", "max"])
        count = 0
        for item in z.infolist():
            if item.is_dir():
                continue
            row = [item.filename, item.file_size]
            if filename.startswith("2D") and item.filename.endswith(".tif"):
                a = tifffile.imread(io.BytesIO(z.read(item)))
                assert np.isfinite(a).all(), item.filename
                row.extend([a.shape, a.dtype, a.min(), a.max()])
                count += 1
            writer.writerow(row)
        print(filename, len(z.infolist()), "entries,", count, "TIFFs decoded")

