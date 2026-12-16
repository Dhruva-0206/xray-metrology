"""Local FICS frontal slices. Read only the requested members."""
from pathlib import Path
import io
import zipfile
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
OUT = BASE/"outputs/fics_pilot"


def slices():
    with zipfile.ZipFile(BASE/"FICS X-RAY RAW DATA COLLECTION.zip") as outer:
        name = "Reconstructed_Tiff_Files.zip"
        assert outer.getinfo(name).compress_type == zipfile.ZIP_STORED
        with outer.open(name) as stream, zipfile.ZipFile(stream) as inner:
            for i in range(535, 546):
                key = f"Reconstructed Tiff Files/Frontal View/Frontal View{i:04}.tif"
                with Image.open(io.BytesIO(inner.read(key))) as im:
                    yield i, np.asarray(im).astype(float)


def window(a):
    lo, hi = np.percentile(a, [1, 99.8])
    return Image.fromarray(np.clip((a-lo)*255/(hi-lo), 0, 255).astype("uint8"))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=False)
    stack = np.stack([a for _, a in slices()])
    print(stack.shape, np.percentile(stack, [1, 50, 99.8]))
    np.save(OUT/"frontal.npy", stack.astype("float32"))
    im = window(stack[5])
    im.thumbnail((750, 900))
    im.save(OUT/"survey.png")
