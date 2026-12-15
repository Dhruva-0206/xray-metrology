"""Train with additional L1 on facing edges within the measurement ROI."""
import numpy as np


def facing_band(masks):
    left, right = masks[:, 54:75]
    valid = left.any(axis=1) & right.any(axis=1)
    last = left.shape[1]-1-left[:, ::-1].argmax(axis=1)
    first = right.argmax(axis=1)
    if not valid.any() or np.any(last[valid] >= first[valid]):
        raise ValueError("No ordered facing edges")
    x = np.arange(left.shape[1])
    band = np.zeros_like(masks[0], dtype=bool)
    band[54:75] = valid[:, None] & ((abs(x-last[:, None]) <= 1) |
                                    (abs(x-first[:, None]) <= 1))
    return band


def training_bands(root, ids):
    import torch
    np.testing.assert_array_equal(ids[:, 0], np.repeat(ids[::8, 0], 8))
    bands = []
    for i in ids[::8, 0]:
        with np.load(root/"train"/f"{i:04}.npz") as z:
            bands.append(facing_band(z["masks"]))
    return torch.from_numpy(np.stack(bands)[:, None]).cuda()


if __name__ == "__main__":
    from train import main
    main(boundary=True)

