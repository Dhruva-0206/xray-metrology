"""Batch by view count so projection shapes match."""
import csv
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset, DataLoader


class JointDataset(Dataset):
    def __init__(self, split, views, root=Path("/data/synthetic_v1")):
        self.root = root / split
        with (root / "manifest.csv").open() as f:
            self.rows = [r for r in csv.DictReader(f)
                         if r["split"] == split and int(r["views"]) == views]
        if not self.rows:
            raise ValueError("No matching scans")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        j = row["scan"]
        with np.load(self.root / f"{int(row['id']):04}.npz") as z:
            return dict(image=z[f"fbp_{j}"][None], target=z["clean"][None],
                        masks=z["masks"], projection=z[f"projection_{j}"],
                        degrees=z["theta"][::60//int(row["views"])].astype("f"),
                        blur=float(row["blur"]), noise=float(row["noise"]),
                        gap_px=float(row["continuous_px"]), geometry=int(row["id"]))


if __name__ == "__main__":
    import torch
    torch.manual_seed(42)
    model = torch.nn.Conv2d(1, 1, 3, padding=1).cuda()
    optimizer = torch.optim.Adam(model.parameters())
    for views in (30, 60):
        ds = JointDataset("train", views)
        batch = next(iter(DataLoader(ds, batch_size=8, shuffle=True)))
        assert batch["projection"].shape == (8, 128, views)
        optimizer.zero_grad()
        loss = (model(batch["image"].cuda())-batch["target"].cuda()).abs().mean()
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss)
        print(views, len(ds), "training samples, GPU batch passed")

