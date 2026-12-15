r"""Image-only baseline. Run using .\gpu.ps1 train.py."""
from pathlib import Path
import csv
import numpy as np
import torch
from torch import nn

ROOT = Path("/data/synthetic_v1")
OUT = Path("/outputs/image_v1")
SEED, EPOCHS, BATCH = 42, 8, 32


class ResidualCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x):
        return x + self.body(x)


def load(split, count):
    files = sorted((ROOT / split).glob("*.npz"))
    assert len(files) == count
    x = np.empty((count*8, 1, 128, 128), np.float32)
    y = np.empty_like(x)
    ids = []
    for i, path in enumerate(files):
        with np.load(path) as z:
            y[i*8:i*8+8, 0] = z["clean"]
            for j in range(8):
                ids.append((int(path.stem), j))
                x[i*8+j, 0] = z[f"fbp_{j}"]
    return torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda(), np.array(ids)


def main(boundary=False, projection=False):
    out = OUT.with_name("boundary_v1") if boundary else OUT
    if projection:
        out = OUT.with_name("combined_v1" if boundary else "projection_v1")
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    out.mkdir(exist_ok=True)
    model = ResidualCNN().cuda()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    x, y, train_ids = load("train", 448)
    v, target, ids = load("validation", 64)
    assert not set(train_ids[:, 0]) & set(ids[:, 0])
    print(torch.cuda.get_device_name(), torch.__version__, len(x), len(v), flush=True)
    if boundary:
        from boundary import training_bands
        bands = training_bands(ROOT, train_ids)
    if projection:
        from projector import Projector, measurements, projection_loss
        operator = Projector("cuda")
        scans = measurements(ROOT, train_ids)
    best = float("inf")
    with (out/"history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_objective", "validation_l1"])
        for epoch in range(1, EPOCHS+1):
            model.train()
            total = torch.zeros((), device="cuda")
            for idx in torch.randperm(len(x), device="cuda").split(BATCH):
                opt.zero_grad(set_to_none=True)
                prediction = model(x[idx])
                error = (prediction-y[idx]).abs()
                loss = error.mean()
                if boundary:
                    weights = bands[idx // 8]
                    loss = loss + 0.1 * (error * weights).sum() / weights.sum()
                if projection:
                    loss = loss + .002 * projection_loss(operator, prediction, scans, idx)
                loss.backward()
                opt.step()
                total += loss.detach()*len(idx)
            model.eval()
            with torch.no_grad():
                pred = torch.cat([model(b) for b in v.split(BATCH)])
                score = (pred-target).abs().mean().item()
            assert np.isfinite(score)
            writer.writerow([epoch, total.item()/len(x), score])
            f.flush()
            print(epoch, total.item()/len(x), score, flush=True)
            if score < best:
                best = score
                torch.save(dict(weights=model.state_dict(), epoch=epoch, seed=SEED,
                                validation_l1=best), out/"best.pt")
    ckpt = torch.load(out/"best.pt", weights_only=True)
    model.load_state_dict(ckpt["weights"])
    with torch.no_grad():
        pred = torch.cat([model(b) for b in v.split(BATCH)])
        assert abs((pred-target).abs().mean().item()-best) < 1e-6
    np.savez(out/"validation.npz", ids=ids, images=pred[:,0].cpu().numpy(),
             epoch=ckpt["epoch"])
    print("Verified best epoch", ckpt["epoch"], flush=True)


if __name__ == "__main__":
    main()
