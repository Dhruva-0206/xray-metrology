"""Image-only baseline. Run using .\gpu.ps1 train.py."""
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


def main():
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    OUT.mkdir(exist_ok=True)
    model = ResidualCNN().cuda()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    x, y, train_ids = load("train", 448)
    v, target, ids = load("validation", 64)
    assert not set(train_ids[:, 0]) & set(ids[:, 0])
    print(torch.cuda.get_device_name(), torch.__version__, len(x), len(v), flush=True)
    best = float("inf")
    with (OUT/"history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_l1", "validation_l1"])
        for epoch in range(1, EPOCHS+1):
            model.train()
            total = torch.zeros((), device="cuda")
            for idx in torch.randperm(len(x), device="cuda").split(BATCH):
                opt.zero_grad(set_to_none=True)
                loss = (model(x[idx])-y[idx]).abs().mean()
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
                                validation_l1=best), OUT/"best.pt")
    ckpt = torch.load(OUT/"best.pt", weights_only=True)
    model.load_state_dict(ckpt["weights"])
    with torch.no_grad():
        pred = torch.cat([model(b) for b in v.split(BATCH)])
        assert abs((pred-target).abs().mean().item()-best) < 1e-6
    np.savez(OUT/"validation.npz", ids=ids, images=pred[:,0].cpu().numpy(),
             epoch=ckpt["epoch"])
    print("Verified best epoch", ckpt["epoch"], flush=True)


if __name__ == "__main__":
    main()

