"""Check CUDA forward, backward and optimizer update on synthetic CT slices."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

assert torch.cuda.is_available(), "CUDA unavailable"
torch.manual_seed(42)
folder = Path("/outputs/pilot")
pairs = []
for path in sorted(folder.glob("gap*_views30.npz")):
    with np.load(path) as sample:
        pairs.append(np.stack([sample["fbp"], sample["clean"]]))
assert pairs, "Run the CPU pilot first"
batch = torch.tensor(np.stack(pairs), dtype=torch.float32, device="cuda")
model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
                      nn.Conv2d(8, 1, 3, padding=1)).cuda()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
before = model[0].weight.detach().clone()
loss = nn.functional.mse_loss(model(batch[:, :1]), batch[:, 1:])
loss.backward()
optimizer.step()
torch.cuda.synchronize()
delta = (model[0].weight - before).abs().max().item()
assert torch.isfinite(loss) and 0 < delta < float("inf")
result = dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
              cuda=torch.version.cuda, samples=len(pairs), loss=loss.item(),
              max_weight_change=delta, status="passed")
report = json.dumps(result, indent=2)
Path("/outputs/gpu-check.json").write_text(report)
print(report)

