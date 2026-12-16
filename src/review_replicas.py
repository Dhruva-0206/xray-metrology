"""Run the five original image-only checkpoints on reduced-view reconstructions."""
import json
import hashlib
import numpy as np
import torch
from train_bridge import OUT, ResidualCNN

DEST=OUT.parent/"verification_v2"


@torch.inference_mode()
def main():
    path=OUT.parent/"verify_v1/reduced_fbp.npy"
    x=np.load(path)
    assert x.shape==(40,4,2,2,128,128)
    ref=json.loads((OUT.parent/"horizon_v1/42/run.json").read_text())["validation"]
    log=dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(),keys=ref,checkpoints={})
    for seed in range(42,47):
        folder=OUT/str(seed)
        assert json.loads((folder/"run.json").read_text())["validation"]==ref
        model=ResidualCNN().cuda().eval()
        ck=folder/"image.pt"
        log["checkpoints"][seed]=hashlib.sha256(ck.read_bytes()).hexdigest()
        model.load_state_dict(torch.load(ck,weights_only=True)["weights"])
        batches=torch.from_numpy(x.reshape(-1,1,128,128)).cuda().split(32)
        y=torch.cat([model(b) for b in batches]).cpu().numpy().reshape(x.shape)
        assert np.isfinite(y).all()
        np.save(DEST/f"{seed}_withheld.npy",y)
    (DEST/"checkpoints.json").write_text(json.dumps(log,indent=2))


if __name__=="__main__":
    main()
