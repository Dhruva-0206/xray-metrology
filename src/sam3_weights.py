"""Fetch only the approved SAM 3 image inference assets with an existing HF login."""
import hashlib
from pathlib import Path
from huggingface_hub import snapshot_download

REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
EXPECTED = "6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a"


def main():
    dest = Path(__file__).resolve().parents[1]/".cache/sam3"
    path = dest/"model.safetensors"
    if not path.is_file() or not (dest/"processor_config.json").exists():
        snapshot_download("facebook/sam3",revision=REVISION,local_dir=dest,
                          allow_patterns=["*.json","*.txt","LICENSE","model.safetensors"],token=True)
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=EXPECTED:
            raise ValueError("SAM 3 integrity check failed")
    print("Verified",path.stat().st_size,EXPECTED)


if __name__=="__main__":
    main()
