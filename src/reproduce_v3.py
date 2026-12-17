"""Rerun V3 synthetic and real-image studies in a separate output tree."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import platform

import numpy as np

from src import final_v3_bank as bank, final_v3_score as score
from src import physical_fics as fics, physical_pcb as pcb

BASE = bank.BASE


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda:f.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def compare(a,b):
    if a.suffix==".npz":
        with np.load(a) as x,np.load(b) as y:
            if set(x.files)!=set(y.files):
                raise ValueError("Array fields differ")
            for k in x.files:
                u,v = x[k],y[k]
                if u.dtype!=v.dtype:
                    raise ValueError("Array dtype differs")
                np.testing.assert_array_equal(u,v)
        return "array equality"
    if digest(a)!=digest(b):
        raise ValueError(f"File mismatch {a.name}")
    return "byte equality"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name",default="replay_v3")
    name = parser.parse_args().name
    if not name.isidentifier():
        raise ValueError("Use a new simple directory name")
    dest = BASE/"outputs"/name
    dest.mkdir(exist_ok=False)
    refs = (bank.OUT,fics.OUT)
    bank.OUT = score.OUT = dest/"simulation"
    fics.OUT = pcb.OUT = dest/"physical"
    report = dict(python=platform.python_version(),system=platform.system(),
                  packages={p:version(p) for p in ("numpy","scipy","pillow","scikit-learn",
                                                     "torch","matplotlib","threadpoolctl","joblib")},
                  files={},inputs={})
    for module in (bank,score,fics,pcb):
        module.main()
    for folder,reference in zip((bank.OUT,fics.OUT),refs):
        paths = sorted(p for p in folder.iterdir() if p.suffix in (".npz",".csv"))
        expected = {p.name for p in reference.iterdir() if p.suffix in (".npz",".csv")}
        if {p.name for p in paths}!=expected:
            raise ValueError("Output inventory differs")
        for p in paths:
            mode = compare(reference/p.name,p)
            report["files"][p.name] = dict(check=mode,sha256=digest(p))
            print(p.name,mode,flush=True)
    for p in (BASE/"docs/acquisition_selection.json",BASE/"outputs/integrated_v1/policy.json",
              BASE/"outputs/fics_pilot/frontal.npy"):
        report["inputs"][p.name] = digest(p)
    (dest/"audit.json").write_text(json.dumps(report,indent=2))
    print("Compared",len(report["files"]),"artifacts")


if __name__=="__main__":
    main()
