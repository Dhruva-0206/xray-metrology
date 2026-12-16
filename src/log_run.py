"""Run a local research module with an append-only run directory."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parents[1]


def main():
    if len(sys.argv)<2:
        raise SystemExit("Supply a project module or tests")
    module,*args=sys.argv[1:]
    if module=="tests":
        args=["unittest","discover","-s","tests","-v"]
    elif module.startswith("src.") and (BASE/"src"/(module[4:]+".py")).is_file():
        args=[module,*args]
    else:
        raise SystemExit("Unknown project module")
    now=dt.datetime.now(dt.timezone.utc)
    folder=BASE/"outputs/runs"/now.strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,"-u","-m",*args]
    files=[p for d in ("src","tests") for p in (BASE/d).glob("*.py")]
    files.extend((BASE/"data").glob("*/manifest.csv"))
    files.extend((BASE/"data").glob("*/config.json"))
    meta=dict(start=now.isoformat(),command=command,python=platform.python_version(),
              revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=BASE,text=True).strip(),
              sha256={p.relative_to(BASE).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(files)},status="running")
    record=folder/"run.json"
    record.write_text(json.dumps(meta,indent=2))
    print(folder)
    started=time.monotonic()
    try:
        with (folder/"console.log").open("wb") as log:
            proc=subprocess.run(command,cwd=BASE,stdout=log,stderr=subprocess.STDOUT)
        meta.update(exit_code=proc.returncode,status="passed" if proc.returncode==0 else "failed")
    finally:
        if meta["status"]=="running":
            meta["status"]="interrupted"
        meta.update(end=dt.datetime.now(dt.timezone.utc).isoformat(),seconds=time.monotonic()-started)
        record.write_text(json.dumps(meta,indent=2))
    print(meta["status"])
    raise SystemExit(proc.returncode)


if __name__=="__main__":
    main()
