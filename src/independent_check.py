from src.independent_prepare import SPLIT, OUT, locked
from src.calibration_check import main

if __name__=="__main__":
    _,_,keys = locked()
    main(OUT,SPLIT,keys)
    (OUT/"verified").touch(exist_ok=False)
